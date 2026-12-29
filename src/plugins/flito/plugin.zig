//! FLiTo on the media table: one image to a 3D Gaussian splat (default textured disc mesh or `KHR_gaussian_splatting`
//! points) or a vertex-colored SDF mesh, returned as a GLB.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const log = @import("../../sdk/util/log.zig");
const job = @import("../../sdk/media/job.zig");
const progress_mod = @import("../../sdk/media/progress.zig");
const mesh_request = @import("../../sdk/media/mesh_request.zig");
const splat = @import("../../sdk/mesh/splat.zig");
const glb_mod = @import("../../sdk/mesh/glb.zig");
const birefnet = @import("../../sdk/vision/birefnet.zig");
const mlx = @import("../../mlx/ffi.zig");
const scope_mod = @import("../../mlx/scope.zig");
const resident = @import("../../sdk/weights/resident.zig");
const C = @import("common.zig");
const image = @import("image.zig");
const dinov2 = @import("dinov2.zig");
const dit_imf = @import("dit_imf.zig");
const dit = @import("dit.zig");
const voxel = @import("voxel.zig");
const gs_dec = @import("gs_decoder.zig");
const mesh_dec = @import("mesh_decoder.zig");
const flexicubes = @import("flexicubes.zig");
pub const config = @import("config.zig");

pub const plugin = config.plugin;

pub const table = abi.MediaTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .required_file = abi.Str.of(config.required_file),
    .modality = config.modality,
    .caps = &config.caps,
    .bill_load = &config.billLoad,
    .bill_request = &config.billRequest,
    .load = &load,
    .unload = &unload,
    .step = &step,
    .encode = &encode,
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;
const A = mlx.mlx_array;
const Scope = scope_mod.Scope;
const Weights = resident.Weights;

pub const Geometry = enum { discs, splat, mesh };

pub const Opts = struct {
    geometry: Geometry = .discs,
    seed: u64 = 42,
    steps: ?u32 = null,
    remove_bg: ?bool = null,
    crop: bool = true,
};

pub const Parsed = union(enum) { ok: Opts, bad: Verdict, unknown: []const u8 };

fn bad(comptime why: []const u8) Verdict {
    return Verdict.refuse(.unsupported, why);
}

fn knownField(name: []const u8) bool {
    const allowed = [_][]const u8{
        "model", "image", "images", "geometry", "seed", "steps", "remove_bg", "crop", "stream",
    };
    for (allowed) |k| if (std.mem.eql(u8, name, k)) return true;
    return false;
}

/// Validate `/v1/3d/generations` request body; returns unknown field name so `step` can refuse via `req.refuseFmt`.
pub fn parseOpts(body: *const job.Body) Parsed {
    const obj = body.parsed.value.object;
    var it = obj.iterator();
    while (it.next()) |entry| {
        if (!knownField(entry.key_ptr.*)) {
            return .{ .unknown = entry.key_ptr.* };
        }
    }

    var o: Opts = .{};
    if (mesh_request.has(&obj, "geometry")) {
        const g = body.str("geometry") orelse return .{ .bad = bad("'geometry' must be \"discs\", \"splat\", or \"mesh\"") };
        o.geometry = std.meta.stringToEnum(Geometry, g) orelse return .{ .bad = bad("'geometry' must be \"discs\", \"splat\", or \"mesh\"") };
    }
    if (mesh_request.has(&obj, "seed")) {
        o.seed = body.uint("seed") orelse return .{ .bad = bad("'seed' must be a non-negative integer") };
    }
    if (mesh_request.has(&obj, "steps")) {
        const s = body.uint("steps") orelse return .{ .bad = bad("'steps' must be an integer in [1,64]") };
        if (s < 1 or s > config.MAX_STEPS) return .{ .bad = bad("'steps' must be an integer in [1,64]") };
        o.steps = @intCast(s);
    }
    if (mesh_request.has(&obj, "remove_bg")) {
        const v = obj.get("remove_bg").?;
        if (v != .bool) return .{ .bad = bad("'remove_bg' must be a boolean") };
        o.remove_bg = v.bool;
    }
    if (mesh_request.has(&obj, "crop")) {
        const v = obj.get("crop").?;
        if (v != .bool) return .{ .bad = bad("'crop' must be a boolean") };
        o.crop = v.bool;
    }
    return .{ .ok = o };
}

fn loadSafetensorsCpu(a: std.mem.Allocator, dir: []const u8, file: []const u8) !Weights {
    return resident.loadWeightsFile(a, dir, file);
}

fn fileExists(io: std.Io, dir: []const u8, file: []const u8) bool {
    const path = std.fs.path.join(gpa, &.{ dir, file }) catch return false;
    defer gpa.free(path);
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

const GenModel = union(enum) {
    imf: dit_imf.DitImf,
    dit: dit.Dit,

    fn deinit(self: *GenModel) void {
        switch (self.*) {
            .imf => |*m| m.deinit(),
            .dit => |*m| m.deinit(),
        }
    }
};

const Engine = struct {
    stream: C.Stream,
    cfg: config.PackConfig,
    dino_w: Weights,
    gen_w: Weights,
    gs_w: Weights,
    mesh_w: ?Weights = null,
    matte: ?birefnet.Net = null,

    dino: dinov2.SpatialDino,
    gen: GenModel,
    voxel_dec: voxel.SSLatentDecoder,
    ss_dec: voxel.SparseStructureDecoder,
    gs_decoder: gs_dec.GaussianDecoderXv,
    ft_voxel_dec: ?voxel.SSLatentDecoder = null,
    mesh_decoder: ?mesh_dec.MeshDecoderV2 = null,

    glb: []u8 = &.{},

    fn deinit(self: *Engine) void {
        if (self.mesh_decoder) |*m| m.deinit();
        if (self.ft_voxel_dec) |*v| v.deinit();
        self.gs_decoder.deinit();
        self.ss_dec.deinit();
        self.voxel_dec.deinit();
        self.gen.deinit();
        self.dino.deinit();
        if (self.matte) |*m| m.deinit();
        if (self.mesh_w) |*w| w.deinit();
        self.gs_w.deinit();
        self.gen_w.deinit();
        self.dino_w.deinit();
        gpa.free(self.glb);
    }
};

fn dinoCfgOf(cfg: config.PackConfig) dinov2.DinoCfg {
    return .{
        .embed_dim = cfg.dino_embed_dim,
        .patch_size = cfg.dino_patch_size,
        .num_heads = cfg.dino_heads,
        .num_blocks = cfg.dino_blocks,
        .num_register_tokens = cfg.dino_num_registers,
        .mlp_ratio = cfg.dino_mlp_ratio,
        .tap_layers = cfg.dino_layer_indices,
        .learnable_out_channels = cfg.dit_learnable_dim,
    };
}

fn voxelCfgOf(cfg: config.PackConfig) voxel.SSLatentCfg {
    const grid = @max(@as(u32, 1), cfg.voxel_res / 4);
    return .{
        .dim_latent = cfg.latent_dim,
        .dim_perceiver = cfg.voxel_hidden_dim,
        .dim_qkv = cfg.voxel_hidden_dim,
        .num_blocks = cfg.voxel_blocks,
        .num_heads = cfg.voxel_heads,
        .res_ss_latent = grid,
        .dim_input_linear = cfg.voxel_hidden_dim,
    };
}

fn gsCfgOf(cfg: config.PackConfig) gs_dec.GaussianCfg {
    return .{
        .perceiver_dim = cfg.gs_hidden_dim,
        .dim_latent = cfg.latent_dim,
        .num_blocks = cfg.gs_blocks,
        .num_heads = cfg.gs_heads,
        .gs_expansion_ratio = cfg.gs_per_voxel,
    };
}

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    return loadInner(ctx, out) catch return null;
}

fn loadInner(ctx: *const abi.LoadCtx, out: *Verdict) !*Engine {
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = ctx.model_dir.slice();
    const cfg = config.PackConfig.load(io, gpa, dir) catch |err| {
        log.err("[flito] config.json load failed: {s}\n", .{@errorName(err)});
        out.* = job.failure(err, "flito: invalid or missing config.json");
        return err;
    };

    var dino_w = loadSafetensorsCpu(gpa, dir, "dinov2.safetensors") catch |err| {
        log.err("[flito] dinov2 load failed: {s}\n", .{@errorName(err)});
        out.* = job.failure(err, "flito: failed to load dinov2.safetensors");
        return err;
    };
    errdefer dino_w.deinit();

    var gen_w = loadSafetensorsCpu(gpa, dir, "generator.safetensors") catch |err| {
        log.err("[flito] generator load failed: {s}\n", .{@errorName(err)});
        out.* = job.failure(err, "flito: failed to load generator.safetensors");
        return err;
    };
    errdefer gen_w.deinit();

    var gs_w = loadSafetensorsCpu(gpa, dir, "gs_decoder.safetensors") catch |err| {
        log.err("[flito] gs_decoder load failed: {s}\n", .{@errorName(err)});
        out.* = job.failure(err, "flito: failed to load gs_decoder.safetensors");
        return err;
    };
    errdefer gs_w.deinit();

    var mesh_w: ?Weights = null;
    if (cfg.has_mesh_decoder and fileExists(io, dir, "mesh_decoder.safetensors")) {
        mesh_w = loadSafetensorsCpu(gpa, dir, "mesh_decoder.safetensors") catch |err| {
            log.err("[flito] mesh_decoder load failed: {s}\n", .{@errorName(err)});
            out.* = job.failure(err, "flito: failed to load mesh_decoder.safetensors");
            return err;
        };
    }
    errdefer if (mesh_w) |*w| w.deinit();

    var matte: ?birefnet.Net = null;
    if (fileExists(io, dir, "birefnet.safetensors")) {
        const bw = resident.loadWeightsFile(gpa, dir, "birefnet.safetensors") catch |err| {
            log.err("[flito] birefnet load failed: {s}\n", .{@errorName(err)});
            out.* = job.failure(err, "flito: failed to load birefnet.safetensors");
            return err;
        };
        // birefnet.Net.load owns bw and frees it on both error (errdefer) and Net.deinit.
        matte = birefnet.Net.load(gpa, .{ .ctx = ctx.stream.ctx }, bw) catch |err| {
            log.err("[flito] birefnet init failed: {s}\n", .{@errorName(err)});
            out.* = job.failure(err, "flito: failed to initialize birefnet");
            return err;
        };
    }
    errdefer if (matte) |*m| m.deinit();

    var dino = dinov2.SpatialDino.load(gpa, &dino_w, &gen_w, dinoCfgOf(cfg)) catch |err| {
        log.err("[flito] SpatialDino init failed: {s}\n", .{@errorName(err)});
        out.* = job.failure(err, "flito: failed to initialize DINOv2 encoder");
        return err;
    };
    errdefer dino.deinit();

    var gen: GenModel = switch (cfg.arch) {
        .dit_imf => .{ .imf = dit_imf.DitImf.load(gpa, &gen_w, .{
            .num_latent = cfg.num_latents,
            .dim_latent = cfg.latent_dim,
            .dim_hidden = cfg.dit_hidden_size,
            .dim_cond_token = cfg.dit_cond_dim,
            .num_shared_blocks = cfg.dit_blocks,
            .num_self_heads = cfg.dit_heads,
            .latent_mean = cfg.latent_mean,
            .latent_std = cfg.latent_std,
        }) catch |err| {
            log.err("[flito] DitImf init failed: {s}\n", .{@errorName(err)});
            out.* = job.failure(err, "flito: failed to initialize dit_imf generator");
            return err;
        } },
        .dit => .{ .dit = dit.Dit.load(gpa, &gen_w, .{
            .num_latent = cfg.num_latents,
            .dim_latent = cfg.latent_dim,
            .dim_hidden = cfg.dit_hidden_size,
            .dim_cond_token = cfg.dit_cond_dim,
            .num_blocks = cfg.dit_blocks,
            .num_self_heads = cfg.dit_heads,
            .has_pos_proj = cfg.has_pos_proj or C.hasKey(&gen_w, "pos_proj.weight", .{}),
            .init_pos_emb_dim = cfg.dit_hidden_size,
            .t_eps = cfg.t_eps,
            .latent_mean = cfg.latent_mean,
            .latent_std = cfg.latent_std,
        }) catch |err| {
            log.err("[flito] Dit init failed: {s}\n", .{@errorName(err)});
            out.* = job.failure(err, "flito: failed to initialize dit generator");
            return err;
        } },
    };
    errdefer gen.deinit();

    var voxel_dec = voxel.SSLatentDecoder.load(gpa, &gs_w, "voxel_decoder", voxelCfgOf(cfg)) catch |err| {
        log.err("[flito] voxel_decoder init failed: {s}\n", .{@errorName(err)});
        out.* = job.failure(err, "flito: failed to initialize voxel decoder");
        return err;
    };
    errdefer voxel_dec.deinit();

    var ss_dec = voxel.SparseStructureDecoder.load(gpa, &gs_w, "ss_dec") catch |err| {
        log.err("[flito] ss_dec init failed: {s}\n", .{@errorName(err)});
        out.* = job.failure(err, "flito: failed to initialize sparse structure decoder");
        return err;
    };
    errdefer ss_dec.deinit();

    var gs_decoder = gs_dec.GaussianDecoderXv.load(gpa, &gs_w, "gs_decoder", gsCfgOf(cfg)) catch |err| {
        log.err("[flito] gs_decoder init failed: {s}\n", .{@errorName(err)});
        out.* = job.failure(err, "flito: failed to initialize Gaussian decoder");
        return err;
    };
    errdefer gs_decoder.deinit();

    var ft_voxel_dec: ?voxel.SSLatentDecoder = null;
    errdefer if (ft_voxel_dec) |*v| v.deinit();
    var mesh_decoder: ?mesh_dec.MeshDecoderV2 = null;
    errdefer if (mesh_decoder) |*m| m.deinit();
    if (mesh_w) |*mw| {
        if (cfg.has_ft_voxel) {
            ft_voxel_dec = voxel.SSLatentDecoder.load(gpa, mw, "ft_voxel_decoder", voxelCfgOf(cfg)) catch |err| {
                log.err("[flito] ft_voxel_decoder init failed: {s}\n", .{@errorName(err)});
                out.* = job.failure(err, "flito: failed to initialize ft_voxel_decoder");
                return err;
            };
        }
        mesh_decoder = mesh_dec.MeshDecoderV2.load(gpa, mw, "mesh_decoder", .{
            .grid_size = cfg.voxel_res,
            .perceiver_dim = cfg.gs_hidden_dim,
            .dim_latent = cfg.latent_dim,
            .num_blocks = cfg.gs_blocks,
            .num_heads = cfg.mesh_heads,
        }) catch |err| {
            log.err("[flito] mesh_decoder init failed: {s}\n", .{@errorName(err)});
            out.* = job.failure(err, "flito: failed to initialize mesh_decoder");
            return err;
        };
    }

    const e = gpa.create(Engine) catch |err| {
        out.* = Verdict.refuse(.failed, "flito: out of memory");
        return err;
    };
    e.* = .{
        .stream = .{ .ctx = ctx.stream.ctx },
        .cfg = cfg,
        .dino_w = dino_w,
        .gen_w = gen_w,
        .gs_w = gs_w,
        .mesh_w = mesh_w,
        .matte = matte,
        .dino = dino,
        .gen = gen,
        .voxel_dec = voxel_dec,
        .ss_dec = ss_dec,
        .gs_decoder = gs_decoder,
        .ft_voxel_dec = ft_voxel_dec,
        .mesh_decoder = mesh_decoder,
    };
    log.info("[flito] ready arch={s} steps={d} mesh={}\n", .{ @tagName(cfg.arch), cfg.steps, e.mesh_decoder != null });
    return e;
}

fn unload(ep: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ep));
    e.deinit();
    gpa.destroy(e);
}

const StepCtx = struct {
    prog: progress_mod.Progress,

    fn onStep(raw: ?*anyopaque, step_idx: usize, total: usize) bool {
        const self: *StepCtx = @ptrCast(@alignCast(raw.?));
        const shown: u32 = @intCast(@min(step_idx + 1, total));
        self.prog.emit("flito-sample", shown, @intCast(total));
        return self.prog.boundary();
    }
};

fn checkStage(prog: progress_mod.Progress, stage: []const u8, s: u32, total: u32) ?Verdict {
    prog.emit(stage, s, total);
    if (prog.boundary()) return Verdict.refuse(.failed, "flito: job cancelled");
    return null;
}

fn step(ep: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    const prog = job.progressOf(progress);

    var body = job.Body.parse(gpa, req.body.slice()) orelse return bad("invalid JSON body");
    defer body.deinit();

    var views: mesh_request.Views = .{};
    defer views.deinit(gpa);
    if (mesh_request.decode(gpa, &body.parsed.value.object, req.inputs.slice(), 1, &views)) |v| return v;
    const img = views.list.items[0];

    const opts = switch (parseOpts(&body)) {
        .ok => |o| o,
        .bad => |v| return v,
        .unknown => |name| return req.refuseFmt(.unsupported, "unknown request field", "unknown request field '{s}' (supported: image, geometry, seed, steps, remove_bg, crop, stream)", .{name}),
    };

    if (opts.geometry == .mesh and e.mesh_decoder == null) {
        return Verdict.refuse(.unsupported, "flito: pack has no mesh_decoder.safetensors for geometry=\"mesh\"");
    }

    // 1. Preprocess (optional BiRefNet background removal + crop/pad + area resize)
    if (checkStage(prog, "flito-preprocess", 0, 1)) |v| return v;
    var owned_rgba: ?[]u8 = null;
    defer if (owned_rgba) |p| gpa.free(p);
    var src_rgba: []const u8 = img.pix;
    const has_alpha = image.hasRealAlpha(img.pix);
    const want_bg = opts.remove_bg orelse !has_alpha;
    if (want_bg and !has_alpha) {
        if (e.matte) |*net| {
            const rgb = gpa.alloc(u8, @as(usize, img.w) * @as(usize, img.h) * 3) catch |err| return job.failure(err, "flito: out of memory");
            defer gpa.free(rgb);
            for (0..@as(usize, img.w) * @as(usize, img.h)) |i| {
                rgb[i * 3 + 0] = img.pix[i * 4 + 0];
                rgb[i * 3 + 1] = img.pix[i * 4 + 1];
                rgb[i * 3 + 2] = img.pix[i * 4 + 2];
            }
            const mask = net.matte(rgb, img.w, img.h) catch |err| {
                log.err("[flito] birefnet failed: {s}\n", .{@errorName(err)});
                return job.failure(err, "flito: background removal failed");
            };
            defer gpa.free(mask);

            const rgba = gpa.alloc(u8, @as(usize, img.w) * @as(usize, img.h) * 4) catch |err| return job.failure(err, "flito: out of memory");
            for (0..@as(usize, img.w) * @as(usize, img.h)) |i| {
                rgba[i * 4 + 0] = img.pix[i * 4 + 0];
                rgba[i * 4 + 1] = img.pix[i * 4 + 1];
                rgba[i * 4 + 2] = img.pix[i * 4 + 2];
                rgba[i * 4 + 3] = mask[i];
            }
            owned_rgba = rgba;
            src_rgba = rgba;
        } else {
            return Verdict.refuse(.unsupported, "flito: input has no alpha and pack has no birefnet.safetensors; pass RGBA PNG or remove_bg:false");
        }
    }

    const box = if (opts.crop)
        image.determineCropAndPad(src_rgba, img.w, img.h, .{})
    else blk: {
        const side = @max(img.w, img.h);
        break :blk image.CropBox{
            .x1 = @divTrunc(@as(i32, @intCast(img.w)) - @as(i32, @intCast(side)), 2),
            .y1 = @divTrunc(@as(i32, @intCast(img.h)) - @as(i32, @intCast(side)), 2),
            .size = side,
        };
    };
    var prep = image.cropAndResize(gpa, src_rgba, img.w, img.h, box, e.cfg.dino_image_size) catch |err| return job.failure(err, "flito: image preprocess failed");
    defer prep.deinit(gpa);

    // 2. Spatial DINOv2 condition encoder (fp32)
    if (checkStage(prog, "flito-dinov2", 0, 1)) |v| return v;
    var sc = Scope.init(gpa, e.stream);
    defer sc.deinit();

    const sz: c_int = @intCast(e.cfg.dino_image_size);
    const rgb_nhwc = sc.fromF32(prep.premul_rgb, &.{ 1, sz, sz, 3 }) catch |err| return job.failure(err, "flito: rgb tensor failed");
    const alpha_nhwc = sc.fromF32(prep.alpha, &.{ 1, sz, sz, 1 }) catch |err| return job.failure(err, "flito: alpha tensor failed");
    const cond = e.dino.forward(e.stream, rgb_nhwc, alpha_nhwc) catch |err| return job.failure(err, "flito: dinov2 forward failed");
    defer _ = mlx.mlx_array_free(cond);

    // 3. Flow / MeanFlow DiT sampling
    const steps = opts.steps orelse e.cfg.steps;
    var sctx = StepCtx{ .prog = prog };
    const cb = C.StepCallback{ .ctx = &sctx, .onStep = StepCtx.onStep };
    const latents = (switch (e.gen) {
        .imf => |*m| m.sample(e.stream, cond, steps, opts.seed, cb),
        .dit => |*m| m.sample(e.stream, cond, steps, .euler, 1.0, opts.seed, cb),
    }) catch |err| {
        if (err == error.Cancelled) return Verdict.refuse(.failed, "flito: job cancelled");
        return job.failure(err, "flito: generator sampling failed");
    };
    defer _ = mlx.mlx_array_free(latents);

    // 4. Voxel occupancy decode (own scope so releaseExcept inside decoders cannot free latents/lat_2d)
    if (checkStage(prog, "flito-voxel", 0, 1)) |v| return v;
    var occ = vblk: {
        var vsc = Scope.init(gpa, e.stream);
        defer vsc.deinit();
        const ss_lat = e.voxel_dec.forward(&vsc, latents) catch |err| {
            log.err("[flito] voxel_decoder failed: {s}\n", .{@errorName(err)});
            return job.failure(err, "flito: voxel_decoder failed");
        };
        const occ_logits = e.ss_dec.forward(&vsc, ss_lat) catch |err| {
            log.err("[flito] ss_dec failed: {s}\n", .{@errorName(err)});
            return job.failure(err, "flito: ss_dec failed");
        };
        mlx.check(mlx.mlx_array_eval(occ_logits)) catch |err| return job.failure(err, "flito: ss_dec eval failed");
        const occ_res: u32 = @intCast(mlx.mlx_array_shape(occ_logits)[1]);
        const occ_data = mlx.mlx_array_data_float32(occ_logits) orelse return Verdict.refuse(.failed, "flito: occupancy logits missing data");
        const occ_len = mlx.mlx_array_size(occ_logits);
        break :vblk voxel.extractOccupied(gpa, occ_data[0..occ_len], occ_res, 0.0) catch |err| return job.failure(err, "flito: occupied extraction failed");
    };
    defer occ.deinit(gpa);
    if (occ.count == 0) return Verdict.refuse(.failed, "flito: decoded occupancy grid is empty");

    // 5. Gaussian decode
    if (checkStage(prog, "flito-gaussians", 0, 1)) |v| return v;
    var gauss = gblk: {
        var gsc = Scope.init(gpa, e.stream);
        defer gsc.deinit();
        const lat_2d = gsc.reshape(latents, &.{ @intCast(e.cfg.num_latents), @intCast(e.cfg.latent_dim) }) catch |err| return job.failure(err, "flito: latent reshape failed");
        break :gblk e.gs_decoder.decode(&gsc, lat_2d, occ.xyz_w, occ.count) catch |err| {
            log.err("[flito] gs_decoder failed: {s}\n", .{@errorName(err)});
            return job.failure(err, "flito: gs_decoder failed");
        };
    };
    defer gauss.deinit(gpa);

    if (job.latched()) |v| return v;

    // 6. Export GLB (discs / splat / mesh)
    if (checkStage(prog, "flito-encode", 0, 1)) |v| return v;
    const glb_bytes = switch (opts.geometry) {
        .discs, .splat => blk: {
            const sp = splat.Splats{
                .n = gauss.n,
                .xyz = gauss.xyz,
                .dc = gauss.dc,
                .scale = gauss.scale,
                .rot = gauss.rot,
                .opacity = gauss.opacity,
            };
            break :blk if (opts.geometry == .discs)
                splat.writeDiscGlb(gpa, &sp)
            else
                splat.writeGlb(gpa, &sp);
        },
        .mesh => blk: {
            const md = &e.mesh_decoder.?;
            var m_occ_opt: ?voxel.OccupiedCells = null;
            defer if (m_occ_opt) |*mo| mo.deinit(gpa);
            const m_occ = if (e.ft_voxel_dec) |*ftv| mblk: {
                if (checkStage(prog, "flito-ft-voxel", 0, 1)) |v| return v;
                var fvsc = Scope.init(gpa, e.stream);
                defer fvsc.deinit();
                const ft_lat = ftv.forward(&fvsc, latents) catch |err| break :blk err;
                const ft_logits = e.ss_dec.forward(&fvsc, ft_lat) catch |err| break :blk err;
                mlx.check(mlx.mlx_array_eval(ft_logits)) catch |err| break :blk err;
                const ft_res: u32 = @intCast(mlx.mlx_array_shape(ft_logits)[1]);
                const ft_data = mlx.mlx_array_data_float32(ft_logits) orelse break :blk error.NoData;
                const ft_len = mlx.mlx_array_size(ft_logits);
                m_occ_opt = voxel.extractOccupied(gpa, ft_data[0..ft_len], ft_res, 0.0) catch |err| break :blk err;
                break :mblk m_occ_opt.?;
            } else occ;

            if (m_occ.count == 0) return Verdict.refuse(.failed, "flito: decoded mesh occupancy grid is empty");

            if (checkStage(prog, "flito-mesh-decode", 0, 1)) |v| return v;
            var msc = Scope.init(gpa, e.stream);
            defer msc.deinit();
            const m_lat_2d = msc.reshape(latents, &.{ @intCast(e.cfg.num_latents), @intCast(e.cfg.latent_dim) }) catch |err| break :blk err;
            var sp_out = md.decodeFeatures(&msc, m_lat_2d, m_occ.ijk, m_occ.xyz_w, m_occ.count) catch |err| break :blk err;
            defer sp_out.deinit(gpa);

            if (checkStage(prog, "flito-flexicubes", 0, 1)) |v| return v;
            var fc_mesh = flexicubes.extractMesh(gpa, sp_out.coords, sp_out.feats, sp_out.channels, sp_out.res, flexicubes.DEFAULT_FULL_WIDTH) catch |err| break :blk err;
            defer fc_mesh.deinit(gpa);
            if (fc_mesh.faces.len == 0) return Verdict.refuse(.failed, "flito: extracted mesh has zero faces");

            const normals = flexicubes.computeVertexNormals(gpa, fc_mesh.vertices, fc_mesh.faces) catch |err| break :blk err;
            defer gpa.free(normals);

            if (checkStage(prog, "flito-color", 0, 1)) |v| return v;
            const colors = flexicubes.bakeVertexRgb(gpa, fc_mesh.vertices, gauss.xyz, gauss.rgb, gauss.opacity, flexicubes.NUM_COLOUR_NEIGHBOURS) catch |err| break :blk err;
            defer gpa.free(colors);
            for (colors) |*ch| ch.* = flexicubes.srgbToLinear(ch.*);

            if (job.latched()) |v| return v;
            flexicubes.rotateZUpToYUp(fc_mesh.vertices, normals);
            break :blk glb_mod.writeGlbVertexColor(gpa, &.{
                .positions = fc_mesh.vertices,
                .normals = normals,
                .colors = colors,
                .indices = fc_mesh.faces,
            });
        },
    } catch |err| return job.failure(err, "flito: GLB export failed");

    gpa.free(e.glb);
    e.glb = glb_bytes;
    prog.emit("flito-done", 1, 1);
    return .ok;
}

fn encode(ep: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    if (e.glb.len == 0) return Verdict.refuse(.failed, "flito: no finished job to encode");
    out.* = .of(e.glb);
    return .ok;
}

// ── tiny synthetic conformance fixture ──

const T = sdk.tensors.Tensors;

const TINY_IMG: u64 = 16;
const TINY_PATCH: u64 = 8; // 2x2 = 4 patches
const TINY_DINO_D: u64 = 16;
const TINY_DINO_REG: u64 = 2;
const TINY_LEARN_D: u64 = 8;
const TINY_COND_D: u64 = TINY_DINO_D * 4 + TINY_LEARN_D; // 72
const TINY_LAT_N: u64 = 4;
const TINY_LAT_D: u64 = 8;
const TINY_DIT_D: u64 = 16;
const TINY_DIT_H: u64 = 2;
const TINY_VOX_G: u64 = 2;
const TINY_VOX_D: u64 = 16;
const TINY_GS_D: u64 = 16;
const TINY_GS_EXP: u64 = 2;

const tiny_config =
    \\{"model_type":"flito","arch":"dit_imf","steps":1,"t_eps":0.0,
    \\"dino_embed_dim":16,"dino_heads":2,"dino_blocks":4,"dino_num_registers":2,"dino_mlp_ratio":2.0,
    \\"dino_patch_size":8,"dino_image_size":16,"dino_layer_indices":[0,1,2,3],
    \\"num_latents":4,"latent_dim":8,"dit_hidden_size":16,"dit_heads":2,"dit_blocks":1,
    \\"dit_cond_dim":72,"dit_learnable_dim":8,
    \\"voxel_res":8,"voxel_hidden_dim":16,"voxel_heads":2,"voxel_blocks":1,
    \\"gs_hidden_dim":16,"gs_heads":2,"gs_blocks":1,"gs_per_voxel":2,"gs_sh_degree":3}
;

fn lin(t: *T, comptime fmt: []const u8, args: anytype, out: u64, in: u64, bias: bool) !void {
    try t.rand(fmt ++ ".weight", args, &.{ out, in }, .F32, 0.25 / @sqrt(@as(f32, @floatFromInt(in))));
    if (bias) try t.rand(fmt ++ ".bias", args, &.{out}, .F32, 0.02);
}

fn tinyDinoPack(a: std.mem.Allocator) ![]u8 {
    var t = T.init(a, 1);
    try t.rand("patch_embed.proj.weight", .{}, &.{ TINY_DINO_D, TINY_PATCH, TINY_PATCH, 3 }, .F32, 0.1);
    try t.fill("patch_embed.proj.bias", .{}, &.{TINY_DINO_D}, .F32, 0);
    try t.rand("cls_token", .{}, &.{ 1, 1, TINY_DINO_D }, .F32, 0.05);
    try t.rand("register_tokens", .{}, &.{ 1, TINY_DINO_REG, TINY_DINO_D }, .F32, 0.05);
    try t.rand("pos_embed", .{}, &.{ 1, 1 + 4, TINY_DINO_D }, .F32, 0.05);
    for (0..4) |i| {
        try t.fill("blocks.{d}.norm1.weight", .{i}, &.{TINY_DINO_D}, .F32, 1);
        try t.fill("blocks.{d}.norm1.bias", .{i}, &.{TINY_DINO_D}, .F32, 0);
        try lin(&t, "blocks.{d}.attn.linear_qkv", .{i}, 3 * TINY_DINO_D, TINY_DINO_D, true);
        try lin(&t, "blocks.{d}.attn.linear_out", .{i}, TINY_DINO_D, TINY_DINO_D, true);
        try t.fill("blocks.{d}.ls1.gamma", .{i}, &.{TINY_DINO_D}, .F32, 0.1);
        try t.fill("blocks.{d}.norm2.weight", .{i}, &.{TINY_DINO_D}, .F32, 1);
        try t.fill("blocks.{d}.norm2.bias", .{i}, &.{TINY_DINO_D}, .F32, 0);
        try lin(&t, "blocks.{d}.mlp.fc1", .{i}, TINY_DINO_D * 2, TINY_DINO_D, true);
        try lin(&t, "blocks.{d}.mlp.fc2", .{i}, TINY_DINO_D, TINY_DINO_D * 2, true);
        try t.fill("blocks.{d}.ls2.gamma", .{i}, &.{TINY_DINO_D}, .F32, 0.1);
    }
    return t.bytes();
}

fn tinyGenPack(a: std.mem.Allocator) ![]u8 {
    var t = T.init(a, 2);
    // Learnable RGBA branch
    try t.rand("patch_encoder.learnable_model.weight", .{}, &.{ TINY_LEARN_D, TINY_PATCH, TINY_PATCH, 4 }, .F32, 0.1);
    try t.fill("patch_encoder.learnable_model.bias", .{}, &.{TINY_LEARN_D}, .F32, 0);
    try t.rand("patch_encoder.learnable_paddings", .{}, &.{ 1 + TINY_DINO_REG, TINY_LEARN_D }, .F32, 0.05);
    // dit_imf
    try lin(&t, "z_proj", .{}, TINY_DIT_D, TINY_LAT_D, true);
    try t.rand("pos_mtx", .{}, &.{ TINY_LAT_N, TINY_DIT_D }, .F32, 0.05);
    try t.rand("cond_pos_mtx", .{}, &.{ 96, TINY_DIT_D }, .F32, 0.05);
    try lin(&t, "cond_embedder.y_proj.fc1", .{}, TINY_DIT_D, TINY_COND_D, true);
    try lin(&t, "cond_embedder.y_proj.fc2", .{}, TINY_DIT_D, TINY_DIT_D, true);
    inline for (.{ "time_start", "time_end", "time_delta" }) |tn| {
        try lin(&t, "time_embedder_dict." ++ tn ++ ".mlp_linear1", .{}, TINY_DIT_D, 256, true);
        try lin(&t, "time_embedder_dict." ++ tn ++ ".mlp_linear2", .{}, TINY_DIT_D, TINY_DIT_D, true);
    }
    try t.fill("shared_blocks.0.norm1.scale", .{}, &.{TINY_DIT_D}, .F32, 1);
    try lin(&t, "shared_blocks.0.attn.linear_qkv", .{}, 3 * TINY_DIT_D, TINY_DIT_D, true);
    try lin(&t, "shared_blocks.0.attn.linear_out", .{}, TINY_DIT_D, TINY_DIT_D, true);
    try t.fill("shared_blocks.0.attn.rmsnorm_q.scale", .{}, &.{TINY_DIT_D}, .F32, 1);
    try t.fill("shared_blocks.0.attn.rmsnorm_k.scale", .{}, &.{TINY_DIT_D}, .F32, 1);
    try t.fill("shared_blocks.0.attn_scale", .{}, &.{TINY_DIT_D}, .F32, 0.1);
    try t.fill("shared_blocks.0.norm2.scale", .{}, &.{TINY_DIT_D}, .F32, 1);
    try lin(&t, "shared_blocks.0.mlp.w1", .{}, TINY_DIT_D * 2, TINY_DIT_D, false);
    try lin(&t, "shared_blocks.0.mlp.w3", .{}, TINY_DIT_D * 2, TINY_DIT_D, false);
    try lin(&t, "shared_blocks.0.mlp.w2", .{}, TINY_DIT_D, TINY_DIT_D * 2, true);
    try t.fill("shared_blocks.0.mlp_scale", .{}, &.{TINY_DIT_D}, .F32, 0.1);
    try t.fill("modality_final_layers.0.norm.scale", .{}, &.{TINY_DIT_D}, .F32, 1);
    try lin(&t, "modality_final_layers.0.linear", .{}, TINY_LAT_D, TINY_DIT_D, true);
    _ = TINY_DIT_H;
    return t.bytes();
}

fn tinyGsPack(a: std.mem.Allocator) ![]u8 {
    var t = T.init(a, 3);
    // voxel_decoder
    try lin(&t, "voxel_decoder.input_linear", .{}, TINY_VOX_D, TINY_LAT_D, true);
    try t.rand("voxel_decoder.net.init_query", .{}, &.{ TINY_VOX_G, TINY_VOX_G, TINY_VOX_G, TINY_VOX_D }, .F32, 0.05);
    try lin(&t, "voxel_decoder.net.init_query_linear", .{}, TINY_VOX_D, 3 + 3 * (TINY_VOX_D / 4) * 2, true);
    try t.fill("voxel_decoder.net.encoder.blocks.0.ca_ln.weight", .{}, &.{TINY_VOX_D}, .F32, 1);
    try t.fill("voxel_decoder.net.encoder.blocks.0.ca_ln.bias", .{}, &.{TINY_VOX_D}, .F32, 0);
    try t.fill("voxel_decoder.net.encoder.blocks.0.ca_layer.layernorm_q.weight", .{}, &.{TINY_VOX_D}, .F32, 1);
    try t.fill("voxel_decoder.net.encoder.blocks.0.ca_layer.layernorm_q.bias", .{}, &.{TINY_VOX_D}, .F32, 0);
    try t.fill("voxel_decoder.net.encoder.blocks.0.ca_layer.layernorm_kv.weight", .{}, &.{TINY_VOX_D}, .F32, 1);
    try t.fill("voxel_decoder.net.encoder.blocks.0.ca_layer.layernorm_kv.bias", .{}, &.{TINY_VOX_D}, .F32, 0);
    try lin(&t, "voxel_decoder.net.encoder.blocks.0.ca_layer.linear_q", .{}, TINY_VOX_D, TINY_VOX_D, true);
    try lin(&t, "voxel_decoder.net.encoder.blocks.0.ca_layer.linear_kv", .{}, TINY_VOX_D * 2, TINY_VOX_D, true);
    try lin(&t, "voxel_decoder.net.encoder.blocks.0.ca_layer.linear_out", .{}, TINY_VOX_D, TINY_VOX_D, true);
    try t.fill("voxel_decoder.net.encoder.blocks.0.ca_layer.rmsnorm_q.scale", .{}, &.{TINY_VOX_D}, .F32, 1);
    try t.fill("voxel_decoder.net.encoder.blocks.0.ca_layer.rmsnorm_k.scale", .{}, &.{TINY_VOX_D}, .F32, 1);
    try lin(&t, "voxel_decoder.net.encoder.blocks.0.ca_mlp.fc1", .{}, TINY_VOX_D * 4, TINY_VOX_D, true);
    try lin(&t, "voxel_decoder.net.encoder.blocks.0.ca_mlp.fc2", .{}, TINY_VOX_D, TINY_VOX_D * 4, true);
    for (0..2) |j| {
        try t.fill("voxel_decoder.net.encoder.blocks.0.ln1_layers.{d}.weight", .{j}, &.{TINY_VOX_D}, .F32, 1);
        try t.fill("voxel_decoder.net.encoder.blocks.0.ln1_layers.{d}.bias", .{j}, &.{TINY_VOX_D}, .F32, 0);
        try lin(&t, "voxel_decoder.net.encoder.blocks.0.sa_layers.{d}.linear_qkv", .{j}, 3 * TINY_VOX_D, TINY_VOX_D, true);
        try lin(&t, "voxel_decoder.net.encoder.blocks.0.sa_layers.{d}.linear_out", .{j}, TINY_VOX_D, TINY_VOX_D, true);
        try t.fill("voxel_decoder.net.encoder.blocks.0.sa_layers.{d}.rmsnorm_q.scale", .{j}, &.{TINY_VOX_D}, .F32, 1);
        try t.fill("voxel_decoder.net.encoder.blocks.0.sa_layers.{d}.rmsnorm_k.scale", .{j}, &.{TINY_VOX_D}, .F32, 1);
        try t.fill("voxel_decoder.net.encoder.blocks.0.ln2_layers.{d}.weight", .{j}, &.{TINY_VOX_D}, .F32, 1);
        try t.fill("voxel_decoder.net.encoder.blocks.0.ln2_layers.{d}.bias", .{j}, &.{TINY_VOX_D}, .F32, 0);
        try lin(&t, "voxel_decoder.net.encoder.blocks.0.mlp_layers.{d}.fc1", .{j}, TINY_VOX_D * 4, TINY_VOX_D, true);
        try lin(&t, "voxel_decoder.net.encoder.blocks.0.mlp_layers.{d}.fc2", .{j}, TINY_VOX_D, TINY_VOX_D * 4, true);
    }
    try t.fill("voxel_decoder.final_layer.norm_final.weight", .{}, &.{TINY_VOX_D}, .F32, 1);
    try t.fill("voxel_decoder.final_layer.norm_final.bias", .{}, &.{TINY_VOX_D}, .F32, 0);
    try lin(&t, "voxel_decoder.final_layer.linear", .{}, 8, TINY_VOX_D, true);

    // ss_dec (minimal: input + out_norm + out_conv, positive bias so cells are occupied!)
    try t.rand("ss_dec.input_layer.weight", .{}, &.{ 32, 3, 3, 3, 8 }, .F32, 0.05);
    try t.fill("ss_dec.input_layer.bias", .{}, &.{32}, .F32, 0);
    try t.fill("ss_dec.out_layer.0.weight", .{}, &.{32}, .F32, 1);
    try t.fill("ss_dec.out_layer.0.bias", .{}, &.{32}, .F32, 0);
    try t.rand("ss_dec.out_layer.2.weight", .{}, &.{ 1, 3, 3, 3, 32 }, .F32, 0.05);
    try t.fill("ss_dec.out_layer.2.bias", .{}, &.{1}, .F32, 2.0);

    // gs_decoder
    try lin(&t, "gs_decoder.point_linear", .{}, TINY_GS_D, 3 + 3 * 32 * 2, true);
    try t.fill("gs_decoder.perceiver.blocks.0.kv_linear.weight", .{}, &.{ TINY_LAT_D, TINY_LAT_D }, .F32, 0.1);
    try t.fill("gs_decoder.perceiver.blocks.0.ca_ln.weight", .{}, &.{TINY_GS_D}, .F32, 1);
    try t.fill("gs_decoder.perceiver.blocks.0.ca_ln.bias", .{}, &.{TINY_GS_D}, .F32, 0);
    try t.fill("gs_decoder.perceiver.blocks.0.ca_layer.layernorm_q.weight", .{}, &.{TINY_GS_D}, .F32, 1);
    try t.fill("gs_decoder.perceiver.blocks.0.ca_layer.layernorm_q.bias", .{}, &.{TINY_GS_D}, .F32, 0);
    try t.fill("gs_decoder.perceiver.blocks.0.ca_layer.layernorm_kv.weight", .{}, &.{TINY_LAT_D}, .F32, 1);
    try t.fill("gs_decoder.perceiver.blocks.0.ca_layer.layernorm_kv.bias", .{}, &.{TINY_LAT_D}, .F32, 0);
    try lin(&t, "gs_decoder.perceiver.blocks.0.ca_layer.linear_q", .{}, TINY_GS_D, TINY_GS_D, true);
    try lin(&t, "gs_decoder.perceiver.blocks.0.ca_layer.linear_kv", .{}, TINY_GS_D * 2, TINY_LAT_D, true);
    try lin(&t, "gs_decoder.perceiver.blocks.0.ca_layer.linear_out", .{}, TINY_GS_D, TINY_GS_D, true);
    try t.fill("gs_decoder.perceiver.blocks.0.ca_layer.rmsnorm_q.scale", .{}, &.{TINY_GS_D}, .F32, 1);
    try t.fill("gs_decoder.perceiver.blocks.0.ca_layer.rmsnorm_k.scale", .{}, &.{TINY_GS_D}, .F32, 1);
    try lin(&t, "gs_decoder.perceiver.blocks.0.ca_mlp.w1", .{}, TINY_GS_D * 4, TINY_GS_D, false);
    try lin(&t, "gs_decoder.perceiver.blocks.0.ca_mlp.w2", .{}, TINY_GS_D * 4, TINY_GS_D, false);
    try lin(&t, "gs_decoder.perceiver.blocks.0.ca_mlp.w3", .{}, TINY_GS_D, TINY_GS_D * 4, false);
    for (0..2) |j| {
        try t.fill("gs_decoder.perceiver.blocks.0.ln1_layers.{d}.weight", .{j}, &.{TINY_GS_D}, .F32, 1);
        try t.fill("gs_decoder.perceiver.blocks.0.ln1_layers.{d}.bias", .{j}, &.{TINY_GS_D}, .F32, 0);
        try lin(&t, "gs_decoder.perceiver.blocks.0.sa_layers.{d}.linear_qkv", .{j}, 3 * TINY_GS_D, TINY_GS_D, true);
        try lin(&t, "gs_decoder.perceiver.blocks.0.sa_layers.{d}.linear_out", .{j}, TINY_GS_D, TINY_GS_D, true);
        try t.fill("gs_decoder.perceiver.blocks.0.sa_layers.{d}.rmsnorm_q.scale", .{j}, &.{TINY_GS_D}, .F32, 1);
        try t.fill("gs_decoder.perceiver.blocks.0.sa_layers.{d}.rmsnorm_k.scale", .{j}, &.{TINY_GS_D}, .F32, 1);
        try t.fill("gs_decoder.perceiver.blocks.0.ln2_layers.{d}.weight", .{j}, &.{TINY_GS_D}, .F32, 1);
        try t.fill("gs_decoder.perceiver.blocks.0.ln2_layers.{d}.bias", .{j}, &.{TINY_GS_D}, .F32, 0);
        try lin(&t, "gs_decoder.perceiver.blocks.0.mlp_layers.{d}.w1", .{j}, TINY_GS_D * 4, TINY_GS_D, false);
        try lin(&t, "gs_decoder.perceiver.blocks.0.mlp_layers.{d}.w2", .{j}, TINY_GS_D * 4, TINY_GS_D, false);
        try lin(&t, "gs_decoder.perceiver.blocks.0.mlp_layers.{d}.w3", .{j}, TINY_GS_D, TINY_GS_D * 4, false);
    }
    try t.fill("gs_decoder.gs_output_shape_mlp.final_layer.norm_final.weight", .{}, &.{TINY_GS_D}, .F32, 1);
    try t.fill("gs_decoder.gs_output_shape_mlp.final_layer.norm_final.bias", .{}, &.{TINY_GS_D}, .F32, 0);
    try lin(&t, "gs_decoder.gs_output_shape_mlp.final_layer.linear", .{}, TINY_GS_EXP * gs_dec.SHAPE_DIM, TINY_GS_D, true);
    try t.fill("gs_decoder.gs_output_color_mlp.final_layer.norm_final.weight", .{}, &.{TINY_GS_D}, .F32, 1);
    try t.fill("gs_decoder.gs_output_color_mlp.final_layer.norm_final.bias", .{}, &.{TINY_GS_D}, .F32, 0);
    try lin(&t, "gs_decoder.gs_output_color_mlp.final_layer.linear", .{}, TINY_GS_EXP * gs_dec.COLOR_DIM, TINY_GS_D, true);
    return t.bytes();
}

fn tinyCutoutPng(a: std.mem.Allocator) ![]u8 {
    const w: u32 = @intCast(TINY_IMG);
    const h: u32 = @intCast(TINY_IMG);
    const pix = try a.alloc(u8, w * h * 4);
    defer a.free(pix);
    @memset(pix, 0);
    for (4..12) |y| {
        for (4..12) |x| {
            const idx = (y * w + x) * 4;
            pix[idx + 0] = 200;
            pix[idx + 1] = 100;
            pix[idx + 2] = 60;
            pix[idx + 3] = 255;
        }
    }
    return @import("../../sdk/media/png.zig").encodeRgba(a, pix, w, h);
}

pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    return .{
        .files = try a.dupe(sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes = tiny_config },
            .{ .name = "dinov2.safetensors", .bytes = try tinyDinoPack(a) },
            .{ .name = "generator.safetensors", .bytes = try tinyGenPack(a) },
            .{ .name = "gs_decoder.safetensors", .bytes = try tinyGsPack(a) },
        }),
        .body = "{\"image\":\"x\",\"steps\":1,\"seed\":7}",
        .inputs = try a.dupe([]const u8, &.{try tinyCutoutPng(a)}),
    };
}

// ── tests ──

const testing = std.testing;

test {
    _ = config;
    _ = image;
    _ = C;
    _ = dinov2;
    _ = dit_imf;
    _ = dit;
    _ = voxel;
    _ = gs_dec;
    _ = mesh_dec;
    _ = flexicubes;
}

fn parsed(json: []const u8) !Parsed {
    var b = job.Body.parse(testing.allocator, json).?;
    defer b.deinit();
    return parseOpts(&b);
}

test "flito: request fields are parsed and invalid/unknown fields refused by name" {
    const d = (try parsed("{}")).ok;
    try testing.expectEqual(Geometry.discs, d.geometry);
    try testing.expectEqual(@as(u64, 42), d.seed);
    try testing.expect(d.crop);

    const o = (try parsed("{\"geometry\":\"mesh\",\"seed\":9,\"steps\":4,\"remove_bg\":false,\"crop\":false}")).ok;
    try testing.expectEqual(Geometry.mesh, o.geometry);
    try testing.expectEqual(@as(u64, 9), o.seed);
    try testing.expectEqual(@as(u32, 4), o.steps.?);
    try testing.expectEqual(false, o.remove_bg.?);
    try testing.expectEqual(false, o.crop);

    const bad_cases = [_][]const u8{
        "{\"geometry\":\"voxel\"}",
        "{\"steps\":0}",
        "{\"steps\":999}",
        "{\"seed\":-1}",
        "{\"remove_bg\":\"yes\"}",
        "{\"crop\":1}",
        "{\"unknown_field\":123}",
    };
    for (bad_cases) |j| {
        const res = try parsed(j);
        try testing.expect(res == .bad or res == .unknown);
    }
}

fn cosAndRmsRatio(a: []const f32, b: []const f32) struct { cos: f64, rms_ratio: f64 } {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a, b) |x, y| {
        const fx: f64 = x;
        const fy: f64 = y;
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    const denom = @sqrt(na * nb);
    return .{
        .cos = if (denom > 0) dot / denom else 0,
        .rms_ratio = if (nb > 0) @sqrt(na / nb) else 0,
    };
}

test "flito oracle: cond_tokens and latents match ml-flito reference" {
    const env_mod = @import("../../env.zig");
    const pack_dir = std.mem.span(env_mod.get(.FLITO_ORACLE_PACK) orelse return error.SkipZigTest);
    const fx_dir = std.mem.span(env_mod.get(.FLITO_ORACLE_DIR) orelse return error.SkipZigTest);

    const io = std.Io.Threaded.global_single_threaded.io();
    const cfg = try config.PackConfig.load(io, testing.allocator, pack_dir);
    var dino_w = try loadSafetensorsCpu(testing.allocator, pack_dir, "dinov2.safetensors");
    defer dino_w.deinit();
    var gen_w = try loadSafetensorsCpu(testing.allocator, pack_dir, "generator.safetensors");
    defer gen_w.deinit();

    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpu = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(gpu);
    const st: C.Stream = gpu;

    var fx_w = try resident.loadWeightsFile(testing.allocator, fx_dir, "fixtures.safetensors");
    defer fx_w.deinit();

    const img_premul = fx_w.get("image_premul") orelse return error.MissingFixtureTensor;
    const img_alpha = fx_w.get("image_alpha") orelse return error.MissingFixtureTensor;
    const ref_cond = fx_w.get("cond_tokens") orelse return error.MissingFixtureTensor;
    try mlx.check(mlx.mlx_array_eval(ref_cond));

    var dino = try dinov2.SpatialDino.load(testing.allocator, &dino_w, &gen_w, dinoCfgOf(cfg));
    defer dino.deinit();

    var sc = Scope.init(testing.allocator, st);
    defer sc.deinit();
    const sz: c_int = @intCast(cfg.dino_image_size);
    const rgb_nhwc = try sc.reshape(img_premul, &.{ 1, sz, sz, 3 });
    const a_nhwc = try sc.reshape(img_alpha, &.{ 1, sz, sz, 1 });
    const got_cond = try dino.forward(st, rgb_nhwc, a_nhwc);
    defer _ = mlx.mlx_array_free(got_cond);
    try mlx.check(mlx.mlx_array_eval(got_cond));

    const n = mlx.mlx_array_size(ref_cond);
    const got_p = mlx.mlx_array_data_float32(got_cond).?;
    const ref_p = mlx.mlx_array_data_float32(ref_cond).?;
    const m = cosAndRmsRatio(got_p[0..n], ref_p[0..n]);
    std.debug.print("[flito oracle] cond_tokens cos={d:.6} rms_ratio={d:.6}\n", .{ m.cos, m.rms_ratio });
    try testing.expect(m.cos > 0.999);
    try testing.expect(m.rms_ratio > 0.98 and m.rms_ratio < 1.02);

    // Check 1-step dit_imf latents using the exact fixture x0.
    const x0 = fx_w.get("x0") orelse return error.MissingFixtureTensor;
    const ref_lat = fx_w.get("latents") orelse return error.MissingFixtureTensor;
    try mlx.check(mlx.mlx_array_eval(x0));
    try mlx.check(mlx.mlx_array_eval(ref_lat));
    var imf = try dit_imf.DitImf.load(testing.allocator, &gen_w, .{
        .num_latent = cfg.num_latents,
        .dim_latent = cfg.latent_dim,
        .dim_hidden = cfg.dit_hidden_size,
        .dim_cond_token = cfg.dit_cond_dim,
        .num_shared_blocks = cfg.dit_blocks,
        .num_self_heads = cfg.dit_heads,
        .latent_mean = cfg.latent_mean,
        .latent_std = cfg.latent_std,
    });
    defer imf.deinit();
    const v_pred = try imf.forward(st, x0, 0.0, 1.0, got_cond);
    defer _ = mlx.mlx_array_free(v_pred);
    var lsc = Scope.init(testing.allocator, st);
    defer lsc.deinit();
    const x1 = try lsc.add(x0, v_pred);
    const got_lat = try lsc.add(try lsc.mul(x1, try lsc.scalar(cfg.latent_std)), try lsc.scalar(cfg.latent_mean));
    try mlx.check(mlx.mlx_array_eval(got_lat));
    const ln = mlx.mlx_array_size(ref_lat);
    const gl_p = mlx.mlx_array_data_float32(got_lat).?;
    const rl_p = mlx.mlx_array_data_float32(ref_lat).?;
    const lm = cosAndRmsRatio(gl_p[0..ln], rl_p[0..ln]);
    std.debug.print("[flito oracle] latents cos={d:.6} rms_ratio={d:.6}\n", .{ lm.cos, lm.rms_ratio });
    try testing.expect(lm.cos > 0.995);
    try testing.expect(lm.rms_ratio > 0.97 and lm.rms_ratio < 1.03);

    // Check voxel_decoder + ss_dec -> occ_ijk IoU.
    var gs_w = try loadSafetensorsCpu(testing.allocator, pack_dir, "gs_decoder.safetensors");
    defer gs_w.deinit();
    var vdec = try voxel.SSLatentDecoder.load(testing.allocator, &gs_w, "voxel_decoder", voxelCfgOf(cfg));
    defer vdec.deinit();
    var sdec = try voxel.SparseStructureDecoder.load(testing.allocator, &gs_w, "ss_dec");
    defer sdec.deinit();

    var vsc = Scope.init(testing.allocator, st);
    defer vsc.deinit();
    const ss_lat = try vdec.forward(&vsc, ref_lat);
    const occ_logits = try sdec.forward(&vsc, ss_lat);
    try mlx.check(mlx.mlx_array_eval(occ_logits));
    const occ_res: u32 = @intCast(mlx.mlx_array_shape(occ_logits)[1]);
    const occ_data = mlx.mlx_array_data_float32(occ_logits).?;
    var got_occ = try voxel.extractOccupied(testing.allocator, occ_data[0..mlx.mlx_array_size(occ_logits)], occ_res, 0.0);
    defer got_occ.deinit(testing.allocator);

    const ref_occ = fx_w.get("occ_ijk") orelse return error.MissingFixtureTensor;
    try mlx.check(mlx.mlx_array_eval(ref_occ));
    const ref_m: usize = @intCast(mlx.mlx_array_shape(ref_occ)[0]);
    const ref_ijk = mlx.mlx_array_data_int32(ref_occ).?[0 .. ref_m * 3];

    var ref_set = std.AutoHashMap(u64, void).init(testing.allocator);
    defer ref_set.deinit();
    const r64: u64 = occ_res;
    for (0..ref_m) |i| {
        const key = (@as(u64, @intCast(ref_ijk[i * 3 + 0])) * r64 + @as(u64, @intCast(ref_ijk[i * 3 + 1]))) * r64 + @as(u64, @intCast(ref_ijk[i * 3 + 2]));
        try ref_set.put(key, {});
    }
    var inter: usize = 0;
    for (0..got_occ.count) |i| {
        const key = (@as(u64, @intCast(got_occ.ijk[i * 3 + 0])) * r64 + @as(u64, @intCast(got_occ.ijk[i * 3 + 1]))) * r64 + @as(u64, @intCast(got_occ.ijk[i * 3 + 2]));
        if (ref_set.contains(key)) inter += 1;
    }
    const uni = ref_m + got_occ.count - inter;
    const iou: f64 = if (uni > 0) @as(f64, @floatFromInt(inter)) / @as(f64, @floatFromInt(uni)) else 1.0;
    std.debug.print("[flito oracle] occ_ijk got={d} ref={d} inter={d} IoU={d:.6}\n", .{ got_occ.count, ref_m, inter, iou });
    try testing.expect(iou > 0.99);

    // Check gs_decoder outputs (1-to-1 on fixture occ_ijk).
    const ref_xyz_w = try testing.allocator.alloc(f32, ref_m * 3);
    defer testing.allocator.free(ref_xyz_w);
    const inv_res = 2.0 / @as(f32, @floatFromInt(occ_res));
    for (0..ref_m) |i| {
        ref_xyz_w[i * 3 + 0] = (@as(f32, @floatFromInt(ref_ijk[i * 3 + 0])) + 0.5) * inv_res - 1.0;
        ref_xyz_w[i * 3 + 1] = (@as(f32, @floatFromInt(ref_ijk[i * 3 + 1])) + 0.5) * inv_res - 1.0;
        ref_xyz_w[i * 3 + 2] = (@as(f32, @floatFromInt(ref_ijk[i * 3 + 2])) + 0.5) * inv_res - 1.0;
    }
    var gdec = try gs_dec.GaussianDecoderXv.load(testing.allocator, &gs_w, "gs_decoder", gsCfgOf(cfg));
    defer gdec.deinit();
    var gsc = Scope.init(testing.allocator, st);
    defer gsc.deinit();
    const lat_2d = try gsc.reshape(ref_lat, &.{ @intCast(cfg.num_latents), @intCast(cfg.latent_dim) });
    var got_gs = try gdec.decode(&gsc, lat_2d, ref_xyz_w, ref_m);
    defer got_gs.deinit(testing.allocator);

    const gs_checks = [_]struct { name: []const u8, got: []const f32, min_cos: f64 }{
        .{ .name = "gs_xyz", .got = got_gs.xyz, .min_cos = 0.999 },
        .{ .name = "gs_rot", .got = got_gs.rot, .min_cos = 0.99 },
        .{ .name = "gs_scale", .got = got_gs.scale, .min_cos = 0.999 },
        .{ .name = "gs_opacity", .got = got_gs.opacity, .min_cos = 0.999 },
        .{ .name = "gs_dc", .got = got_gs.dc, .min_cos = 0.99 },
    };
    for (gs_checks) |ch| {
        const rt = fx_w.get(ch.name) orelse return error.MissingFixtureTensor;
        try mlx.check(mlx.mlx_array_eval(rt));
        const rp = mlx.mlx_array_data_float32(rt).?[0..ch.got.len];
        const cm = cosAndRmsRatio(ch.got, rp);
        std.debug.print("[flito oracle] {s} cos={d:.6} rms_ratio={d:.6}\n", .{ ch.name, cm.cos, cm.rms_ratio });
        try testing.expect(cm.cos > ch.min_cos);
        try testing.expect(cm.rms_ratio > 0.97 and cm.rms_ratio < 1.03);
    }
}
