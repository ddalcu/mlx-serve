//! MiniMax-H3-Image's generation, staged like H3's: the H3 text encoder (with its vision tower when references
//! ride along), then the DiT's six PDD steps, then the 2D image VAE. Each stage is freed before the next one loads,
//! or kept for the next request (`Request.resident`).
//! The sequence is H3's REF2VA layout at one latent frame with no audio: `[text | each reference | target]`
//! (diffusers `MiniMaxH3ImageModularPipeline`).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const log = @import("../../sdk/util/log.zig");
const crt = @import("../../sdk/util/crt.zig");
const model_mod = @import("../../sdk/weights/load.zig");
const lora_mod = @import("../../sdk/weights/lora.zig");
const gen_sse = @import("../../sdk/media/progress.zig");
const preview = @import("../../sdk/media/preview.zig");
const preview_mlx = @import("../../sdk/media/preview_mlx.zig");
const tok_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const mage_flow = @import("../mage_flow/mage_flow.zig");
const h3 = @import("../minimax_h3/h3.zig");
const vae = @import("../minimax_h3/vae.zig");
const config = @import("config.zig");

const S = mlx.mlx_stream;
const A = mlx.mlx_array;

/// Tokens the prompt (and each reference label) keeps.
pub const MAX_PROMPT_TOKENS = 4096;
/// Reference rows are held at this clock for every step, noised just short of clean.
pub const REFERENCE_T: f64 = h3.VISUAL_COND_TIMESTEP;

/// One edit reference, decoded by the caller at the sizes `config.boundShortEdge` chose.
pub const Ref = struct {
    /// [1, 3, 1, H, W] in [-1, 1] at the VAE size, cropped top-left to whole VAE cells (multiples of 16).
    pixels: A,
    /// [1, 3, 1, h, w] in [-1, 1] at the vision tower's canvas (`h3v.fitCanvas`).
    vision: A,
};

pub const Request = struct {
    prompt: []const u8,
    /// The canvas (multiples of 32).
    width: u32,
    height: u32,
    seed: u64,
    refs: []const Ref = &.{},
    lora_paths: []const []const u8 = &.{},
    lora_scales: []const f32 = &.{},
    /// The DiT's block linears as MXFP8 copies (`config.fp8`).
    fp8: bool = false,
    /// Where every stage stays loaded for the next request; null frees each one after its use.
    resident: ?*h3.Resident = null,
    /// What `resident` reports as held once the DiT is in.
    resident_bytes: u64 = 0,
};

pub const Paths = struct {
    dir: []const u8,

    fn file(self: Paths, a: std.mem.Allocator, name: []const u8) ![]u8 {
        return std.fs.path.join(a, &.{ self.dir, name });
    }
};

/// RGB [1, 3, height, width] in [0, 1], f32. Caller frees.
pub fn generate(a: std.mem.Allocator, io: std.Io, paths: Paths, g: *const config.Geometry, req: Request, progress: ?gen_sse.Progress, s: S) !A {
    if (req.lora_paths.len > lora_mod.MAX_LORAS) return error.TooManyLoras;
    var lora_scales: [lora_mod.MAX_LORAS]f32 = undefined;
    for (req.lora_paths, 0..) |_, i| lora_scales[i] = if (i < req.lora_scales.len) req.lora_scales[i] else 1.0;

    const dt = mlx.mlx_dtype.bfloat16;
    const lat_h = req.height / vae.VAE_RATIO;
    const lat_w = req.width / vae.VAE_RATIO;
    const pdd = try h3.Pdd.fromSigmas(g.grid());
    const steps = pdd.steps();
    log.info("[minimax-h3-image] {d}x{d}, {d} reference(s), {d} steps\n", .{ req.width, req.height, req.refs.len, steps });
    var clock: Lap = .{ .t = crt.monotonicMs() };
    var local = h3.Resident.init(a);
    defer _ = local.release();
    const keep = req.resident != null;
    const held = req.resident orelse &local;
    held.in_use = true;
    defer held.in_use = false;
    // Half a set would stay loaded and count as nothing held.
    errdefer if (held.dit == null) {
        _ = held.release();
    };

    // The DiT runs every forward at prefill width, where the dequant+GEMM route wins (as H3's video run).
    const dq_prev = mage_flow.mf_dq_gemm_override;
    mage_flow.mf_dq_gemm_override = @as(?usize, 2048);
    defer mage_flow.mf_dq_gemm_override = dq_prev;

    // ── 1. references -> condition rows (the VAE encoder, freed before the text encoder loads) ──
    var cond_rows: ?A = null;
    defer if (cond_rows) |c| {
        _ = mlx.mlx_array_free(c);
    };
    const blocks = try a.alloc(h3.RefBlock, req.refs.len);
    defer a.free(blocks);
    if (req.refs.len > 0) {
        if (progress) |p| p.emit("Encoding references", 0, steps);
        cond_rows = try encodeReferences(a, paths, req, blocks, s);
        log.info("[minimax-h3-image] {d} reference(s) -> {d} condition rows ({d} ms)\n", .{ req.refs.len, mlx.getShape(cond_rows.?)[0], clock.lap() });
    }

    // ── 2. the presentation: `Picture i: ` + a vision block per reference, then the prompt, raw ids ──
    if (progress) |p| p.emit("Encoding prompt", 0, steps);
    if (held.tokenizer == null) held.tokenizer = try tok_mod.loadTokenizerAny(io, held.allocator, paths.dir);
    const tok = &held.tokenizer.?;
    var owned: std.ArrayList([]i32) = .empty;
    var pairs: std.ArrayList(A) = .empty;
    var present: std.ArrayList(h3.PresentItem) = .empty;
    defer {
        for (owned.items) |x| a.free(x);
        owned.deinit(a);
        for (pairs.items) |x| _ = mlx.mlx_array_free(x);
        pairs.deinit(a);
        present.deinit(a);
    }
    var label: [32]u8 = undefined;
    for (req.refs, 0..) |r, i| {
        // The label carries no angle brackets, unlike the `<Picture i>` the prompt refers to it by.
        try owned.append(a, try encodeIds(a, tok, try std.fmt.bufPrint(&label, "Picture {d}: ", .{i + 1})));
        try present.append(a, .{ .text = owned.items[owned.items.len - 1] });
        const shp = mlx.getShape(r.vision);
        const vh: u32 = @intCast(shp[shp.len - 2]);
        const vw: u32 = @intCast(shp[shp.len - 1]);
        try pairs.append(a, try h3.stillAsFramePair(r.vision, s));
        try present.append(a, .{ .vision = .{ .frames = pairs.items[pairs.items.len - 1], .grid = h3.h3v.gridFor(vh, vw) } });
    }
    try owned.append(a, try encodeIds(a, tok, req.prompt));
    try present.append(a, .{ .text = owned.items[owned.items.len - 1] });

    // ── 3. the text encoder ──
    var enc = blk: {
        defer if (!keep) held.dropTextEncoder();
        const te_path = try paths.file(a, "text_encoder.safetensors");
        defer a.free(te_path);
        const te = try held.textEncoder(te_path, g.h3.te, req.refs.len > 0, dt, s);
        var e = try te.encodeItems(a, present.items, s);
        errdefer e.deinit();
        try mlx.check(mlx.mlx_array_eval(e.hidden));
        break :blk e;
    };
    defer enc.deinit();
    _ = mlx.mlx_clear_cache();
    const text_len: u32 = @intCast(mlx.getShape(enc.hidden)[0]);
    log.info("[minimax-h3-image] prompt encoded: {d} rows, encoder {s} ({d} ms)\n", .{ text_len, if (keep) "kept" else "released", clock.lap() });

    // ── 4. the DiT: six PDD steps, one head each ──
    var layout = try h3.PackedLayout.initFull(a, text_len, 1, lat_h, lat_w, 0, &.{}, 1, blocks);
    defer layout.deinit();
    layout.text_tags = enc.tags;
    const sigmas = try pdd.sigmas(a, 1.0);
    defer a.free(sigmas);
    const clock_cfg: h3.StepClock = .{ .visual = REFERENCE_T, .max_t = pdd.max_t };

    const n_rows: c_int = @intCast((lat_h / h3.PATCH_H) * (lat_w / h3.PATCH_W));
    var x = try h3.randomNormal(&[_]c_int{ n_rows, @intCast(g.h3.dit.videoPatchDim()) }, req.seed, mlx.mlx_dtype.float32, s);
    defer _ = mlx.mlx_array_free(x);
    {
        defer if (!keep) held.dropDit();
        const model = try imageDit(held, paths, g, &pdd, sigmas[0 .. steps + 1], req.lora_paths, lora_scales[0..req.lora_paths.len], req.fp8, dt, s);
        held.bytes = req.resident_bytes;
        const refined = try model.refineText(enc.hidden, s);
        defer _ = mlx.mlx_array_free(refined);
        var rope = try h3.buildRope(a, &layout, model.inv_freq, dt, s);
        defer rope.deinit();
        try mlx.check(mlx.mlx_array_eval(refined));
        log.info("[minimax-h3-image] dit ready, {d} rows ({d} ms)\n", .{ layout.seq_len, clock.lap() });

        for (0..steps) |i| {
            var plan = try h3.buildTimestepPlanGlobal(a, &layout, sigmas[i], 1.0, 1.0, clock_cfg, model.adaln_tables.?.ts);
            defer plan.deinit();
            var heads = try model.pddHeads(&pdd, @intCast(i), 1.0, 1.0, s);
            defer heads.deinit();
            var sg = ops.Graph.init(a, s);
            defer sg.deinit();
            const rows_in = if (cond_rows) |c| try sg.concat(&.{ c, x }, 0) else x;
            var out = try model.forward(&layout, &plan, refined, rows_in, .{ .ctx = null }, rope, heads, 1.0, null, true, s);
            defer out.deinit();
            // `forward` hands back the denoise direction (-v): x += -v * (sigma_next - sigma), the velocity form.
            const nx = sg.escape(try sg.add(x, try sg.mul(out.video, try sg.scalar(@floatCast(sigmas[i + 1] - sigmas[i]), .float32))));
            _ = mlx.mlx_array_free(x);
            x = nx;
            try mlx.check(mlx.mlx_array_eval(x));
            _ = mlx.mlx_clear_cache();
            if (progress) |p| {
                if (p.boundary()) return error.Cancelled;
                const step_n: u32 = @intCast(i + 1);
                preview_mlx.step(
                    p,
                    &sg,
                    x,
                    out.video,
                    @floatCast(sigmas[i + 1]),
                    preview.minimax_h3,
                    H3PreviewCtx{ .lat_h = lat_h, .lat_w = lat_w },
                    unpackH3Preview,
                    "Generating",
                    step_n,
                    steps,
                );
            }
            log.info("[minimax-h3-image] step {d}/{d} sigma {d:.4} ({d} ms)\n", .{ i + 1, steps, sigmas[i], clock.lap() });
        }
    }
    _ = mlx.mlx_clear_cache();

    // ── 5. the image VAE ──
    if (progress) |p| p.emit("Decoding image", steps, steps);
    const z = try h3.unpatchifyVideoRows(x, 1, lat_h, lat_w, s);
    defer _ = mlx.mlx_array_free(z);
    const vae_path = try paths.file(a, "image_vae.safetensors");
    defer a.free(vae_path);
    // The released VAE is f32 and its decoder normalizes in f32: it is small, so it runs as shipped. On CUDA its blocks
    // multiply in bf16, an error below the picture's 8-bit rounding.
    var vae_cfg = g.h3.vae;
    vae_cfg.bf16_blocks = mlx.cudaAvailable();
    const decoder = try held.videoDecoder(vae_path, vae_cfg, .float32, s);
    const rgb = try vae.decodeImage(decoder, z, a, s);
    errdefer _ = mlx.mlx_array_free(rgb);
    try mlx.check(mlx.mlx_array_eval(rgb));
    _ = mlx.mlx_clear_cache();
    log.info("[minimax-h3-image] decoded ({d} ms)\n", .{clock.lap()});
    return rgb;
}

/// `held`'s DiT, loaded when it has none or its adapters differ. An adapter folds into the modulation tables and the
/// weights behind them are gone, so other adapters need the file again.
fn imageDit(held: *h3.Resident, paths: Paths, g: *const config.Geometry, pdd: *const h3.Pdd, sigmas: []const f64, lora_paths: []const []const u8, lora_scales: []const f32, fp8: bool, dt: mlx.mlx_dtype, s: S) !*h3.Model {
    if (held.lora_bound and held.stack.matches(lora_paths, lora_scales)) {
        log.info("[minimax-h3-image] dit: resident hit\n", .{});
        return &held.dit.?;
    }
    held.dropDit();
    errdefer held.dropDit();
    const a = held.allocator;
    const path = try paths.file(a, "transformer.safetensors");
    defer a.free(path);
    held.dit = try h3.loadDit(a, path, g.h3.dit, dt, s);
    const model = &held.dit.?;
    if (model.hasAudio()) return error.NotAnImageDit;
    if (fp8) try model.toMxfp8(s);
    try h3.checkPddHeads(@intCast(mlx.getShape(model.video_out_w)[0]), 0, model.cfg, pdd);
    // Bound before the tables are built, so an AdaLN delta folds into them.
    try h3.bindLoras(a, &held.stack, model, lora_paths, lora_scales, false);
    const ts = try scheduleTs(a, sigmas);
    defer a.free(ts);
    try model.precomputeTables(ts, ts.len - 1, s);
    try model.evalWeights();
    held.lora_bound = true;
    return model;
}

/// Every timestep a request on this pack can modulate from: its steps, then the references' clock.
fn scheduleTs(a: std.mem.Allocator, sigmas: []const f64) ![]h3.TimePair {
    const ts = try a.alloc(h3.TimePair, sigmas.len);
    for (sigmas[0 .. sigmas.len - 1], ts[0 .. sigmas.len - 1]) |sigma, *t| t.* = .same(1.0 - sigma);
    ts[sigmas.len - 1] = .same(REFERENCE_T);
    return ts;
}

/// Milliseconds since the previous lap, for the stage log.
const Lap = struct {
    t: i64,

    fn lap(self: *Lap) i64 {
        const now = crt.monotonicMs();
        defer self.t = now;
        return now - self.t;
    }
};

const H3PreviewCtx = struct {
    lat_h: u32,
    lat_w: u32,
};

fn unpackH3Preview(pg: *ops.Graph, x0: A, ctx: H3PreviewCtx) !A {
    return pg.adopt(try h3.unpatchifyVideoRows(x0, 1, ctx.lat_h, ctx.lat_w, pg.s));
}

/// Raw ids, no special tokens and no chat template, kept to `MAX_PROMPT_TOKENS`. Caller owns.
fn encodeIds(a: std.mem.Allocator, tok: *tok_mod.Tokenizer, text: []const u8) ![]i32 {
    const u = try tok.encode(a, text);
    defer a.free(u);
    const n = @min(u.len, MAX_PROMPT_TOKENS);
    const out = try a.alloc(i32, n);
    for (u[0..n], out) |v, *o| o.* = @intCast(v);
    return out;
}

/// Each reference's posterior SAMPLED (the released recipe), rounded to f16, normalized, patchified and noised to
/// `REFERENCE_T`, in reference order: the rows the layout reserved ahead of the target. Fills `blocks`.
fn encodeReferences(a: std.mem.Allocator, paths: Paths, req: Request, blocks: []h3.RefBlock, s: S) !A {
    const vae_path = try paths.file(a, "image_vae.safetensors");
    defer a.free(vae_path);
    var vw = try model_mod.loadWeightsSingleFile(a, vae_path);
    defer vw.deinit();
    var enc = try vae.Encoder.load(a, &vw, s);
    defer enc.deinit();
    var g = ops.Graph.init(a, s);
    defer g.deinit();
    var rows: [config.edit_ref_cap]A = undefined;
    for (req.refs, blocks, 0..) |r, *b, i| {
        // A scope per reference: its moments and sample are freed before the next one encodes.
        var rg = g.scope();
        defer rg.deinit();
        const full = try rg.adopt(try enc.imageMoments(r.pixels, a, s));
        // Cropped top-left to whole 2x2 patches, as the release crops its sample.
        const fs = ops.shape(full);
        const lh = fs[3] - @mod(fs[3], 2);
        const lw = fs[4] - @mod(fs[4], 2);
        const m = try rg.slice(full, &.{ 0, 0, 0, 0, 0 }, &.{ fs[0], fs[1], fs[2], lh, lw });
        b.* = .{ .kind = .image, .latent_h = @intCast(lh), .latent_w = @intCast(lw) };
        const lat = try vae.samplePosterior(&rg, m, req.seed +% 2 +% i);
        const norm = try rg.adopt(try enc.normalize(lat, s));
        rows[i] = try g.keep(try rg.adopt(try h3.patchifyVideo(norm, s)));
    }
    const cat = try g.concat(rows[0..req.refs.len], 0);
    // x_t = t * x0 + (1 - t) * noise at t = 0.999, constant for the whole run.
    const noise = try g.adopt(try h3.randomNormal(ops.shape(cat), req.seed +% 1, mlx.mlx_dtype.float32, s));
    const out = try g.add(try g.mul(cat, try g.scalar(@floatCast(REFERENCE_T), .float32)), try g.mul(noise, try g.scalar(@floatCast(1.0 - REFERENCE_T), .float32)));
    try ops.eval(out);
    return g.escape(out);
}

test "minimax_h3_image: one schedule serves every step with and without references" {
    const a = std.testing.allocator;
    const sigmas = [_]f64{ 1.0, 0.5, 0.0 };
    const ts = try scheduleTs(a, &sigmas);
    defer a.free(ts);
    for ([_][]const h3.RefBlock{ &.{}, &.{.{ .kind = .image, .latent_h = 4, .latent_w = 4 }} }) |refs| {
        var layout = try h3.PackedLayout.initFull(a, 3, 1, 4, 4, 0, &.{}, 1, refs);
        defer layout.deinit();
        for (sigmas[0..2]) |sigma| {
            var plan = try h3.buildTimestepPlanGlobal(a, &layout, sigma, 1.0, 1.0, .{ .visual = REFERENCE_T }, ts);
            plan.deinit();
        }
    }
}

test "minimax_h3_image: the image VAE reconstructs a smooth picture through its posterior mean (MINIMAX_H3_IMAGE_MODEL)" {
    const dir = std.mem.span(std.c.getenv("MINIMAX_H3_IMAGE_MODEL") orelse return error.SkipZigTest);
    const a = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(cfg_path);
    const cfg_json = try std.Io.Dir.cwd().readFileAlloc(std.Io.Threaded.global_single_threaded.io(), cfg_path, a, .limited(1 << 20));
    defer a.free(cfg_json);
    const g = try config.geometry(a, cfg_json);
    const H = 256;
    const W = 256;
    var px: [3 * H * W]f32 = undefined;
    for (0..H) |y| for (0..W) |x| {
        const fy: f32 = @floatFromInt(y);
        const fx: f32 = @floatFromInt(x);
        const disc: f32 = if ((fy - 128) * (fy - 128) + (fx - 100) * (fx - 100) < 60 * 60) 1 else 0;
        px[0 * H * W + y * W + x] = 0.8 * disc + 0.1;
        px[1 * H * W + y * W + x] = fy / H;
        px[2 * H * W + y * W + x] = fx / W;
    };
    var og = ops.Graph.init(a, s);
    defer og.deinit();
    const unit = try og.fromSlice(f32, &px, &.{ 1, 3, 1, H, W });
    const pixels = try og.addScalar(try og.mulScalar(unit, 2), -1);

    const vae_path = try std.fs.path.join(a, &.{ dir, "image_vae.safetensors" });
    defer a.free(vae_path);
    var vw = try model_mod.loadWeightsSingleFile(a, vae_path);
    defer vw.deinit();
    var enc = try vae.Encoder.load(a, &vw, s);
    defer enc.deinit();
    const m = try og.adopt(try enc.imageMoments(pixels, a, s));
    const z = try og.adopt(try enc.normalize(try og.sliceAxis(m, 1, 0, 24), s));
    var dec = try vae.Decoder.load(a, &vw, g.h3.vae, mlx.mlx_dtype.float32, s);
    defer dec.deinit();
    const c = try og.contiguous(try og.adopt(try vae.decodeImage(&dec, z, a, s)));
    try ops.eval(c);
    const out = mlx.mlx_array_data_float32(c).?[0 .. 3 * H * W];
    var err: f64 = 0;
    for (out, px) |o, p| err += @abs(o - p);
    err /= px.len;
    try std.testing.expect(err < 0.05);
}

test "minimax_h3_image live: the Latent2RGB preview resembles the decoded image (MINIMAX_H3_IMAGE_MODEL)" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const raw = std.c.getenv("MINIMAX_H3_IMAGE_MODEL") orelse return error.SkipZigTest;
    const dir = std.mem.sliceTo(raw, 0);
    if (dir.len == 0) return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(cfg_path);
    const cfg_json = try std.Io.Dir.cwd().readFileAlloc(std.Io.Threaded.global_single_threaded.io(), cfg_path, a, .limited(1 << 20));
    defer a.free(cfg_json);
    const g = try config.geometry(a, cfg_json);
    const vae_path = try std.fs.path.join(a, &.{ dir, "image_vae.safetensors" });
    defer a.free(vae_path);
    var vw = try model_mod.loadWeightsSingleFile(a, vae_path);
    defer vw.deinit();
    var enc = try vae.Encoder.load(a, &vw, s);
    defer enc.deinit();
    var dec = try vae.Decoder.load(a, &vw, g.h3.vae, mlx.mlx_dtype.float32, s);
    defer dec.deinit();

    const px_side: u32 = 256;
    const buf = try preview.perceptualTestFrame(a, px_side, vae.VAE_RATIO);
    defer a.free(buf);
    var og = ops.Graph.init(a, s);
    defer og.deinit();
    const img = try og.fromSlice(f32, buf, &.{ 1, 3, 1, px_side, px_side });
    const moments = try og.adopt(try enc.imageMoments(img, a, s));
    const lat = try og.contiguous(try og.adopt(try enc.normalize(try og.sliceAxis(moments, 1, 0, 24), s)));
    try ops.eval(lat);
    const lshp = mlx.getShape(lat);
    const lc: u32 = @intCast(lshp[1]);
    const lh: u32 = @intCast(lshp[3]);
    const lw: u32 = @intCast(lshp[4]);
    try std.testing.expectEqual(preview.minimax_h3.channels(), lc);
    const ldata = mlx.mlx_array_data_float32(lat) orelse return error.NoPixelData;
    const lat_host = ldata[0 .. @as(usize, lc) * lh * lw];

    const fit = try a.alloc(u8, @as(usize, lh) * lw * 3);
    defer a.free(fit);
    preview.latentSliceToRgb(preview.minimax_h3, lat_host, 1, lh, lw, 0, fit);
    const ctrl_map = preview.goldenAngleControlMap(24);
    const ctrl = try a.alloc(u8, @as(usize, lh) * lw * 3);
    defer a.free(ctrl);
    preview.latentSliceToRgb(ctrl_map, lat_host, 1, lh, lw, 0, ctrl);

    const dec_raw = try og.contiguous(try og.adopt(try vae.decodeImage(&dec, lat, a, s)));
    try ops.eval(dec_raw);
    const pshp = mlx.getShape(dec_raw);
    const oh: usize = @intCast(pshp[2]);
    const ow: usize = @intCast(pshp[3]);
    const pdata = mlx.mlx_array_data_float32(dec_raw) orelse return error.NoPixelData;
    const decoded = try a.alloc(u8, oh * ow * 3);
    defer a.free(decoded);
    for (0..oh) |y| for (0..ow) |x| for (0..3) |c| {
        const u = pdata[c * oh * ow + y * ow + x] * 255.0;
        decoded[(y * ow + x) * 3 + c] = @intFromFloat(@min(255.0, @max(0.0, u)));
    };
    const decoded_small = try preview.boxDownsampleRgb(a, decoded, @intCast(ow), @intCast(oh), lw, lh);
    defer a.free(decoded_small);

    const corr_fit = preview.rgbCorrelation(fit, decoded_small);
    const corr_ctrl = preview.rgbCorrelation(ctrl, decoded_small);
    const chroma_fit = preview.rgbChromaCorrelation(fit, decoded_small);
    const chroma_ctrl = preview.rgbChromaCorrelation(ctrl, decoded_small);
    std.debug.print(
        "[h3-image-preview] latent={d}x{d}x{d} decode={d}x{d} corr_fit={d:.4} corr_huewheel={d:.4} chroma_fit={d:.4} chroma_huewheel={d:.4}\n",
        .{ lc, lh, lw, oh, ow, corr_fit, corr_ctrl, chroma_fit, chroma_ctrl },
    );
    try std.testing.expect(corr_fit > 0.6);
    try std.testing.expect(corr_fit > corr_ctrl + 0.3);
    try std.testing.expect(chroma_fit > 0.7);
    try std.testing.expect(chroma_fit > chroma_ctrl + 0.3);
}
