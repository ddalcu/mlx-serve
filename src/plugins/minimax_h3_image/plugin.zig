//! MiniMax-H3-Image on the media table (`/v1/images/generations`, `/v1/images/edits`): text to image and multi-reference
//! editing (`image` + `ref_images`, `<Picture i>` in the prompt) over H3's text encoder and DiT, a six-step PDD student,
//! and the release's 2D image VAE. A request smaller than `min_generation_area` is generated on a larger canvas at its
//! aspect and resized back. The result is a PNG.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const job = @import("../../sdk/media/job.zig");
const log = @import("../../sdk/util/log.zig");
const mlx = @import("../../mlx/ffi.zig");
const lora = @import("../../sdk/weights/lora.zig");
const pool = @import("../../mlx/pool.zig");
const image_request = @import("../../sdk/media/image_request.zig");
const image_pixels = @import("../../sdk/media/image_pixels.zig");
const qvis = @import("../../sdk/vision/qwen_vision.zig");
const frame_in = @import("../../sdk/media/frame_in.zig");
const h3 = @import("../minimax_h3/h3.zig");
const h3_plugin = @import("../minimax_h3/plugin.zig");
const h3_bill = @import("../minimax_h3/config.zig");
const h3v = @import("../minimax_h3/vision.zig");
const image = @import("image.zig");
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
    .set_loras = &setLoras,
    .step = &step,
    .encode = &encode,
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;
const A = mlx.mlx_array;

/// Edit references keep their own size within these short-edge bounds (the VAE), the tower sees them at 1024.
const REF_SHORT_EDGE = [2]u32{ 1024, 2048 };
const VISION_SHORT_EDGE: u32 = 1024;

const Engine = struct {
    model_dir: []u8,
    stream: mlx.mlx_stream,
    owns_stream: bool,
    machine: abi.Machine,
    geometry: config.Geometry,
    /// The text encoder, DiT and VAE decoder kept loaded between requests while memory allows.
    resident: h3.Resident,
    png: []u8 = &.{},
    lora_paths: [lora.MAX_LORAS][]u8 = undefined,
    lora_scales: [lora.MAX_LORAS]f32 = undefined,
    lora_n: usize = 0,

    fn freeLoras(e: *Engine) void {
        for (e.lora_paths[0..e.lora_n]) |p| gpa.free(p);
        e.lora_n = 0;
    }
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    var buf: [1 << 20]u8 = undefined;
    var why: Verdict = .{};
    const cfg = ctx.dir.readFile("config.json", &buf, &why) orelse "{}";
    const geometry = config.geometry(gpa, cfg) catch |err| {
        out.* = Verdict.named(.failed, @errorName(err));
        return null;
    };
    const e = gpa.create(Engine) catch {
        out.* = Verdict.refuse(.failed, "minimax_h3_image: out of memory");
        return null;
    };
    const owns = ctx.stream.ctx == null;
    e.* = .{
        .model_dir = gpa.dupe(u8, ctx.model_dir.slice()) catch {
            gpa.destroy(e);
            out.* = Verdict.refuse(.failed, "minimax_h3_image: out of memory");
            return null;
        },
        .stream = if (owns) mlx.mlx_default_gpu_stream_new() else .{ .ctx = ctx.stream.ctx },
        .owns_stream = owns,
        .machine = if (ctx.machine) |m| m.* else .{},
        .geometry = geometry,
        .resident = h3.Resident.init(gpa),
    };
    e.resident.owner = e;
    h3.registerResident(&e.resident);
    return e;
}

fn unload(ep: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ep));
    h3.unregisterResident(&e.resident);
    _ = e.resident.release();
    e.freeLoras();
    gpa.free(e.png);
    gpa.free(e.model_dir);
    if (e.owns_stream) _ = mlx.mlx_stream_free(e.stream);
    gpa.destroy(e);
}

/// Validate adapter paths here before the staged text-encoder and DiT loads begin.
fn setLoras(ep: *anyopaque, loras: abi.Span(abi.Lora)) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    e.freeLoras();
    if (loras.len > lora.MAX_LORAS) return bad("too many LoRA adapters (max 8)");
    for (loras.slice()) |l| {
        lora.validatePath(l.path.slice()) catch {
            e.freeLoras();
            return Verdict.refuse(.unsupported, "'lora_paths' must be absolute paths to readable .safetensors files");
        };
        e.lora_paths[e.lora_n] = gpa.dupe(u8, l.path.slice()) catch {
            e.freeLoras();
            return Verdict.refuse(.busy, "out of memory");
        };
        e.lora_scales[e.lora_n] = l.scale;
        e.lora_n += 1;
    }
    return .ok;
}

fn bad(comptime why: []const u8) Verdict {
    return Verdict.refuse(.unsupported, why);
}

/// One upload decoded for the VAE (its bounded size, cropped top-left to whole 16-pixel cells) and for the tower.
fn decodeRef(bytes: []const u8, s: mlx.mlx_stream) ?image.Ref {
    const nat = image_pixels.nativeSize(bytes) orelse return null;
    const vae_sz = config.boundShortEdge(nat.w, nat.h, REF_SHORT_EDGE[0], REF_SHORT_EDGE[1]);
    const full = frame_in.pm1(gpa, bytes, vae_sz.h, vae_sz.w, .float32, s) orelse return null;
    defer _ = mlx.mlx_array_free(full);
    var px = mlx.mlx_array_new();
    const ch: c_int = @intCast(vae_sz.h / 16 * 16);
    const cw: c_int = @intCast(vae_sz.w / 16 * 16);
    if (mlx.mlx_slice(&px, full, &[_]c_int{ 0, 0, 0, 0, 0 }, 5, &[_]c_int{ 1, 3, 1, ch, cw }, 5, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, s) != 0) {
        _ = mlx.mlx_array_free(px);
        return null;
    }
    const vb = config.boundShortEdge(nat.w, nat.h, VISION_SHORT_EDGE, VISION_SHORT_EDGE);
    const vfit = h3v.fitCanvas(vb.h, vb.w);
    const vision = frame_in.pm1(gpa, bytes, vfit.h, vfit.w, .bfloat16, s) orelse {
        _ = mlx.mlx_array_free(px);
        return null;
    };
    return .{ .pixels = px, .vision = vision };
}

fn step(ep: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    const dir = req.dir orelse return Verdict.refuse(.failed, "minimax_h3_image: the host gave no pack dir");
    var body = job.Body.parse(gpa, req.body.slice()) orelse return bad("invalid JSON body");
    defer body.deinit();
    var inputs: [config.edit_ref_cap][]const u8 = undefined;
    const in = req.inputs.slice();
    const spec: image_request.Spec = .{ .edit = true, .edit_ref_cap = config.edit_ref_cap, .too_many_refs = "too many reference images (MiniMax-H3-Image takes at most 16, 'image' included)" };
    if (in.len > inputs.len) return Verdict.named(.unsupported, spec.too_many_refs);
    for (in, 0..) |x, i| inputs[i] = x.slice();
    const j = switch (image_request.parse(.{ .obj = body.parsed.value.object }, inputs[0..in.len], spec)) {
        .ok => |j| j,
        .bad => |v| return v,
    };
    if (j.mode == .variation) return bad("image-to-image (mode:\"variation\") is not available for MiniMax-H3-Image — send mode:\"edit\" with an instruction");
    const n_steps = e.geometry.n_sigmas - 1;
    if (j.steps != 0 and j.steps != n_steps) return req.refuseFmt(.unsupported, "this pack runs a fixed step count — omit 'steps'", "this pack is a distilled student that runs exactly {d} steps — omit 'steps' or send {d}", .{ n_steps, n_steps });
    var min_area = config.DEFAULT_MIN_AREA;
    if (body.get("min_generation_area")) |v| if (v != .null) {
        const n = body.uint("min_generation_area") orelse return bad("'min_generation_area' must be an integer in [1024, 16777216]");
        if (n < config.MIN_AREA_RANGE[0] or n > config.MIN_AREA_RANGE[1]) return bad("'min_generation_area' must be an integer in [1024, 16777216]");
        min_area = @intCast(n);
    };

    // An edit keeps the primary reference's aspect: at the requested budget, or at its own size.
    var out_w = j.req_w;
    var out_h = j.req_h;
    var srcs: [config.edit_ref_cap][]const u8 = undefined;
    var n_refs: usize = 0;
    if (j.mode == .edit) {
        srcs[0] = j.image.?;
        for (j.refs) |r| {
            n_refs += 1;
            srcs[n_refs] = r;
        }
        n_refs += 1;
        for (srcs[0..n_refs], 0..) |r, i| {
            const sz = image_pixels.nativeSize(r) orelse return req.refuseFmt(.unsupported, "a reference image could not be decoded (PNG/JPEG/WebP supported)", "could not decode reference {d} (PNG/JPEG/WebP supported)", .{i + 1});
            if (@min(sz.w, sz.h) < config.CANVAS_MULTIPLE) return req.refuseFmt(.unsupported, "a reference image needs at least 32 pixels on each side", "reference {d} is {d}x{d}: a reference needs at least 32 pixels on each side", .{ i + 1, sz.w, sz.h });
        }
        const nat = image_pixels.nativeSize(srcs[0]).?;
        const fit = if (j.size_given)
            image_request.resolveEditTargetSize(nat.w, nat.h, out_w, out_h, config.max_dim)
        else
            image_request.fitWithinCap(nat.w, nat.h, config.max_dim);
        out_w = fit.w;
        out_h = fit.h;
    }
    if (out_w < 16 or out_h < 16 or out_w > config.max_dim or out_h > config.max_dim) return bad("'size' sides must be in [16, 6272]");
    const canvas = config.canvasFor(out_w, out_h, min_area);
    if (canvas.w > config.max_dim or canvas.h > config.max_dim) return bad("the generation canvas passes 6272 on a side: lower 'min_generation_area' or pick a less extreme aspect");

    // Priced on the request's own sequence before any stage loads: a Metal OOM mid-step is uncatchable.
    var ref_dims: [config.edit_ref_cap][2]u32 = undefined;
    for (srcs[0..n_refs], 0..) |r, i| {
        const nat = image_pixels.nativeSize(r).?;
        const b = config.boundShortEdge(nat.w, nat.h, REF_SHORT_EDGE[0], REF_SHORT_EDGE[1]);
        ref_dims[i] = .{ b.w, b.h };
    }
    const rows = config.requestRows(canvas.w, canvas.h, ref_dims[0..n_refs]);
    const activations = h3_bill.activationBytes(rows, 0);
    const mem = h3_plugin.memNow(req);
    const loras = loraBytes(e);
    var fp8 = config.fp8(dir, &e.machine);
    var ask: h3_bill.PlanIn = .{
        // Kept or not, the DiT frees its modulation weights: the pack has one schedule. The adapters load beside it.
        .sizes = .{ .te = dir.fileBytes("text_encoder.safetensors"), .dit_file = config.ditResident(dir, &e.machine, fp8), .video_vae = dir.fileBytes("image_vae.safetensors"), .audio_vae = 0, .turbo_lora = loras },
        .precompute = false,
        .turbo = true,
        // On Metal the steps dwarf the loads: a kept set would cost its memory and save next to nothing.
        .may_keep = mlx.cudaAvailable() and h3_bill.residentEnabled(),
        .cache_now = e.resident.bytes,
        .host_avail = mem.host_avail,
        .total_ram = mem.total,
        .gpu_limit = mem.gpu_limit,
        .gpu_active = mem.gpu_active,
        // The FP8 copies are made on the GPU and stay there; only the packed file's weights can page.
        .weights_page = mlx.weightsPage() and !fp8,
        .activations = activations,
        .encode_held = 0,
        .init = false,
        .billed_lift = 0,
    };
    // A request too large beside the copies runs on the packed DiT before another model's idle set goes for it. That
    // DiT is not kept: the next request may fit the copies.
    if (fp8 and h3_bill.plan(ask).refused != null) {
        fp8 = false;
        ask.may_keep = false;
        ask.sizes.dit_file = config.ditResident(dir, &e.machine, false);
        ask.weights_page = mlx.weightsPage();
    }
    const plan = e.resident.plan(ask);
    if (plan.refused) |bill| {
        const gb = 1024.0 * 1024.0 * 1024.0;
        return req.refuseFmt(.too_large, "the canvas does not fit in memory: use a smaller size or fewer references", "a {d}x{d} canvas with {d} reference(s) needs ~{d:.1} GB ({d:.1} GB DiT{s} + {d:.1} GB for {d} sequence rows) but {d:.1} GB is available: use a smaller size, a lower 'min_generation_area' or fewer references", .{
            canvas.w,                                 canvas.h,                                   n_refs,
            @as(f64, @floatFromInt(bill.need)) / gb,  @as(f64, @floatFromInt(bill.dit)) / gb,     if (e.lora_n > 0) " and LoRAs" else "",
            @as(f64, @floatFromInt(activations)) / gb, rows,                                      @as(f64, @floatFromInt(bill.avail)) / gb,
        });
    }

    const s = e.stream;
    var refs: [config.edit_ref_cap]image.Ref = undefined;
    var decoded: usize = 0;
    defer for (refs[0..decoded]) |r| {
        _ = mlx.mlx_array_free(r.pixels);
        _ = mlx.mlx_array_free(r.vision);
    };
    for (srcs[0..n_refs], 0..) |r, i| {
        refs[i] = decodeRef(r, s) orelse return req.refuseFmt(.unsupported, "a reference image could not be decoded (PNG/JPEG/WebP supported)", "could not decode reference {d} (PNG/JPEG/WebP supported)", .{i + 1});
        decoded += 1;
    }
    if (canvas.w != out_w or canvas.h != out_h)
        log.info("[minimax-h3-image] {d}x{d} generated on a {d}x{d} canvas (min_generation_area {d})\n", .{ out_w, out_h, canvas.w, canvas.h, min_area });

    const limit = e.resident.liftLimit(plan);
    defer limit.restore();
    const io = std.Io.Threaded.global_single_threaded.io();
    var paths_c: [lora.MAX_LORAS][]const u8 = undefined;
    for (e.lora_paths[0..e.lora_n], 0..) |p, i| paths_c[i] = p;
    const rgb = image.generate(gpa, io, .{ .dir = e.model_dir }, &e.geometry, .{
        .prompt = j.prompt,
        .width = canvas.w,
        .height = canvas.h,
        .seed = j.seed,
        .refs = refs[0..n_refs],
        .lora_paths = paths_c[0..e.lora_n],
        .lora_scales = e.lora_scales[0..e.lora_n],
        .fp8 = fp8,
        .resident = if (plan.resident != null) &e.resident else null,
        .resident_bytes = if (plan.resident) |set| set + loras else 0,
    }, job.progressOf(progress), s) catch |err| return switch (err) {
        error.Cancelled => job.client_left,
        error.LoraNoMatch => bad("a LoRA has no modules matching MiniMax-H3-Image's DiT — wrong architecture for this adapter?"),
        error.BadLoraPath => bad("'lora_paths' must be absolute paths to .safetensors files"),
        error.TooManyLoras => bad("too many LoRA adapters (max 8)"),
        else => if (lora.lokrRefusal(err)) |why| Verdict.named(.unsupported, why) else blk: {
            log.warn("[minimax-h3-image] generation failed: {s}\n", .{@errorName(err)});
            break :blk job.failure(err, "MiniMax-H3-Image generation failed");
        },
    };
    defer _ = mlx.mlx_array_free(rgb);
    const png = encodeOutput(gpa, rgb, out_w, out_h, s) catch |err| return job.failure(err, "MiniMax-H3-Image generation failed");
    gpa.free(e.png);
    e.png = png;
    return .ok;
}

/// The adapters' file bytes; a path that cannot be read fails by name when it loads.
fn loraBytes(e: *const Engine) u64 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var n: u64 = 0;
    for (e.lora_paths[0..e.lora_n]) |p| n +|= (std.Io.Dir.cwd().statFile(io, p, .{}) catch continue).size;
    return n;
}

/// The canvas as PNG at the requested size: truncated to u8 first and Lanczos-resized as the release's processor does.
fn encodeOutput(a: std.mem.Allocator, rgb: mlx.mlx_array, out_w: u32, out_h: u32, s: mlx.mlx_stream) ![]u8 {
    var p = try image_pixels.toPixels8(a, rgb, s);
    defer p.deinit(a);
    if (p.w != out_w or p.h != out_h) {
        const sized = try qvis.resizeInterleavedPil(a, p.px, p.h, p.w, out_h, out_w, p.channels, .lanczos);
        a.free(p.px);
        p = .{ .px = sized, .w = out_w, .h = out_h, .channels = p.channels };
    }
    return image_pixels.encodePng(a, p);
}

fn encode(ep: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    if (e.png.len == 0) return Verdict.refuse(.failed, "minimax_h3_image: no finished job to encode");
    out.* = .of(e.png);
    return .ok;
}

// ── the tiny pack ──

/// H3's tiny DiT without its audio stream and two PDD heads, H3's tiny text encoder, and a one-block 2D image VAE
/// decoder at 32; a 64x64 request generated as asked (`min_generation_area` at its floor), two steps on CPU.
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    var dit = try h3_plugin.fixtureDit(a, false, 2);
    var te = try h3_plugin.fixtureTextEncoder(a);
    const vd = 32; // decoder width: 2 heads x 16
    var vae = sdk.tensors.Tensors.init(a, 104);
    try vae.rand("decoder.x_embedder.weight", .{}, &.{ vd, 24 }, .F32, 0.2);
    try vae.rand("decoder.x_embedder.bias", .{}, &.{vd}, .F32, 0.1);
    try vae.rand("decoder.register_tokens", .{}, &.{ 1, 4, vd }, .F32, 0.2);
    try vae.fill("decoder.norm_out.weight", .{}, &.{vd}, .F32, 1);
    try vae.fill("decoder.norm_out.bias", .{}, &.{vd}, .F32, 0);
    try vae.rand("decoder.proj_out.weight", .{}, &.{ 768, vd }, .F32, 0.2);
    try vae.rand("decoder.proj_out.bias", .{}, &.{768}, .F32, 0.1);
    try vae.rand("decoder.mask_token", .{}, &.{ 1, 1, vd }, .F32, 0.2);
    try vae.rand("post_quant_conv.weight", .{}, &.{ 24, 24, 1, 1 }, .F32, 0.2);
    try vae.rand("post_quant_conv.bias", .{}, &.{24}, .F32, 0.1);
    try vae.fill("latents_mean", .{}, &.{24}, .F32, 0);
    try vae.fill("latents_std", .{}, &.{24}, .F32, 1);
    const vp = "decoder.transformer_blocks.0.";
    inline for (.{ .{ "attn.to_qkv", 3 * vd, vd }, .{ "attn.to_out", vd, vd }, .{ "ff.w1", 8 * vd, vd }, .{ "ff.w2", vd, 4 * vd } }) |l| {
        try vae.rand(vp ++ l[0] ++ ".weight", .{}, &.{ l[1], l[2] }, .F32, 0.2);
        try vae.rand(vp ++ l[0] ++ ".bias", .{}, &.{l[1]}, .F32, 0.1);
    }
    inline for (.{ "norm1.weight", "norm2.weight", "scale1", "scale2" }) |n| try vae.fill(vp ++ n, .{}, &.{vd}, .F32, 1);

    return .{
        .files = try a.dupe(sdk.fixture.File, &.{
            .{ .name = "config.json", .bytes =
            \\{"model_type":"minimax_h3_image","partition":"image","tasks":["t2i","edit"],"pdd_sigmas":[1.0,0.5,0.0],
            \\ "transformer":{"hidden_size":64,"num_layers":1,"token_refiner_num_layers":1,"num_attention_heads":2,
            \\  "attention_head_dim":32,"ffn_hidden_size":64,"text_dim":64,"timestep_input_dim":32,
            \\  "time_embed_hidden_size":64,"time_embed_dim":32,"rope_inv_freq_len":4},
            \\ "text_encoder":{"hidden":64,"layers":1,"heads":2,"kv_heads":1,"head_dim":32,"intermediate":128},
            \\ "image_vae":{"layers":1,"heads":2,"head_dim":16}}
            },
            .{ .name = "tokenizer.json", .bytes = try sdk.byte_tokenizer.json(a, &.{}) },
            .{ .name = "transformer.safetensors", .bytes = try dit.bytes() },
            .{ .name = "text_encoder.safetensors", .bytes = try te.bytes() },
            .{ .name = "image_vae.safetensors", .bytes = try vae.bytes() },
        }),
        .body = "{\"prompt\":\"a red ball\",\"size\":\"64x64\",\"seed\":3,\"min_generation_area\":1024}",
    };
}

// ── tests ──

const testing = std.testing;

/// The PNG of a job that must succeed; a refusal fails the test with its reason.
fn okPng(pack: anytype, body: []const u8) ![]const u8 {
    return switch (try pack.run(body)) {
        .ok => |png| png,
        .refused => |v| {
            std.debug.print("refused: {s}\n", .{v.why.slice()});
            return error.Refused;
        },
    };
}

test "minimax_h3_image plugin: a seeded image on the tiny pack is a deterministic PNG; bad fields are refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const first = try arena.allocator().dupe(u8, try okPng(&pack, pack.fx.body));
    try testing.expectEqual(image_pixels.Size{ .w = 64, .h = 64 }, image_pixels.nativeSize(first).?);
    try testing.expectEqualStrings(first, try okPng(&pack, pack.fx.body));
    inline for (.{
        .{ "{}", "missing 'prompt'" },
        .{ "{\"prompt\":\"x\",\"steps\":4}", "this pack runs a fixed step count — omit 'steps'" },
        .{ "{\"prompt\":\"x\",\"min_generation_area\":12}", "'min_generation_area' must be an integer in [1024, 16777216]" },
        .{ "{\"prompt\":\"x\",\"size\":\"8000x512\"}", "'size' sides must be in [16, 6272]" },
        .{ "{\"prompt\":\"x\",\"mode\":\"edit\"}", "mode:\"edit\" needs an 'image' to edit" },
    }) |c| try testing.expectEqualStrings(c[1], (try pack.run(c[0])).refused.why.slice());
    const junk = [_]abi.Str{.of("not an image")};
    try testing.expectEqualStrings("a reference image could not be decoded (PNG/JPEG/WebP supported)", (try pack.runInputs("{\"prompt\":\"x\",\"mode\":\"edit\",\"image\":\"bm90\"}", &junk)).refused.why.slice());
}

test "minimax_h3_image plugin: a smaller request is generated on the minimum-area canvas and resized back" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    // 32x64 at 4096 px: the canvas doubles to 64x128 and the PNG comes back at the requested size.
    const png = try okPng(&pack, "{\"prompt\":\"x\",\"size\":\"32x64\",\"seed\":1,\"min_generation_area\":8192}");
    try testing.expectEqual(image_pixels.Size{ .w = 32, .h = 64 }, image_pixels.nativeSize(png).?);
}

test "minimax_h3_image plugin: a canvas past live memory is refused as too_large" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    const m: abi.Machine = .{ .ram_total = 1 << 30, .ram_available = h3_plugin.noRoom() };
    var buf: [512]u8 = undefined;
    var len: usize = 0;
    const dir = pack.mem.packDir();
    const req: abi.Request = .{ .body = .of(pack.fx.body), .machine = &m, .dir = &dir, .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
    const Quiet = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    const v = table.step(pack.engine, &req, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary });
    try testing.expect(v.code == .too_large);
    try testing.expect(std.mem.indexOf(u8, buf[0..len], "needs ~") != null);
}

test "minimax_h3_image plugin: a request too large beside the MXFP8 copies runs on the packed DiT" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try MediaPack.open(a);
    defer pack.close();
    const e: *Engine = @ptrCast(@alignCast(pack.engine));
    const want = try a.dupe(u8, try okPng(&pack, pack.fx.body));
    // The bill reads a 4-bit DiT, whose copies are twice its bytes; the tiny pack is what loads.
    var dit = sdk.tensors.Tensors.init(a, 1);
    try dit.words("blocks.0.attn.qkv_proj.weight", .{}, &.{ 4096, 512 });
    inline for (.{ "scales", "biases" }) |n| try dit.fill("blocks.0.attn.qkv_proj." ++ n, .{}, &.{ 4096, 64 }, .BF16, 1);
    const mem: @import("../../sdk/testing/fixture.zig").MemDir = .{ .files = &.{
        .{ .name = "transformer.safetensors", .bytes = try dit.bytes() },
        .{ .name = "text_encoder.safetensors", .bytes = "te" },
        .{ .name = "image_vae.safetensors", .bytes = "vae" },
    } };
    const dir = mem.packDir();
    e.machine = .{ .mxfp8 = true, .gpu_working_set = 1 << 30 };
    const packed_dit = config.ditResident(&dir, &e.machine, false);
    try testing.expect(config.fp8(&dir, &e.machine) and config.ditResident(&dir, &e.machine, true) > packed_dit);
    var m: abi.Machine = .{ .ram_total = 64 << 30, .ram_available = packed_dit + h3_bill.activationBytes(config.requestRows(64, 64, &.{}), 0) };
    const req: abi.Request = .{ .body = .of(pack.fx.body), .machine = &m, .dir = &dir };
    const Quiet = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(_: ?*anyopaque) callconv(.c) bool {
            return false;
        }
    };
    var video = h3.Resident.init(testing.allocator);
    h3.registerResident(&video);
    defer h3.unregisterResident(&video);
    video.bytes = 30 << 30;
    try testing.expect(table.step(e, &req, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary }).isOk());
    try testing.expectEqualStrings(want, e.png);
    try testing.expectEqual(30 << 30, video.bytes);
    // With too little memory for the packed DiT the idle set goes, and the room it leaves keeps no packed DiT.
    m.ram_available = packed_dit - 1;
    try testing.expect(table.step(e, &req, &.{ .ctx = null, .report = Quiet.report, .boundary = Quiet.boundary }).isOk());
    try testing.expectEqual(0, video.bytes);
    try testing.expect(!e.resident.held());
}

test "minimax_h3_image: live preview emits one JPEG per denoise step when opted in" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack.open(arena.allocator());
    defer pack.close();
    try pack.expectLivePreview(pack.fx.body);
}

test "minimax_h3_image plugin: CUDA keeps the set: it draws the staged image, reloads for other adapters, and leaves when memory is short" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !h3_bill.residentEnabled()) return error.SkipZigTest;
    if (mlx.maxRecommendedWorkingSet() < 12 << 30) return error.SkipZigTest; // the plan's margin alone is 10 GiB
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try MediaPack.open(a);
    defer pack.close();
    const e: *Engine = @ptrCast(@alignCast(pack.engine));
    const staged = try a.dupe(u8, try okPng(&pack, pack.fx.body));
    try testing.expect(!e.resident.held());

    // The scheduler runs a CUDA job under its load bill, which a kept set passes: the job lifts the limit for itself.
    const bill = 1 << 30;
    const orig = pool.Limit.set(bill);
    defer orig.restore();
    const Seen = struct {
        fn report(_: ?*anyopaque, _: abi.Str, _: u32, _: u32) callconv(.c) void {}
        fn boundary(ctx: ?*anyopaque) callconv(.c) bool {
            @as(*usize, @ptrCast(@alignCast(ctx.?))).* = pool.Limit.now();
            return false;
        }
    };
    var during: usize = 0;
    const progress: abi.Progress = .{ .ctx = &during, .report = Seen.report, .boundary = Seen.boundary };
    const dir = pack.mem.packDir();
    var m: abi.Machine = .{ .ram_total = 64 << 30, .ram_available = 60 << 30 };
    const req: abi.Request = .{ .body = .of(pack.fx.body), .machine = &m, .dir = &dir };
    try testing.expect(table.step(e, &req, &progress).isOk());
    try testing.expectEqualStrings(staged, e.png);
    try testing.expectEqual(mlx.cudaAvailable(), e.resident.held());
    if (!e.resident.held()) return;
    const encoder = e.resident.te.?.layers.ptr;
    const dit = e.resident.dit.?.blocks.ptr;
    const decoder = e.resident.video_decoder.?.blocks.ptr;
    try testing.expect(e.resident.bytes > 0);
    try testing.expect(during > bill);
    try testing.expectEqual(@as(usize, bill), pool.Limit.now());
    try testing.expect(table.step(e, &req, &progress).isOk());
    try testing.expectEqualStrings(staged, e.png);
    try testing.expect(encoder == e.resident.te.?.layers.ptr and dit == e.resident.dit.?.blocks.ptr and decoder == e.resident.video_decoder.?.blocks.ptr);

    // An AdaLN adapter lives in the tables alone: only a reloaded DiT can take it on, and only another one drops it.
    const path = try writeFixtureLora(a, pack.tmp.dir, "kept_adaln.safetensors", 204, &.{
        .{ "diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight", "diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight", 32, 18 * 64 },
    });
    try testing.expect(setLoras(e, .of(&[_]abi.Lora{.{ .path = .of(path), .scale = 1.0 }})).isOk());
    try testing.expect(table.step(e, &req, &progress).isOk());
    try testing.expect(!std.mem.eql(u8, staged, e.png));
    try testing.expect(encoder == e.resident.te.?.layers.ptr);
    try testing.expect(setLoras(e, .{}).isOk());
    try testing.expect(table.step(e, &req, &progress).isOk());
    try testing.expectEqualStrings(staged, e.png);

    // A foreign adapter fails the DiT's load: the rest goes too, or it would stay loaded and count as nothing.
    const foreign = try writeFixtureLora(a, pack.tmp.dir, "foreign.safetensors", 205, &.{
        .{ "other.0.lora_A.weight", "other.0.lora_B.weight", 32, 64 },
    });
    try testing.expect(setLoras(e, .of(&[_]abi.Lora{.{ .path = .of(foreign), .scale = 1.0 }})).isOk());
    try testing.expect(!table.step(e, &req, &progress).isOk());
    try testing.expect(!e.resident.held());
    try testing.expect(setLoras(e, .{}).isOk());

    // Room for the pack alone keeps it; beside an adapter larger than what is left the stages take turns.
    m.ram_available = 14 << 30;
    try testing.expect(table.step(e, &req, &progress).isOk());
    try testing.expect(e.resident.held());
    const f = try pack.tmp.dir.openFile(testing.io, "kept_adaln.safetensors", .{ .mode = .read_write });
    defer f.close(testing.io);
    try f.setLength(testing.io, 8 << 30);
    try testing.expect(setLoras(e, .of(&[_]abi.Lora{.{ .path = .of(path), .scale = 1.0 }})).isOk());
    during = 0;
    try testing.expect(table.step(e, &req, &progress).isOk());
    try testing.expect(!e.resident.held());
    try testing.expect(during >= 8 << 30);
}

fn writeFixtureLora(a: std.mem.Allocator, dir: std.Io.Dir, name: []const u8, seed: u64, specs: []const struct { []const u8, []const u8, u64, u64 }) ![]u8 {
    var t = sdk.tensors.Tensors.init(a, seed);
    const r: u64 = 4;
    for (specs) |sp| {
        try t.rand("{s}", .{sp[0]}, &.{ r, sp[2] }, .BF16, 1.0);
        try t.rand("{s}", .{sp[1]}, &.{ sp[3], r }, .BF16, 1.0);
    }
    try dir.writeFile(testing.io, .{ .sub_path = name, .data = try t.bytes() });
    const buf = try a.alloc(u8, std.fs.max_path_bytes);
    const root = buf[0..try dir.realPath(testing.io, buf)];
    return std.fs.path.join(a, &.{ root, name });
}

test "minimax_h3_image plugin: runtime LoRAs validate early, bind trunk and AdaLN before precompute, stack, clear, and refuse zero-match adapters" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try MediaPack.open(a);
    defer pack.close();

    const set_loras = table.set_loras orelse return error.MissingSetLoras;

    // Early validation: bad paths are refused before any stage loads.
    const rel = [_]abi.Lora{.{ .path = .of("relative.safetensors"), .scale = 1.0 }};
    try testing.expectEqual(abi.Verdict.Code.unsupported, set_loras(pack.engine, .of(&rel)).code);
    const missing = [_]abi.Lora{.{ .path = .of("/nonexistent/minimax_h3_image_missing.safetensors"), .scale = 1.0 }};
    try testing.expectEqual(abi.Verdict.Code.unsupported, set_loras(pack.engine, .of(&missing)).code);

    const base_png = try a.dupe(u8, try okPng(&pack, pack.fx.body));

    // Trunk + Kohya flat key LoRA.
    const trunk_path = try writeFixtureLora(a, pack.tmp.dir, "trunk_lora.safetensors", 201, &.{
        .{ "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight", "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight", 64, 192 },
        .{ "lora_unet_token_refiner_blocks_0_mlp_fc1.lora_down.weight", "lora_unet_token_refiner_blocks_0_mlp_fc1.lora_up.weight", 64, 128 },
    });
    // AdaLN-only LoRA: only affects output if bound BEFORE precomputeAdaln.
    const adaln_path = try writeFixtureLora(a, pack.tmp.dir, "adaln_lora.safetensors", 202, &.{
        .{ "diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight", "diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight", 32, 18 * 64 },
        .{ "diffusion_model.final_layer.adaln_proj.linear.lora_A.weight", "diffusion_model.final_layer.adaln_proj.linear.lora_B.weight", 32, 2 * 64 },
    });
    // Wrong-architecture LoRA: valid safetensors, zero matching modules.
    const foreign_path = try writeFixtureLora(a, pack.tmp.dir, "foreign_lora.safetensors", 203, &.{
        .{ "transformer_blocks.0.attn.to_q.lora_A.weight", "transformer_blocks.0.attn.to_q.lora_B.weight", 64, 64 },
    });

    // Scale 0 leaves the output identical to baseline.
    const zero_scale = [_]abi.Lora{.{ .path = .of(trunk_path), .scale = 0.0 }};
    try testing.expect(set_loras(pack.engine, .of(&zero_scale)).isOk());
    try testing.expectEqualStrings(base_png, try okPng(&pack, pack.fx.body));

    // Trunk LoRA at scale 1 produces a valid PNG different from baseline.
    const trunk_only = [_]abi.Lora{.{ .path = .of(trunk_path), .scale = 1.0 }};
    try testing.expect(set_loras(pack.engine, .of(&trunk_only)).isOk());
    const trunk_png = try a.dupe(u8, try okPng(&pack, pack.fx.body));
    try testing.expectEqual(image_pixels.Size{ .w = 64, .h = 64 }, image_pixels.nativeSize(trunk_png).?);
    try testing.expect(!std.mem.eql(u8, base_png, trunk_png));

    // AdaLN-only LoRA at scale 1 changes the output, proving bind runs before precomputeAdaln.
    const adaln_only = [_]abi.Lora{.{ .path = .of(adaln_path), .scale = 1.0 }};
    try testing.expect(set_loras(pack.engine, .of(&adaln_only)).isOk());
    const adaln_png = try a.dupe(u8, try okPng(&pack, pack.fx.body));
    try testing.expect(!std.mem.eql(u8, base_png, adaln_png));

    // Stacking both adapters produces a combined result distinct from either alone.
    const stacked = [_]abi.Lora{
        .{ .path = .of(trunk_path), .scale = 1.0 },
        .{ .path = .of(adaln_path), .scale = 1.0 },
    };
    try testing.expect(set_loras(pack.engine, .of(&stacked)).isOk());
    const stacked_png = try a.dupe(u8, try okPng(&pack, pack.fx.body));
    try testing.expect(!std.mem.eql(u8, trunk_png, stacked_png));
    try testing.expect(!std.mem.eql(u8, adaln_png, stacked_png));

    // Clearing the stack restores exact baseline bytes.
    try testing.expect(set_loras(pack.engine, .{}).isOk());
    try testing.expectEqualStrings(base_png, try okPng(&pack, pack.fx.body));

    // A wrong-architecture LoRA is refused by name instead of silently running unchanged.
    const foreign = [_]abi.Lora{.{ .path = .of(foreign_path), .scale = 1.0 }};
    try testing.expect(set_loras(pack.engine, .of(&foreign)).isOk());
    const refused = (try pack.run(pack.fx.body)).refused;
    try testing.expectEqual(abi.Verdict.Code.unsupported, refused.code);
    try testing.expect(std.mem.indexOf(u8, refused.why.slice(), "no modules matching") != null);

    // A bad second path leaves no partial stack attached.
    const partial_bad = [_]abi.Lora{
        .{ .path = .of(trunk_path), .scale = 1.0 },
        .{ .path = .of("bad.safetensors"), .scale = 1.0 },
    };
    try testing.expectEqual(abi.Verdict.Code.unsupported, set_loras(pack.engine, .of(&partial_bad)).code);
    try testing.expectEqualStrings(base_png, try okPng(&pack, pack.fx.body));

    // Past the 8-adapter cap is refused immediately.
    const too_many: [lora.MAX_LORAS + 1]abi.Lora = @splat(.{ .path = .of(trunk_path), .scale = 1.0 });
    try testing.expectEqual(abi.Verdict.Code.unsupported, set_loras(pack.engine, .of(&too_many)).code);
}

const MediaPack = @import("../../sdk/testing/media_pack.zig").MediaPack(@This());
