//! Direct3D-V3 on the media table: a photo and the GLB a mesh backend made from it to a refined GLB (`.mesh`). The
//! GPU half samples each stage's SDF (every stage loaded for its turn and freed), the CPU half meshes, unwraps and
//! carries the input's textures over on a worker.

const std = @import("std");
const abi = @import("../../abi/media.zig");
const sdk = @import("../../sdk/root.zig");
const job = @import("../../sdk/media/job.zig");
const mesh_request = @import("../../sdk/media/mesh_request.zig");
const glb = @import("../../sdk/mesh/glb.zig");
const mlx = @import("../../mlx/ffi.zig");
const d3 = @import("direct3d.zig");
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

const Engine = struct {
    m: *d3.Engine,
    glb: []u8 = &.{},
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const io = std.Io.Threaded.global_single_threaded.io();
    const m = d3.Engine.loadOn(io, gpa, ctx.model_dir.slice(), .{ .ctx = ctx.stream.ctx }) catch |err| {
        out.* = job.failure(err, "direct3d: the pack does not load");
        return null;
    };
    const e = gpa.create(Engine) catch {
        m.deinit();
        out.* = Verdict.refuse(.failed, "direct3d: out of memory");
        return null;
    };
    e.* = .{ .m = m };
    return e;
}

fn unload(ep: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(ep));
    e.m.deinit();
    gpa.free(e.glb);
    gpa.destroy(e);
}

fn bad(comptime why: []const u8) Verdict {
    return Verdict.refuse(.unsupported, why);
}

fn int(body: *const job.Body, key: []const u8) ?i64 {
    const v = body.get(key) orelse return null;
    return if (v == .integer) v.integer else null;
}

pub const Parsed = union(enum) { ok: d3.Opts, bad: Verdict };

/// `resolution` (512, 1024 or 1536, as far as the pack's cascade goes), `steps`, `guidance_scale`, `seed`,
/// `decimation_target` (faces) and `texture_size`.
pub fn parseOpts(body: *const job.Body, top: u32) Parsed {
    var o = d3.Opts{ .seed = body.uint("seed") orelse 2026 };
    if (body.get("resolution") != null) {
        const r = int(body, "resolution") orelse -1;
        if (r != 512 and r != 1024 and r != 1536) return .{ .bad = bad("'resolution' must be 512, 1024 or 1536") };
        if (r > top) return .{ .bad = if (top == 512) bad("'resolution' must be 512: this pack has only the 512 stage") else bad("'resolution' must be 512 or 1024: this pack has no 1536 stage") };
        o.resolution = @intCast(r);
    }
    if (int(body, "steps")) |n| {
        if (n < 1 or n > 50) return .{ .bad = bad("'steps' must be in [1,50]") };
        o.steps = @intCast(n);
    }
    if (body.float("guidance_scale")) |g| {
        if (!(g >= 0 and g <= 20)) return .{ .bad = bad("'guidance_scale' must be in [0,20]") };
        o.guidance = @floatCast(g);
    }
    if (int(body, "decimation_target")) |f| {
        if (f < 10_000 or f > 4_000_000) return .{ .bad = bad("'decimation_target' must be in [10000,4000000] faces") };
        o.decimation_target = @intCast(f);
    }
    if (int(body, "texture_size")) |t| {
        if (t != 512 and t != 1024 and t != 2048 and t != 4096) return .{ .bad = bad("'texture_size' must be 512, 1024, 2048 or 4096") };
        o.texture_size = @intCast(t);
    }
    return .{ .ok = o };
}

/// A resolution whose peak exceeds what the GPU can still take, refused by name with both numbers.
pub fn resolutionRefusal(req: *const abi.Request, resolution: u32) ?Verdict {
    const need = config.peakBytes(resolution);
    const room = job.gpuHeadroom();
    if (need <= room) return null;
    const gb: f64 = 1 << 30;
    return req.refuseFmt(.too_large, "this resolution needs more GPU memory than is free: send a lower 'resolution'", "resolution {d} needs ~{d:.1} GB of free GPU memory but {d:.1} GB is free: send a lower 'resolution' (1024 needs ~{d:.0} GB)", .{
        resolution, @as(f64, @floatFromInt(need)) / gb, @as(f64, @floatFromInt(room)) / gb, @as(f64, @floatFromInt(config.peakBytes(1024))) / gb,
    });
}

/// The GLB of the `mesh` field (base64, a `data:` URL prefix allowed).
fn meshBytes(a: std.mem.Allocator, body: *const job.Body) union(enum) { ok: []u8, bad: Verdict } {
    const raw = body.str("mesh") orelse return .{ .bad = bad("missing 'mesh' (base64 GLB of the model to refine, as a mesh backend returned it)") };
    const text = if (std.mem.startsWith(u8, raw, "data:")) (if (std.mem.indexOf(u8, raw, ",")) |c| raw[c + 1 ..] else raw) else raw;
    const bytes = job.base64Decode(a, text) catch return .{ .bad = bad("invalid base64 in 'mesh'") };
    return .{ .ok = bytes };
}

/// A failed refine: the client left, an input the model cannot use (by name), or the machine.
pub fn jobFailure(err: anyerror) Verdict {
    return switch (err) {
        error.Cancelled => job.client_left,
        error.NotGlb => bad("'mesh' is not a GLB (binary glTF 2.0)"),
        error.GlbUnsupported => bad("'mesh' uses a glTF feature this server does not read (a required extension such as Draco, an external buffer or a sparse accessor): export it as a plain GLB"),
        error.EmptyMesh => bad("'mesh' has no triangles"),
        error.Direct3dTooManyTokens => bad("the mesh is too detailed to refine at this resolution: send a lower 'resolution'"),
        error.Direct3dNoSurface => bad("the refined surface came out empty: try another seed"),
        else => job.failure(err, "refinement failed"),
    };
}

fn step(ep: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    var body = job.Body.parse(gpa, req.body.slice()) orelse return bad("invalid JSON body");
    defer body.deinit();
    var views: mesh_request.Views = .{};
    defer views.deinit(gpa);
    if (mesh_request.decode(gpa, &body.parsed.value.object, req.inputs.slice(), 1, &views)) |v| return v;
    const img = views.list.items[0];
    const opts = switch (parseOpts(&body, e.m.stages[e.m.stages.len - 1].res)) {
        .ok => |o| o,
        .bad => |v| return v,
    };
    const mesh = switch (meshBytes(gpa, &body)) {
        .ok => |m| m,
        .bad => |v| return v,
    };
    defer gpa.free(mesh);
    if (resolutionRefusal(req, opts.resolution)) |v| return v;
    const out = e.m.refine(gpa, img.pix, img.w, img.h, mesh, opts, job.progressOf(progress)) catch |err| return jobFailure(err);
    if (job.latched()) |v| {
        gpa.free(out);
        return v;
    }
    gpa.free(e.glb);
    e.glb = out;
    return .ok;
}

fn encode(ep: *anyopaque, out: *abi.Str) callconv(.c) Verdict {
    const e: *Engine = @ptrCast(@alignCast(ep));
    if (e.glb.len == 0) return Verdict.refuse(.failed, "direct3d: no finished job to encode");
    out.* = .of(e.glb);
    return .ok;
}

// ── the tiny pack ──

const T = sdk.tensors.Tensors;

fn lin(t: *T, comptime fmt: []const u8, args: anytype, out: u64, in: u64, bias: bool) !void {
    try t.rand(fmt ++ ".weight", args, &.{ out, in }, .F32, 0.8 / @sqrt(@as(f32, @floatFromInt(in))));
    if (bias) try t.rand(fmt ++ ".bias", args, &.{out}, .F32, 0.05);
}

fn norm(t: *T, comptime fmt: []const u8, args: anytype, c: u64) !void {
    try t.fill(fmt ++ ".weight", args, &.{c}, .F32, 1);
    try t.fill(fmt ++ ".bias", args, &.{c}, .F32, 0);
}

const H = 48;
const HD = 24;
const CTX = 4 * 32;
const DEC = 2;
const VOX = 512;

fn attn(t: *T, comptime pre: []const u8, args: anytype) !void {
    inline for (.{ "to_q", "to_k", "to_v" }) |n| try lin(t, pre ++ "." ++ n, args, H, H, false);
    try lin(t, pre ++ ".out_proj", args, H, H, true);
    try t.fill(pre ++ ".q_norm.weight", args, &.{HD}, .F32, 1);
    try t.fill(pre ++ ".k_norm.weight", args, &.{HD}, .F32, 1);
}

/// A sparse DiT 48 wide (two heads of 24), three blocks (one skip), a two-channel decoder.
fn denoiser(t: *T) !void {
    try lin(t, "x_embedder", .{}, H, VOX, true);
    try lin(t, "t_embedder.mlp.0", .{}, 4 * H, H, true);
    try lin(t, "t_embedder.mlp.2", .{}, H, 4 * H, true);
    for (0..3) |i| {
        inline for (.{ "norm1", "norm2", "norm3" }) |n| try norm(t, "blocks.{d}." ++ n, .{i}, H);
        try attn(t, "blocks.{d}.attn1", .{i});
        try lin(t, "blocks.{d}.attn2.to_q", .{i}, H, H, false);
        try lin(t, "blocks.{d}.attn2.to_k", .{i}, H, CTX, false);
        try lin(t, "blocks.{d}.attn2.to_v", .{i}, H, CTX, false);
        try lin(t, "blocks.{d}.attn2.out_proj", .{i}, H, H, true);
        try t.fill("blocks.{d}.attn2.q_norm.weight", .{i}, &.{HD}, .F32, 1);
        try t.fill("blocks.{d}.attn2.k_norm.weight", .{i}, &.{HD}, .F32, 1);
        try lin(t, "blocks.{d}.mlp.fc1", .{i}, 4 * H, H, true);
        try lin(t, "blocks.{d}.mlp.fc2", .{i}, H, 4 * H, true);
        try lin(t, "blocks.{d}.adaLN_modulation.1", .{i}, 6 * H, H, true);
        if (i == 2) {
            try lin(t, "blocks.{d}.skip_linear", .{i}, H, 2 * H, true);
            try norm(t, "blocks.{d}.skip_norm", .{i}, H);
        }
    }
    try lin(t, "decoder.input_proj", .{}, DEC, 1, true);
    const b = "decoder.res_blocks.0.";
    try norm(t, b ++ "norm1", .{}, DEC);
    try norm(t, b ++ "norm2", .{}, DEC);
    try lin(t, b ++ "compact_proj", .{}, H, VOX * DEC, true);
    try lin(t, b ++ "compact_unproj", .{}, VOX * DEC, H, true);
    try attn(t, b ++ "attn1", .{});
    try lin(t, b ++ "mlp.fc1", .{}, 4 * DEC, DEC, true);
    try lin(t, b ++ "mlp.fc2", .{}, DEC, 4 * DEC, true);
    try lin(t, b ++ "adaLN_modulation.1", .{}, VOX * 6 * DEC, H, true);
    try lin(t, "decoder.final_layer.linear", .{}, 1, DEC, true);
}

const stage_json =
    \\{"resolution":512,"mc_threshold":0.1,"image_size":64,"denoiser":{"in_channels":1,"hidden_size":48,"context_dim":128,"depth":3,"num_heads":2,"patch_size":8,"decoder_hidden_size":2,"num_decoder_blocks":1,"qk_norm":true,"qkv_bias":false,"window_size":4,"shift_window":2,"time_factor":1000.0},"sampling":{"clamp_range":[-1.0,1.0],"steps":15,"guidance_scale":4.0,"cfg_interval":[0.1,0.9]}}
;
const index_json =
    \\{"_class_name":"Direct3DV3Pipeline","image_encoder":"./dinov3","shape_transformers_512":"shape_transformers_512","inference_dtype":"bfloat16"}
;
const dino_json = "{\"hidden_size\":32,\"intermediate_size\":64,\"num_hidden_layers\":32,\"num_attention_heads\":2,\"patch_size\":16,\"num_register_tokens\":1}";

/// DINOv3 at 32 wide, 32 layers (the four taps reach the last), two heads of 16, one register.
fn dino(t: *T) !void {
    try t.rand("embeddings.cls_token", .{}, &.{ 1, 1, 32 }, .F32, 0.5);
    try t.rand("embeddings.register_tokens", .{}, &.{ 1, 1, 32 }, .F32, 0.5);
    try t.rand("embeddings.patch_embeddings.weight", .{}, &.{ 32, 3, 16, 16 }, .F32, 0.05);
    try t.rand("embeddings.patch_embeddings.bias", .{}, &.{32}, .F32, 0.05);
    try norm(t, "norm", .{}, 32);
    for (0..32) |i| {
        try norm(t, "layer.{d}.norm1", .{i}, 32);
        try norm(t, "layer.{d}.norm2", .{i}, 32);
        inline for (.{ "q_proj", "v_proj", "o_proj" }) |n| try lin(t, "layer.{d}.attention." ++ n, .{i}, 32, 32, true);
        try lin(t, "layer.{d}.attention.k_proj", .{i}, 32, 32, false);
        try t.fill("layer.{d}.layer_scale1.lambda1", .{i}, &.{32}, .F32, 0.5);
        try t.fill("layer.{d}.layer_scale2.lambda1", .{i}, &.{32}, .F32, 0.5);
        try lin(t, "layer.{d}.mlp.up_proj", .{i}, 64, 32, true);
        try lin(t, "layer.{d}.mlp.down_proj", .{i}, 32, 64, true);
    }
}

/// A 64x64 cutout: an opaque disc on a transparent background.
fn cutout(a: std.mem.Allocator) ![]u8 {
    const n = 64;
    const px = try a.alloc(u8, n * n * 4);
    for (0..n) |y| for (0..n) |x| {
        const dx = @as(f32, @floatFromInt(x)) - 31.5;
        const dy = @as(f32, @floatFromInt(y)) - 31.5;
        px[(y * n + x) * 4 ..][0..4].* = if (dx * dx + dy * dy < 22 * 22) .{ @intCast(x * 4), 200, @intCast(y * 4), 255 } else .{ 0, 0, 0, 0 };
    };
    return @import("../../sdk/media/png.zig").encodeRgba(a, px, n, n);
}

/// A thin box along x (few patches at 512), textured with a 2x2 image: the mesh a backend would hand over.
fn needleGlb(a: std.mem.Allocator) ![]u8 {
    const png = @import("../../sdk/media/png.zig");
    const tex = try png.encodeRgb(a, &.{ 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0 }, 2, 2);
    var pos: [24]f32 = undefined;
    for (0..8) |v| pos[v * 3 ..][0..3].* = .{ if (v & 1 != 0) 1.0 else -1.0, if (v & 2 != 0) 0.01 else -0.01, if (v & 4 != 0) 0.01 else -0.01 };
    var uvs: [16]f32 = undefined;
    for (0..8) |v| uvs[v * 2 ..][0..2].* = .{ if (v & 1 != 0) 0.9 else 0.1, if (v & 2 != 0) 0.9 else 0.1 };
    const tris = [_]u32{ 0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5 };
    const normals: [24]f32 = @splat(0);
    const tm = glb.TexturedMesh{ .positions = &pos, .normals = &normals, .uvs = &uvs, .indices = &tris, .albedo_png = tex, .mr_png = null };
    return glb.writeGlbTextured(a, &tm);
}

pub fn tinyPack(a: std.mem.Allocator) !std.ArrayList(sdk.fixture.File) {
    var dn = T.init(a, 71);
    try dino(&dn);
    var st = T.init(a, 72);
    try denoiser(&st);
    var files: std.ArrayList(sdk.fixture.File) = .empty;
    try files.appendSlice(a, &.{
        .{ .name = "config.json", .bytes = "{\"model_index\":\"model_index.json\"}" },
        .{ .name = "model_index.json", .bytes = index_json },
        .{ .name = "dinov3/config.json", .bytes = dino_json },
        .{ .name = "dinov3/model.safetensors", .bytes = try dn.bytes() },
        .{ .name = "shape_transformers_512/config.json", .bytes = stage_json },
        .{ .name = config.required_file, .bytes = try st.bytes() },
    });
    return files;
}

/// The job refines the needle at 512 with one step, a 512 atlas and the least face target.
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    var files = try tinyPack(a);
    const mesh = try needleGlb(a);
    const enc = std.base64.standard.Encoder;
    const b64 = try a.alloc(u8, enc.calcSize(mesh.len));
    _ = enc.encode(b64, mesh);
    return .{
        .files = try files.toOwnedSlice(a),
        .body = try std.fmt.allocPrint(a, "{{\"image\":\"x\",\"mesh\":\"{s}\",\"resolution\":512,\"steps\":1,\"texture_size\":512,\"decimation_target\":10000,\"seed\":3}}", .{b64}),
        .inputs = try a.dupe([]const u8, &.{try cutout(a)}),
    };
}

// ── tests ──

const testing = std.testing;
const MediaPack = @import("../../sdk/testing/media_pack.zig").MediaPack;

fn parsed(json: []const u8, top: u32) !Parsed {
    var b = job.Body.parse(testing.allocator, json).?;
    defer b.deinit();
    return parseOpts(&b, top);
}

test "direct3d: request fields take their defaults and bounds, and a bad value names its field" {
    const d = (try parsed("{}", 1536)).ok;
    try testing.expectEqual(@as(u32, 1024), d.resolution);
    try testing.expectEqual(@as(u32, 0), d.steps);
    try testing.expect(d.guidance == null);
    try testing.expectEqual(@as(u64, 2026), d.seed);
    const o = (try parsed("{\"resolution\":1536,\"steps\":8,\"guidance_scale\":3.5,\"seed\":7,\"decimation_target\":50000,\"texture_size\":4096}", 1536)).ok;
    try testing.expectEqual(@as(u32, 1536), o.resolution);
    try testing.expectEqual(@as(u32, 8), o.steps);
    try testing.expectEqual(@as(f32, 3.5), o.guidance.?);
    try testing.expectEqual(@as(u32, 50000), o.decimation_target);
    try testing.expectEqual(@as(u32, 4096), o.texture_size);
    const bads = [_][2][]const u8{
        .{ "{\"resolution\":768}", "'resolution'" },
        .{ "{\"resolution\":\"1024\"}", "'resolution'" },
        .{ "{\"resolution\":1536}", "no 1536 stage" },
        .{ "{\"steps\":0}", "'steps'" },
        .{ "{\"guidance_scale\":-1}", "'guidance_scale'" },
        .{ "{\"decimation_target\":10}", "'decimation_target'" },
        .{ "{\"texture_size\":1000}", "'texture_size'" },
    };
    for (bads) |c| try testing.expect(std.mem.indexOf(u8, (try parsed(c[0], 1024)).bad.why.slice(), c[1]) != null);
}

test "direct3d: a job on the tiny pack is a GLB; a missing or broken mesh is refused by name" {
    if (mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var pack = try MediaPack(@This()).open(arena.allocator());
    defer pack.close();
    const in = [_]abi.Str{.of(pack.fx.inputs[0])};
    const out = (try pack.runInputs(pack.fx.body, &in)).ok;
    var scene = try glb.read(testing.allocator, out);
    defer scene.deinit(testing.allocator);
    try testing.expect(scene.indices.len > 0);
    try testing.expect(scene.materials[0].base_image != null);
    const no_mesh = (try pack.runInputs("{\"image\":\"x\",\"resolution\":512}", &in)).refused;
    try testing.expect(std.mem.indexOf(u8, no_mesh.why.slice(), "'mesh'") != null);
    const junk = (try pack.runInputs("{\"image\":\"x\",\"mesh\":\"aGVsbG8gd29ybGQgdGhpcyBpcyBub3QgYSBnbGI=\",\"resolution\":512}", &in)).refused;
    try testing.expect(std.mem.indexOf(u8, junk.why.slice(), "not a GLB") != null);
}
