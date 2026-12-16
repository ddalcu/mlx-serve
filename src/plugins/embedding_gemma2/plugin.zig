//! EmbeddingGemma 2: the Gemma 4 text trunk as a bidirectional encoder (`gemma4/bidirectional.zig`): per-layer inputs
//! from the embeddings alone, the inclusive band, image and video rows spliced at their placeholders, the
//! `embedding_projection` head behind `EmbedHooks.project`. Served on `/v1/embeddings`.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const sdk = @import("../../sdk/root.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const log = @import("../../sdk/util/log.zig");
const Linear = @import("../../sdk/bases/blocks/linear.zig").Linear;
const cuda = @import("encoder_cuda.zig");
const encoder = @import("../gemma4/bidirectional.zig");
pub const config = @import("config.zig");

pub const plugin = config.plugin;

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &encoder.bill,
    .load = encoder.loadAs(.gemma4, &loadFastPath),
    .unload = &encoder.unload,
    .forward = &encoder.tableForward,
    .cache = &.{ .layout = &config.layout },
    .embed = &.{ .project = &encoder.project },
    .weights = &.{},
};

fn loadFastPath(m: *encoder.Loaded, c: *const config.Config) !?encoder.FastPath {
    const w = &m.base.weights;
    const eligible = cuda.supported(m.base.s) and c.quant.bits == 0 and
        c.hidden_size == 512 and c.hidden_size_per_layer_input == 512 and c.intermediate_size == 2048 and
        c.num_hidden_layers == 24 and c.num_attention_heads == 4 and c.num_key_value_heads == 2 and
        c.head_dim == 256 and c.global_head_dim == 512 and c.num_global_key_value_heads == 1 and
        m.compiled.geglu.ctx != null and m.layers[0].mlp.table.ctx != null and denseBf16Projections(w);
    const inject = @import("builtin").is_test and fail_warmup_for_test;
    if (!eligible and !inject) return null;

    const had_error = mlx.errorPending();
    if (inject) mlx.armLatchingFaultForTest(1);
    const geglu = cuda.warmKernels(&m.compiled, w.embed.table.w) catch |err| {
        mlx.dropLatchedErrorUnless(had_error);
        log.info("[embedding_gemma2] CUDA warm-up failed ({s}), using MLX\n", .{@errorName(err)});
        return null;
    };
    try m.owned.own(geglu);
    return fastPath(geglu);
}

fn fastPath(geglu: ops.Array) encoder.FastPath {
    return .{
        .geglu = geglu,
        .product = &cuda.product,
        .min_norm_rows = cuda.min_norm_rows,
        .residual = &cuda.residual,
        .normRope = &cuda.normRope,
    };
}

fn denseBf16(projections: []const *const Linear) bool {
    for (projections) |l| {
        if (l.w.ctx == null or l.s.ctx != null or ops.dtype(l.w) != .bfloat16) return false;
    }
    return true;
}

// A pack with no model-wide quantization can still have individually quantized projections.
fn denseBf16Projections(w: *const encoder.Weights) bool {
    if (w.projection == null or w.projection.?.second != null) return false;
    if (!denseBf16(&.{ &w.embed.table, &w.projection.?.first, &w.ple_proj })) return false;
    for (w.layers) |*l| {
        if (l.ple == null) return false;
        const a = &l.attn;
        const m = &l.mlp;
        const p = &l.ple.?;
        if (!denseBf16(&.{ &a.q, &a.k, &a.v, &a.o, &m.gate, &m.up, &m.down, &p.gate, &p.proj })) return false;
    }
    return true;
}

/// The release's tiny checkpoint (`tests/dump_embeddinggemma2_fixtures.py tiny`, f32, its image tower beside it).
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    return .{ .files = try a.dupe(sdk.fixture.File, &.{
        .{ .name = "config.json", .bytes = @embedFile("../../fixtures/embedding_gemma2_tiny_config.json") },
        .{ .name = "model.safetensors", .bytes = @embedFile("../../fixtures/embedding_gemma2_tiny.safetensors") },
    }) };
}

// ── tests ──

test {
    _ = config;
}

test "embedding_gemma2: fused norms start at 8192 padded rows" {
    const fast = fastPath(.{});
    try std.testing.expect(fast.forNorms(16 * 230) == null);
    try std.testing.expect(fast.forNorms(8191) == null);
    try std.testing.expect(fast.forNorms(8192) != null);
    try std.testing.expect(fast.forNorms(8193) != null);
    try std.testing.expect(fast.forNorms(64 * 230) != null);
}

test "embedding_gemma2: a mixed pack cannot use the dense bf16 CUDA path" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = ops.Graph.init(std.testing.allocator, s);
    defer g.deinit();
    const dense: Linear = .{ .w = try g.ones(&.{ 64, 64 }, .bfloat16) };
    const scales = try g.ones(&.{ 64, 1 }, .bfloat16);
    var layers: [2]encoder.Layer = @splat(.{
        .input_norm = .{},
        .attn = .{ .q = dense, .k = dense, .v = dense, .o = dense, .q_norm = .{}, .k_norm = .{}, .geo = undefined, .global = false },
        .post_attn_norm = .{},
        .pre_ff_norm = .{},
        .mlp = .{ .gate = dense, .up = dense, .down = dense },
        .post_ff_norm = .{},
        .ple = .{ .gate = dense, .proj = dense, .norm = .{} },
    });
    var w: encoder.Weights = .{
        .embed = .{ .table = dense, .hidden = 64 },
        .layers = &layers,
        .final_norm = .{},
        .ple_proj = dense,
        .projection = .{ .first = dense },
        .compiled = undefined,
    };
    try std.testing.expect(denseBf16Projections(&w));
    const quantized: Linear = .{ .w = try g.ones(&.{ 64, 8 }, .uint32), .s = scales, .bits = 4, .group_size = 64 };
    for ([_]*Linear{ &layers[1].mlp.down, &layers[0].ple.?.gate, &w.ple_proj, &w.projection.?.first }) |l| {
        l.* = quantized;
        try std.testing.expect(!denseBf16Projections(&w));
        l.* = dense;
    }
    layers[0].attn.k.s = scales;
    try std.testing.expect(!denseBf16Projections(&w));
    layers[0].attn.k = dense;
    w.projection.?.first.w = try g.astype(dense.w, .float16);
    try std.testing.expect(!denseBf16Projections(&w));
}

test "embedding_gemma2: only the GB10 path releases projection temporaries early" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try std.testing.expect(!cuda.supported(s));
    var g = ops.Graph.init(std.testing.allocator, s);
    defer g.deinit();
    const h = try g.ones(&.{ 2, 3, 16 }, .bfloat16);
    const layers: [4]encoder.Layer = undefined;
    var w: encoder.Weights = .{
        .layers = &layers,
        .embed = undefined,
        .compiled = undefined,
        .final_norm = .{},
        .ple_dim = 8,
        .ple_proj = .{ .w = try g.ones(&.{ 32, 16 }, .bfloat16) },
        .ple_proj_norm = try g.ones(&.{8}, .bfloat16),
    };
    const start = ops.liveForTest();
    const reference = try encoder.pleInput(&w, &g, h, 1e-6);
    try std.testing.expect(ops.liveForTest() > start + 1);
    w.fast = fastPath(try g.ones(&.{65536}, .bfloat16));
    const before = ops.liveForTest();
    const inputs = try encoder.pleInput(&w, &g, h, 1e-6);
    try std.testing.expectEqualSlices(c_int, &.{ 2, 3, 4, 8 }, ops.shape(inputs));
    try std.testing.expectEqual(before + 1, ops.liveForTest());
    try ops.expectBitEqual(reference, inputs);
}

var fail_warmup_for_test = false;

test "embedding_gemma2: failed CUDA warm-up still loads and returns the MLX encoder bits" {
    const conformance = @import("../../sdk/testing/conformance.zig");
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    mlx.dropLatchedErrorUnless(false);
    mlx.armLatchingFaultForTest(0);
    fail_warmup_for_test = true;
    defer fail_warmup_for_test = false;
    defer mlx.armLatchingFaultForTest(0);
    defer mlx.dropLatchedErrorUnless(false);

    // The bare encoder must not try to warm kernels, even for the same pack.
    var plain = table;
    plain.load = encoder.loadAs(.gemma4, null);
    var reference = try conformance.Loaded.open(std.testing.io, a, plugin.name, &plain, try conformanceFixture(a));
    defer reference.close();
    try std.testing.expect(!mlx.latchingFaultFiredForTest());

    var fallback = try conformance.Pack(@This()).open(a);
    defer fallback.close();
    try std.testing.expect(mlx.latchingFaultFiredForTest());
    try std.testing.expect(!mlx.errorPending());
    const m: *encoder.Loaded = @ptrCast(@alignCast(fallback.model));
    try std.testing.expect(m.base.weights.fast == null);

    const f: abi.Forward = .{ .mode = .prefill, .rows = 4, .tokens = .of(&.{ 2, 17, 7, 1 }), .positions = .of(&.{0}) };
    var want: abi.ForwardOut = .{};
    try std.testing.expect(encoder.tableForward(reference.model, &f, &want).isOk());
    defer _ = mlx.mlx_array_free(.{ .ctx = want.hidden.ctx });
    var got: abi.ForwardOut = .{};
    try std.testing.expect(encoder.tableForward(fallback.model, &f, &got).isOk());
    defer _ = mlx.mlx_array_free(.{ .ctx = got.hidden.ctx });
    try ops.expectBitEqual(.{ .ctx = want.hidden.ctx }, .{ .ctx = got.hidden.ctx });
}
