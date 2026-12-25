//! Hermetic end-to-end Tree-MTP tests against the linked `nemochonk` plugin (`test-llm`).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const model_cfg = @import("../../sdk/config/model.zig");
const Tokenizer = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const driver = @import("../../engines/mlx/plugin/driver.zig");
const plugin_head = @import("../../engines/mlx/plugin/head.zig");
const Generator = @import("../../engines/mlx/generate/generator.zig").Generator;
const depth_bounds = @import("../../engines/mlx/spec/mtp_depth_bounds.zig");
const mtp_tree = @import("../../engines/mlx/spec/mtp/tree.zig");
const nc = @import("plugin.zig");

const testing = std.testing;

const mtp_layer_names = .{
    .{ "attention_norm.weight", "input_layernorm.weight" },
    .{ "attention.wq.weight", "self_attn.q_proj.weight" },
    .{ "attention.wk.weight", "self_attn.k_proj.weight" },
    .{ "attention.wv.weight", "self_attn.v_proj.weight" },
    .{ "attention.wo.weight", "self_attn.o_proj.weight" },
    .{ "attention.indexer.q_input_norm.weight", "self_attn.indexer.q_input_norm.weight" },
    .{ "attention.indexer.q_input_norm.bias", "self_attn.indexer.q_input_norm.bias" },
    .{ "attention.indexer.k_norm.weight", "self_attn.indexer.k_norm.weight" },
    .{ "attention.indexer.k_norm.bias", "self_attn.indexer.k_norm.bias" },
    .{ "attention.indexer.wq_b.weight", "self_attn.indexer.wq_b.weight" },
    .{ "attention.indexer.wk.weight", "self_attn.indexer.wk.weight" },
    .{ "attention.indexer.weights_proj.weight", "self_attn.indexer.weights_proj.weight" },
    .{ "ffn_norm.weight", "post_attention_layernorm.weight" },
    .{ "shortcut_moe_pre_norm.weight", "shortcut_pre_norm.weight" },
    .{ "gate.weight", "mlp.gate.weight" },
    .{ "router_biases", "mlp.router_biases" },
    .{ "routed_expert_down_proj.weight", "mlp.routed_expert_down_proj.weight" },
    .{ "routed_expert_norm.weight", "mlp.routed_expert_norm.weight" },
    .{ "routed_expert_up_proj.weight", "mlp.routed_expert_up_proj.weight" },
    .{ "shared_experts.w1.weight", "mlp.shared_experts.w1.weight" },
    .{ "shared_experts.w2.weight", "mlp.shared_experts.w2.weight" },
};

const Fixture = struct {
    tmp: testing.TmpDir,
    cfg: model_cfg.ModelConfig,
    xfm: @import("../../engines/mlx/transformer.zig").Transformer,
    head: *plugin_head.Head,

    fn open(io: std.Io, a: std.mem.Allocator) !Fixture {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const aa = arena.allocator();

        var raw = try nc.fixtureTensors(aa);
        try raw.rand("mtp_linear.weight", .{}, &.{ 64, 128 }, .F32, 0.1);
        try raw.rand("mtp_norm_e.weight", .{}, &.{64}, .F32, 0.3);
        try raw.rand("mtp_norm_h.weight", .{}, &.{64}, .F32, 0.3);
        try raw.rand("mtp_norm.weight", .{}, &.{64}, .F32, 0.3);
        inline for (mtp_layer_names) |n| try raw.alias("mtp_layers.0." ++ n[0], .{}, "layers.2." ++ n[0]);
        for (0..4) |e| inline for (.{ "w1", "w2" }) |p| {
            var src_buf: [64]u8 = undefined;
            try raw.alias("mtp_layers.0.experts.{d}." ++ p ++ ".weight", .{e}, try std.fmt.bufPrint(&src_buf, "layers.2.experts.{d}." ++ p ++ ".weight", .{e}));
        };

        const mtp_prefix =
            \\{"mtp":{"n_layers":1,"depth":3,"norm_strategy":"megatron","is_moe":true,"shortcut_moe":true,"nope":"nope",
            \\"dsa":{"topk":4,"n_heads":2,"head_dim":32,"norm_eps":1e-6,"sharing":null}},
        ;
        const base_cfg = try nc.fixtureConfig(aa, 1);
        const full_cfg = try std.mem.concat(aa, u8, &.{ mtp_prefix, base_cfg[1..] });

        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = full_cfg });
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try raw.bytes() });
        var path_buf: [512]u8 = undefined;
        const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

        var cfg = try model_cfg.parseConfig(io, a, dir);
        errdefer cfg.deinit(a);
        const s = mlx.gpuStream();
        var xfm = try driver.load(io, a, &cfg, dir, s);
        errdefer xfm.deinit();
        const head = plugin_head.load(io, a, &xfm, dir) orelse return error.TestHeadNotLoaded;
        return .{ .tmp = tmp, .cfg = cfg, .xfm = xfm, .head = head };
    }

    fn deinit(self: *Fixture, a: std.mem.Allocator) void {
        plugin_head.destroy(self.head, a);
        self.xfm.deinit();
        self.cfg.deinit(a);
        self.tmp.cleanup();
    }
};

test "mtp tree: hermetic nemochonk greedy equals serial decode across static widths and depth caps, sampled runs cleanly" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const saved_w = mtp_tree.width_override;
    const saved_b = depth_bounds.active;
    defer {
        mtp_tree.width_override = saved_w;
        depth_bounds.active = saved_b;
    }

    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var fx = try Fixture.open(io, a);
    defer fx.deinit(a);

    var tok_dummy: Tokenizer = undefined;
    const prompt = [_]u32{ 3, 17, 5, 42, 11, 8, 21, 9 };
    const n_gen: usize = 16;

    var serial_toks: [n_gen]u32 = undefined;
    {
        try fx.xfm.resetCache();
        var gen = try Generator.initWithOptions(io, a, &fx.xfm, &tok_dummy, &prompt, @intCast(n_gen), .{ .temperature = 0.0 }, &.{}, .{});
        defer gen.deinit(a);
        var n: usize = 0;
        while (try gen.next(a)) |tk| {
            serial_toks[n] = tk;
            n += 1;
        }
        try testing.expectEqual(n_gen, n);
    }

    // Default off when width_override == 0.
    {
        mtp_tree.width_override = 0;
        depth_bounds.active = .{};
        try fx.xfm.resetCache();
        var gen = try Generator.initWithOptions(io, a, &fx.xfm, &tok_dummy, &prompt, @intCast(n_gen), .{ .temperature = 0.0 }, &.{}, .{
            .mtp_enabled = true,
            .mtp = .{ .plugin = fx.head },
            .model_has_mtp = true,
        });
        defer gen.deinit(a);
        try testing.expect(!mtp_tree.eligible(&gen));
    }

    // Static widths 4, 6, 8 and capped --mtp-max-depth 2 match serial greedy bit-for-bit.
    const cases = [_]struct { w: usize, max_d: u32 }{
        .{ .w = 4, .max_d = 0 },
        .{ .w = 6, .max_d = 0 },
        .{ .w = 8, .max_d = 0 },
        .{ .w = 8, .max_d = 2 },
    };
    for (cases) |tc| {
        mtp_tree.width_override = tc.w;
        depth_bounds.active = .{ .min = 1, .max = tc.max_d };
        try fx.xfm.resetCache();
        var gen = try Generator.initWithOptions(io, a, &fx.xfm, &tok_dummy, &prompt, @intCast(n_gen), .{ .temperature = 0.0 }, &.{}, .{
            .mtp_enabled = true,
            .mtp = .{ .plugin = fx.head },
            .model_has_mtp = true,
        });
        defer gen.deinit(a);
        try testing.expect(mtp_tree.eligible(&gen));
        var got_toks: [n_gen]u32 = undefined;
        var n: usize = 0;
        while (try gen.nextMtp(a)) |res| {
            defer a.free(res.tokens);
            @memcpy(got_toks[n..][0..res.tokens.len], res.tokens);
            n += res.tokens.len;
        }
        try testing.expectEqual(n_gen, n);
        try testing.expectEqualSlices(u32, &serial_toks, &got_toks);
        try testing.expect(gen.mtp_attempted > 0);
    }

    // Sampled tree verify runs cleanly and respects token budget.
    {
        mtp_tree.width_override = 6;
        depth_bounds.active = .{};
        try fx.xfm.resetCache();
        var gen = try Generator.initWithOptions(io, a, &fx.xfm, &tok_dummy, &prompt, @intCast(n_gen), .{ .temperature = 0.8, .top_p = 0.9, .seed = 42 }, &.{}, .{
            .mtp_enabled = true,
            .mtp = .{ .plugin = fx.head },
            .model_has_mtp = true,
        });
        defer gen.deinit(a);
        try testing.expect(mtp_tree.eligible(&gen));
        var n: usize = 0;
        while (try gen.nextMtp(a)) |res| {
            defer a.free(res.tokens);
            n += res.tokens.len;
        }
        try testing.expectEqual(n_gen, n);
        try testing.expect(gen.mtp_attempted > 0);
    }
}

test "mtp tree: canonical prompt lookup composes with static Tree-MTP and matches serial greedy" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const saved_w = mtp_tree.width_override;
    const saved_b = depth_bounds.active;
    defer {
        mtp_tree.width_override = saved_w;
        depth_bounds.active = saved_b;
    }
    mtp_tree.width_override = 6;
    depth_bounds.active = .{};

    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var fx = try Fixture.open(io, a);
    defer fx.deinit(a);

    var tok_dummy: Tokenizer = undefined;
    const base_span = [_]u32{ 4, 9, 12, 15, 19, 23, 27, 31, 35 };
    const continuation = [_]u32{ 40, 41, 42, 43, 44, 45, 46, 47 };
    const prompt = base_span ++ continuation ++ [_]u32{ 2, 6 } ++ base_span;
    const n_gen: usize = 24;

    var first_serial_tok: u32 = 0;
    {
        try fx.xfm.resetCache();
        var gen = try Generator.initWithOptions(io, a, &fx.xfm, &tok_dummy, &prompt, @intCast(n_gen), .{ .temperature = 0.0 }, &.{}, .{});
        defer gen.deinit(a);
        first_serial_tok = gen.next_token_id;
        var n: usize = 0;
        while (try gen.next(a)) |_| n += 1;
        try testing.expectEqual(n_gen, n);
    }

    var prompt_hit: [prompt.len]u32 = prompt;
    prompt_hit[base_span.len] = first_serial_tok;

    var serial_hit_toks: [n_gen]u32 = undefined;
    {
        try fx.xfm.resetCache();
        var gen = try Generator.initWithOptions(io, a, &fx.xfm, &tok_dummy, &prompt_hit, @intCast(n_gen), .{ .temperature = 0.0 }, &.{}, .{});
        defer gen.deinit(a);
        var n: usize = 0;
        while (try gen.next(a)) |tk| {
            serial_hit_toks[n] = tk;
            n += 1;
        }
        try testing.expectEqual(n_gen, n);
    }

    var spec_toks: [n_gen]u32 = undefined;
    {
        try fx.xfm.resetCache();
        var gen = try Generator.initWithOptions(io, a, &fx.xfm, &tok_dummy, &prompt_hit, @intCast(n_gen), .{ .temperature = 0.0 }, &.{}, .{
            .mtp_enabled = true,
            .mtp = .{ .plugin = fx.head },
            .model_has_mtp = true,
        });
        defer gen.deinit(a);
        try testing.expect(mtp_tree.eligible(&gen));
        var n: usize = 0;
        while (try gen.nextMtp(a)) |res| {
            defer a.free(res.tokens);
            @memcpy(spec_toks[n..][0..res.tokens.len], res.tokens);
            n += res.tokens.len;
        }
        try testing.expectEqual(n_gen, n);
        try testing.expectEqualSlices(u32, &serial_hit_toks, &spec_toks);
        try testing.expect(gen.mtp_lookup_rounds >= 1);
    }
}
