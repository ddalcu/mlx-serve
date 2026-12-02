//! Amazon Ergo (`ergo`, ErgoForCausalLM): claim, MLX-free config parse into `Parsed` plus Ergo's own fields (3:1
//! sliding/global NoPE layout, dense prefix + MoE ReLU^2, per-expert output RMSNorm, foreign `mxfp4` quant config),
//! and `CacheHooks.layout`.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const sdk_plugin = @import("../../sdk/plugin.zig");
const generation = @import("../../sdk/config/generation.zig");
const quant_config = @import("../../sdk/config/quantization_config.zig");
const json = @import("../../sdk/config/json.zig");
const sliding_ring = @import("../../sdk/config/sliding_ring.zig");

pub const plugin = sdk_plugin.Plugin{
    .name = "ergo",
    .kind = .model,
    .claims = &model_types,
    .gate_models = &.{"Amazon-FMR/Ergo"},
};

pub const model_types = [_][]const u8{"ergo"};
pub const claims = sdk_plugin.claimsByType(&model_types);

/// Serial only in M1.
pub const batches_decode = false;

pub const max_layers = 256;

pub const Config = struct {
    vocab_size: u32,
    hidden_size: u32,
    num_hidden_layers: u32,
    num_dense_blocks: u32 = 1,
    first_dense_intermediate_size: u32 = 0,
    intermediate_size: u32 = 0,
    moe_intermediate_size: u32 = 0,
    shared_intermediate_size: u32 = 0,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    local_attention_window: u32 = 512,
    global_attention_every_n_layers: u32 = 4,
    global_attention_scale: ?f32 = null,
    rope_theta: f32 = 1_000_000.0,
    rms_norm_eps: f32 = 1e-12,
    max_position_embeddings: u32 = 1_048_576,
    num_experts: u32 = 0,
    num_experts_per_tok: u32 = 0,
    moe_expert_output_rms_norm: bool = true,
    moe_routed_scaling_factor: f32 = 1.0,
    tie_word_embeddings: bool = false,
    quant: abi.Quant = .{},
    block_json: []const u8 = "{}",

    /// 1-indexed global attention schedule: layers 3, 7, ..., 63 are global NoPE when `global_attention_every_n_layers == 4`.
    pub fn isGlobalLayer(c: *const Config, layer_idx: usize) bool {
        return c.global_attention_every_n_layers > 0 and ((layer_idx + 1) % c.global_attention_every_n_layers) == 0;
    }

    pub fn isDenseLayer(c: *const Config, layer_idx: usize) bool {
        return layer_idx < c.num_dense_blocks;
    }
};

const gpa = std.heap.c_allocator;

fn unsupported(comptime why: []const u8) abi.Verdict {
    return abi.Verdict.refuse(.unsupported, "ergo: " ++ why);
}

fn invalid(comptime why: []const u8) abi.Verdict {
    return abi.Verdict.refuse(.failed, "ergo: " ++ why);
}

/// Amazon-FMR/Ergo ships `quantization_config: {"quant_method": "mxfp4"}` for its raw OCP MXFP4 expert banks.
fn isMxfp4QuantConfig(root: json.Object) bool {
    const qc = json.object(json.field(root, "quantization_config")) orelse return false;
    const m = json.string(json.field(qc, "quant_method")) orelse return false;
    return std.mem.eql(u8, m, "mxfp4");
}

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    _ = settings_json;
    if (span != null) return unsupported("a layer span (the cluster split)");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const root = json.parseRoot(arena.allocator(), config_json.slice()) catch return invalid("config.json is not a JSON object");
    const mt = json.string(json.field(root, "model_type")) orelse return unsupported("no model_type");
    if (!std.mem.eql(u8, mt, "ergo")) return unsupported("another model_type");
    if (quant_config.foreign(root) and !isMxfp4QuantConfig(root)) return unsupported("a quantization_config naming another quant_method");

    const cfg = if (json.field(root, "text_config")) |tc|
        (json.object(tc) orelse return invalid("text_config"))
    else
        root;

    if ((json.intField(cfg, "moe_latent_size") catch return invalid("moe_latent_size")) orelse 0 != 0)
        return unsupported("moe_latent_size != 0");
    if (json.field(cfg, "moe_routing_method")) |rm| {
        const s = json.string(rm) orelse return invalid("moe_routing_method");
        if (!std.mem.eql(u8, s, "sigmoid_topk")) return unsupported("moe_routing_method other than sigmoid_topk");
    }

    var c: Config = .{
        .vocab_size = (json.intField(cfg, "vocab_size") catch return invalid("vocab_size")) orelse return invalid("vocab_size"),
        .hidden_size = (json.intField(cfg, "hidden_size") catch return invalid("hidden_size")) orelse return invalid("hidden_size"),
        .num_hidden_layers = (json.intField(cfg, "num_hidden_layers") catch return invalid("num_hidden_layers")) orelse return invalid("num_hidden_layers"),
        .num_dense_blocks = (json.intField(cfg, "num_dense_blocks") catch return invalid("num_dense_blocks")) orelse 1,
        .first_dense_intermediate_size = (json.intField(cfg, "first_dense_intermediate_size") catch return invalid("first_dense_intermediate_size")) orelse 0,
        .intermediate_size = (json.intField(cfg, "intermediate_size") catch return invalid("intermediate_size")) orelse 0,
        .moe_intermediate_size = (json.intField(cfg, "moe_intermediate_size") catch return invalid("moe_intermediate_size")) orelse 0,
        .shared_intermediate_size = (json.intField(cfg, "shared_intermediate_size") catch return invalid("shared_intermediate_size")) orelse 0,
        .num_attention_heads = (json.intField(cfg, "num_attention_heads") catch return invalid("num_attention_heads")) orelse return invalid("num_attention_heads"),
        .num_key_value_heads = (json.intField(cfg, "num_key_value_heads") catch return invalid("num_key_value_heads")) orelse return invalid("num_key_value_heads"),
        .head_dim = 0,
        .local_attention_window = (json.intField(cfg, "local_attention_window") catch return invalid("local_attention_window")) orelse 512,
        .global_attention_every_n_layers = (json.intField(cfg, "global_attention_every_n_layers") catch return invalid("global_attention_every_n_layers")) orelse 4,
        .max_position_embeddings = json.maxPositions(cfg, root) catch return invalid("max_position_embeddings"),
        .num_experts = (json.intField(cfg, "num_experts") catch return invalid("num_experts")) orelse 0,
        .num_experts_per_tok = (json.intField(cfg, "num_experts_per_tok") catch return invalid("num_experts_per_tok")) orelse 0,
    };
    if (c.max_position_embeddings == 0) c.max_position_embeddings = 1_048_576;
    if (c.first_dense_intermediate_size == 0) c.first_dense_intermediate_size = c.intermediate_size;
    if (c.moe_intermediate_size == 0) c.moe_intermediate_size = c.intermediate_size;

    if (c.num_attention_heads == 0 or c.num_hidden_layers == 0 or c.num_hidden_layers > max_layers)
        return unsupported("dimensions out of range");
    c.head_dim = (json.intField(cfg, "head_dim") catch return invalid("head_dim")) orelse c.hidden_size / c.num_attention_heads;

    if (json.floatField(cfg, "rms_norm_eps") catch return invalid("rms_norm_eps")) |v| c.rms_norm_eps = @floatCast(v);
    if (json.floatField(cfg, "rope_theta") catch return invalid("rope_theta")) |v| c.rope_theta = @floatCast(v);
    if (json.floatField(cfg, "moe_routed_scaling_factor") catch return invalid("moe_routed_scaling_factor")) |v| c.moe_routed_scaling_factor = @floatCast(v);
    if (json.floatField(cfg, "global_attention_scale") catch return invalid("global_attention_scale")) |v| {
        if (!(v > 0)) return invalid("global_attention_scale");
        c.global_attention_scale = @floatCast(v);
    }
    if (json.boolean(json.field(cfg, "moe_expert_output_rms_norm"))) |b| c.moe_expert_output_rms_norm = b;
    if (json.boolean(json.field(cfg, "tie_word_embeddings"))) |b| c.tie_word_embeddings = b;

    const has_moe = c.num_dense_blocks < c.num_hidden_layers;
    if (c.vocab_size == 0 or c.vocab_size > (1 << 22) or
        c.hidden_size == 0 or c.hidden_size > (1 << 16) or
        c.num_dense_blocks > c.num_hidden_layers or
        c.num_key_value_heads == 0 or c.num_attention_heads % c.num_key_value_heads != 0 or
        c.head_dim == 0 or c.head_dim % 2 != 0 or c.head_dim > 512 or
        !(c.rms_norm_eps > 0) or !(c.rope_theta > 0) or
        (c.num_dense_blocks > 0 and c.first_dense_intermediate_size == 0))
        return unsupported("dimensions out of range");
    if (has_moe and (c.num_experts == 0 or c.num_experts > 4096 or c.num_experts_per_tok == 0 or c.num_experts_per_tok > c.num_experts or c.moe_intermediate_size == 0))
        return unsupported("MoE dimensions out of range");

    var has_sliding = false;
    for (0..c.num_hidden_layers) |i| {
        if (!c.isGlobalLayer(i)) {
            has_sliding = true;
            break;
        }
    }
    if (has_sliding and c.local_attention_window == 0) return unsupported("local_attention_window");

    c.quant = json.quant(root) catch |e| return if (e == error.Unsupported) unsupported("quantization") else invalid("quantization");

    var p: abi.Parsed = .{ .caps = .{
        .batches_decode = batches_decode,
        .dflash_capture = true,
        .moe = has_moe,
    } };
    p.cache.sliding_ring = if (has_sliding) sliding_ring.rows(c.local_attention_window) else 0;
    const s = &p.shell;
    s.* = .{
        .vocab_size = c.vocab_size,
        .hidden_size = c.hidden_size,
        .intermediate_size = if (c.num_dense_blocks > 0) c.first_dense_intermediate_size else c.intermediate_size,
        .num_hidden_layers = c.num_hidden_layers,
        .num_attention_heads = c.num_attention_heads,
        .num_key_value_heads = c.num_key_value_heads,
        .head_dim = c.head_dim,
        .num_experts_per_tok = c.num_experts_per_tok,
        .moe_intermediate_size = c.moe_intermediate_size,
        .max_position_embeddings = c.max_position_embeddings,
        .context_cap = c.max_position_embeddings,
        .quant = c.quant,
        .act_dtype = .bf16,
        .model_type = abi.Str.of("ergo"),
    };
    if (json.field(cfg, "bos_token_id") orelse json.field(root, "bos_token_id")) |v| if (v == .integer and v.integer >= 0) {
        s.bos = json.int(v) orelse return invalid("bos_token_id");
    };
    json.eos(root, s) catch return invalid("eos_token_id");
    if (!stub) generation.apply(dir, s);

    const cfg_out = gpa.create(Config) catch return invalid("out of memory");
    c.block_json = json.blockJson(c.quant) catch {
        gpa.destroy(cfg_out);
        return invalid("out of memory");
    };
    cfg_out.* = c;
    p.private = cfg_out;
    out.* = p;
    return .ok;
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |ptr| {
        const c: *Config = @ptrCast(@alignCast(ptr));
        gpa.free(c.block_json);
        gpa.destroy(c);
    }
    p.private = null;
}

pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}

/// 3:1 sliding (`local_attention_window`) / global NoPE cache layout.
pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    if (span != null) return 0;
    const c = of(p);
    const n = @min(c.num_hidden_layers, cap);
    for (out[0..n], 0..) |*o, i| o.* = if (c.isGlobalLayer(i))
        .{ .kind = .full, .kv_heads = c.num_key_value_heads, .k_dim = c.head_dim, .v_dim = c.head_dim }
    else
        .{ .kind = .sliding, .window = c.local_attention_window, .kv_heads = c.num_key_value_heads, .k_dim = c.head_dim, .v_dim = c.head_dim };
    return n;
}

// ── tests ──

const testing = std.testing;
const fixture = @import("../../sdk/testing/fixture.zig");

fn parseJson(js: []const u8, out: *abi.Parsed) abi.Verdict {
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = js }} };
    const dir = mem.packDir();
    return parse(&dir, abi.Str.of(js), .{}, null, true, out);
}

/// Amazon-FMR/Ergo 55B release config.json.
pub const ergo_55b =
    \\{"architectures":["ErgoForCausalLM"],"model_type":"ergo","model_flavor":"55b","torch_dtype":"bfloat16",
    \\ "bos_token_id":2,"eos_token_id":1,"pad_token_id":0,"tie_word_embeddings":false,"vocab_size":262144,
    \\ "max_position_embeddings":1048576,"num_hidden_layers":64,"num_dense_blocks":1,"hidden_size":8192,
    \\ "first_dense_intermediate_size":32768,"intermediate_size":4096,"moe_intermediate_size":4096,
    \\ "shared_intermediate_size":8192,"moe_latent_size":0,"num_attention_heads":64,"num_key_value_heads":8,
    \\ "head_dim":128,"local_attention_window":512,"global_attention_every_n_layers":4,"global_attention_scale":null,
    \\ "rope_theta":1000000.0,"rms_norm_eps":1e-12,"num_experts":256,"num_experts_per_tok":8,
    \\ "moe_expert_output_rms_norm":true,"moe_routed_scaling_factor":2.8284271247461903,
    \\ "moe_routing_method":"sigmoid_topk","moe_load_balance_strategy":"deepseek",
    \\ "quantization_config":{"quant_method":"mxfp4"},"source_tp_size":1}
;

test "ergo config: Amazon-FMR/Ergo 55B parses with foreign mxfp4 quant_method and 3:1 sliding/global layout" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(ergo_55b, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expectEqual(@as(u32, 262144), p.shell.vocab_size);
    try testing.expectEqual(@as(u32, 8192), p.shell.hidden_size);
    try testing.expectEqual(@as(u32, 64), p.shell.num_hidden_layers);
    try testing.expectEqual(@as(u32, 128), p.shell.head_dim);
    try testing.expectEqual(@as(u64, 1_048_576), p.shell.context_cap);
    try testing.expectEqual(@as(i64, 2), p.shell.bos);
    try testing.expectEqualSlices(u32, &.{1}, p.shell.eos[0..p.shell.eos_count]);
    try testing.expect(p.caps.moe and p.caps.dflash_capture and !p.caps.batches_decode);
    try testing.expectEqual(sliding_ring.rows(512), p.cache.sliding_ring);
    try testing.expectEqual(@as(u32, 1), c.num_dense_blocks);
    try testing.expectEqual(@as(u32, 32768), c.first_dense_intermediate_size);
    try testing.expectEqual(@as(u32, 4096), c.moe_intermediate_size);
    try testing.expectEqual(@as(u32, 8192), c.shared_intermediate_size);
    try testing.expectEqual(@as(u32, 256), c.num_experts);
    try testing.expectEqual(@as(u32, 8), c.num_experts_per_tok);
    try testing.expectApproxEqAbs(@as(f32, 1e-12), c.rms_norm_eps, 1e-18);
    try testing.expectApproxEqAbs(@as(f32, 2.8284271), c.moe_routed_scaling_factor, 1e-6);
    try testing.expect(c.moe_expert_output_rms_norm);
    try testing.expect(c.global_attention_scale == null);
    try testing.expect(c.isDenseLayer(0) and !c.isDenseLayer(1));

    var lay: [64]abi.LayerCache = undefined;
    try testing.expectEqual(@as(u32, 64), layout(&p, null, &lay, lay.len));
    var n_global: usize = 0;
    var n_sliding: usize = 0;
    for (lay, 0..) |l, i| {
        if ((i + 1) % 4 == 0) {
            try testing.expectEqual(abi.LayerKind.full, l.kind);
            n_global += 1;
        } else {
            try testing.expectEqual(abi.LayerKind.sliding, l.kind);
            try testing.expectEqual(@as(u32, 512), l.window);
            n_sliding += 1;
        }
    }
    try testing.expectEqual(@as(usize, 16), n_global);
    try testing.expectEqual(@as(usize, 48), n_sliding);
}

test "ergo config: unsupported quant_method, routing method, latent MoE, span and broken JSON are refused" {
    const a = testing.allocator;
    const unsupported_cases = [_][2][]const u8{
        .{ "\"quant_method\":\"mxfp4\"", "\"quant_method\":\"fp8\"" },
        .{ "\"quant_method\":\"mxfp4\"", "\"quant_method\":\"modelopt\"" },
        .{ "\"moe_latent_size\":0", "\"moe_latent_size\":64" },
        .{ "\"moe_routing_method\":\"sigmoid_topk\"", "\"moe_routing_method\":\"softmax\"" },
        .{ "\"model_type\":\"ergo\"", "\"model_type\":\"llama\"" },
    };
    for (unsupported_cases) |case| {
        const js = try std.mem.replaceOwned(u8, a, ergo_55b, case[0], case[1]);
        defer a.free(js);
        var p: abi.Parsed = .{};
        const v = parseJson(js, &p);
        try testing.expect(v.code == .unsupported and p.private == null);
    }
    // Non-positive global_attention_scale is invalid; positive is accepted.
    {
        const bad_scale = try std.mem.replaceOwned(u8, a, ergo_55b, "\"global_attention_scale\":null", "\"global_attention_scale\":0");
        defer a.free(bad_scale);
        var p: abi.Parsed = .{};
        try testing.expectEqual(abi.Verdict.Code.failed, parseJson(bad_scale, &p).code);
        try testing.expect(p.private == null);
    }
    {
        const ok_scale = try std.mem.replaceOwned(u8, a, ergo_55b, "\"global_attention_scale\":null", "\"global_attention_scale\":1.5");
        defer a.free(ok_scale);
        var p: abi.Parsed = .{};
        try testing.expect(parseJson(ok_scale, &p).isOk());
        defer freeParsed(&p);
        try testing.expectApproxEqAbs(@as(f32, 1.5), of(&p).global_attention_scale.?, 1e-6);
    }
    // Layer span refused in M1.
    {
        const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = ergo_55b }} };
        const dir = mem.packDir();
        const sp: abi.LayerSpan = .{ .first = 0, .count = 32 };
        var p: abi.Parsed = .{};
        try testing.expectEqual(abi.Verdict.Code.unsupported, parse(&dir, abi.Str.of(ergo_55b), .{}, &sp, true, &p).code);
        try testing.expect(p.private == null);
    }
    var bad: abi.Parsed = .{};
    try testing.expectEqual(abi.Verdict.Code.failed, parseJson("{", &bad).code);
    try testing.expect(bad.private == null);
}
