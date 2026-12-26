//! The released Dory 2.0 4B geometry. Physical weights are shared, cache slots are not.
const generation = @import("../../sdk/config/generation.zig");
const sdk = @import("../../sdk/root.zig");
const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const gpa = std.heap.c_allocator;
const eql = std.mem.eql;
pub const plugin = sdk.Plugin{
    .name = "dory2",
    .kind = .model,
    .claims = &model_types,
    .gate_models = &.{"netprojects/Nemotron-Labs-Dory2.0-4B-MLX-8bit"},
};
pub const model_types = [_][]const u8{"dory2"};
pub const claims = sdk.claimsByType(&model_types);
pub const pattern = "lmlmlfmlmlmlfm" ++ "lmlmlfmlmlmlfmlmlmlfmlml" ++ "mlmlfmlmlmlmlm";
pub const max_verify = 16;
pub const Config = struct {
    vocab: c_int,
    loops: u32,
    quantized: bool,

    pub fn depth(c: Config) u32 {
        return 28 + 24 * c.loops;
    }
    pub fn physical(i: u32, loops: u32) u32 {
        if (i < 14) return i;
        if (i < 14 + 24 * loops) return 14 + (i - 14) % 24;
        return i - 24 * (loops - 1);
    }
    pub fn verifyBytes(c: Config) u64 {
        return @as(u64, 12 + 11 * c.loops) * (max_verify * 96 * 32 * 64 * 4 + (3 + max_verify) * 11264 * 2);
    }
    pub fn stateBytes(c: Config) u64 {
        return @as(u64, 12 + 11 * c.loops) * (96 * 32 * 64 * 4 + 3 * 11264 * 2);
    }
};

const Geometry = struct {
    hidden_size: u32 = 3072,
    intermediate_size: u32 = 12288,
    num_hidden_layers: u32 = 52,
    num_attention_heads: u32 = 24,
    num_key_value_heads: u32 = 8,
    head_dim: u32 = 128,
    linear_num_key_heads: u32 = 8,
    linear_num_value_heads: u32 = 96,
    linear_key_head_dim: u32 = 64,
    linear_value_head_dim: u32 = 32,
    linear_num_householder: u32 = 3,
    linear_conv_kernel_dim: u32 = 4,
    n_input_layers: u32 = 14,
    n_recurrent_layers: u32 = 24,
    n_output_layers: u32 = 14,
    loop_adapter_rank: u32 = 256,
    loop_conditioning_hidden_size: u32 = 256,
    loop_conditioning_max_loops: u32 = 4,
};
const Raw = struct {
    model_type: []const u8,
    vocab_size: u32,
    quantization_config: ?struct { quant_method: ?[]const u8 = null } = null,
    block_types: ?[]const []const u8 = null,
    layer_types: ?[]const []const u8 = null,
    n_recurrent_loops: u32,
    max_position_embeddings: u32,
    quantization: ?struct { bits: u32, group_size: u32, mode: []const u8 = "affine" } = null,
    hidden_act: []const u8,
    rms_norm_eps: f32,
    tie_word_embeddings: bool,
    loop_input_mixing: bool,
    recurrent_kv_cache_mode: []const u8 = "per_loop",
    bos_token_id: u32,
    eos_token_id: std.json.Value,
};

fn read(json: []const u8, p: *abi.Parsed) !Config {
    const options = std.json.ParseOptions{ .ignore_unknown_fields = true };
    const geometry = try std.json.parseFromSlice(Geometry, gpa, json, options);
    defer geometry.deinit();
    if (!std.meta.eql(geometry.value, Geometry{})) return error.UnsupportedDory2Geometry;
    const doc = try std.json.parseFromSlice(Raw, gpa, json, options);
    defer doc.deinit();
    const r = doc.value;
    if (!eql(u8, r.model_type, "dory2") or !eql(u8, r.hidden_act, "relu2") or r.rms_norm_eps != 1e-5 or
        r.tie_word_embeddings or !r.loop_input_mixing or !eql(u8, r.recurrent_kv_cache_mode, "per_loop")) return error.UnsupportedDory2Config;
    const blocks = r.block_types orelse r.layer_types orelse return error.MissingDory2Layers;
    if (r.layer_types != null and r.block_types != null) return error.AmbiguousDory2Layers;
    if (blocks.len != pattern.len) return error.InvalidBlockCount;
    for (blocks, pattern) |block, kind| {
        const expected: []const u8 = switch (kind) {
            'l' => "linear_attention",
            'f' => "full_attention",
            else => "mlp",
        };
        if (!eql(u8, block, expected)) return error.InvalidBlockOrder;
    }
    if (r.max_position_embeddings == 0 or r.max_position_embeddings > 262144) return error.InvalidContext;
    if (r.quantization_config) |q| if (q.quant_method != null) return error.UnsupportedDory2Quantization;
    if (r.vocab_size < 32 or r.vocab_size > 131072 or r.vocab_size % 32 != 0) return error.InvalidVocabulary;
    const n = r.n_recurrent_loops;
    if (n < 1 or n > 4) return error.InvalidLoopCount;
    const c = Config{ .vocab = @intCast(r.vocab_size), .loops = n, .quantized = r.quantization != null };
    p.* = .{ .caps = .{ .batches_decode = true, .batch_pads_kv = false, .prompt_last_row = c.quantized, .spec_rollback = c.quantized } };
    p.shell = .{
        .model_type = .of("dory2"),
        .vocab_size = r.vocab_size,
        .hidden_size = 3072,
        .intermediate_size = 12288,
        .num_hidden_layers = c.depth(),
        .num_attention_heads = 24,
        .num_key_value_heads = 8,
        .head_dim = 128,
        .max_position_embeddings = r.max_position_embeddings,
        .context_cap = r.max_position_embeddings,
        .act_dtype = .bf16,
        .state_dtype = .f32,
    };
    if (r.quantization) |q| {
        if (q.bits != 8 or q.group_size != 64 or !eql(u8, q.mode, "affine")) return error.ExpectedAffine8Group64;
        p.shell.quant = .{ .bits = 8, .mode = .affine, .group_size = 64 };
    }
    const eos: []const std.json.Value = switch (r.eos_token_id) {
        .array => |a| a.items,
        .integer => &.{r.eos_token_id},
        else => return error.InvalidSpecialTokens,
    };
    if (r.bos_token_id >= r.vocab_size or eos.len == 0 or eos.len > abi.max_eos) return error.InvalidSpecialTokens;
    p.shell.bos = r.bos_token_id;
    for (eos) |id| {
        if (id != .integer or id.integer < 0 or id.integer >= r.vocab_size) return error.InvalidSpecialTokens;
        generation.addEos(&p.shell, @intCast(id.integer));
    }
    p.chat = .{ .thinking_default = .on, .reasoning_dialect = .think_tags, .tool_dialect = .qwen_xml };
    p.spec.policy.drafter_ok = false;
    p.cache.ssm_state = .{ .entries = c.depth(), .dtype = .f32, .checkpoint_bytes = c.stateBytes() };
    const namespaces = [_][]const u8{ "dory2-per-loop-1", "dory2-per-loop-2", "dory2-per-loop-3", "dory2-per-loop-4" };
    p.cache.layout_namespace = .of(namespaces[n - 1]);
    return c;
}

pub fn parse(dir: *const abi.PackDir, json: abi.Str, _: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    if (span != null) return abi.Verdict.refuse(.unsupported, "dory2: no layer split");
    var p: abi.Parsed = .{};
    const c = read(json.slice(), &p) catch |err| {
        return abi.Verdict.named(.unsupported, @errorName(err));
    };
    if (!stub) generation.apply(dir, &p.shell);
    const cfg = gpa.create(Config) catch return abi.Verdict.refuse(.failed, "dory2: out of memory");
    cfg.* = c;
    p.private = cfg;
    out.* = p;
    return .ok;
}
pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}
pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private != null) gpa.destroy(of(p));
    p.private = null;
}
pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    if (span != null) return 0;
    const c = of(p);
    const count = @min(c.depth(), cap);
    for (out[0..count], 0..) |*entry, i| entry.* = switch (pattern[Config.physical(@intCast(i), c.loops)]) {
        'l' => .{ .kind = .linear },
        'f' => .{ .kind = .full, .nope = true, .kv_heads = 8, .k_dim = 128, .v_dim = 128 },
        else => .{ .kind = .none },
    };
    return count;
}
const t = std.testing;
pub const pack = @embedFile("../../fixtures/model-configs/dory2.json");
test "dory2: per-loop cache layout separates GDP and NoPE, including the output block" {
    var p: abi.Parsed = .{};
    var c = try read(pack, &p);
    try t.expectEqual(2, c.loops);
    try t.expectEqual(2, p.shell.eos_count);
    try t.expectEqual(8, p.shell.quant.bits);
    try t.expect(p.caps.prompt_last_row and p.caps.spec_rollback);
    inline for ([_][]const u8{ "1", "2", "3", "4" }, 1..) |s, n| {
        const json = try std.mem.replaceOwned(u8, t.allocator, pack, "loops\": 2", "loops\": " ++ s);
        defer t.allocator.free(json);
        c = try read(json, &p);
        p.private = &c;
        var layers: [124]abi.LayerCache = undefined;
        const len = layout(&p, null, &layers, layers.len);
        try t.expectEqual(28 + 24 * n, len);
        var gdp: usize = 0;
        var attn: usize = 0;
        for (layers[0..len]) |l| switch (l.kind) {
            .linear => gdp += 1,
            .full => {
                try t.expect(l.nope);
                attn += 1;
            },
            else => {},
        };
        try t.expectEqual(12 + 11 * n, gdp);
        try t.expectEqual(3 + 3 * n, attn);
        try t.expectEqual(abi.LayerKind.full, layers[len - 10].kind);
        try t.expect(std.mem.endsWith(u8, p.cache.layout_namespace.slice(), s));
    }
}
test "dory2: refuse incompatible recurrence, projection width, quantization and block order" {
    var p: abi.Parsed = .{};

    inline for (.{ .{ "loops\": 2", "loops\": 5", error.InvalidLoopCount }, .{ "loops\": 2", "loops\": 0", error.InvalidLoopCount }, .{ "\"linear_num_householder\": 3", "\"linear_num_householder\": 1", error.UnsupportedDory2Geometry }, .{ "\"bits\": 8", "\"bits\": 4", error.ExpectedAffine8Group64 }, .{ "full_attention", "mlp", error.InvalidBlockOrder } }) |case| {
        const bad = try std.mem.replaceOwned(u8, t.allocator, pack, case[0], case[1]);
        defer t.allocator.free(bad);
        try t.expectError(case[2], read(bad, &p));
    }
}

test "dory2: NVIDIA BF16 pack uses layer_types, four passes and scalar EOS" {
    var p: abi.Parsed = .{};
    const cfg = try read(@embedFile("../../fixtures/model-configs/dory2-bf16.json"), &p);
    try t.expect(!cfg.quantized and !p.caps.spec_rollback);
    try t.expectEqual(124, p.shell.num_hidden_layers);
    try t.expectEqual(1, p.shell.eos_count);
    try t.expectEqual(11, p.shell.eos[0]);
}
