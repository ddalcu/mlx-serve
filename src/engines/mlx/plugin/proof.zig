//! The served path on tiny random llama packs written to disk: `parseConfig` hands the pack to the llama plugin,
//! `driver.load` builds the shell, and every forward the engine makes (prefill, decode, verify, the lazy pipelined
//! decode step, captures, batched rows) is bit-equal to the legacy `Transformer`'s on the same pack (recorded to
//! `fixtures/`). Discovery's facts and the generic `ModelConfig` fields equal the legacy reading.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const model = @import("../../../sdk/config/model.zig");
const driver = @import("driver.zig");
const plugin_config = @import("config.zig");
const fixture = @import("../../../sdk/bases/proof/fixture.zig");
const discovery = @import("../../../host/registry/discovery.zig");
const KVCache = @import("../kv/cache.zig").KVCache;
const SSMCacheEntry = @import("../ssm/entry.zig").SSMCacheEntry;
const LogprobResult = @import("../sampling/logprobs.zig").LogprobResult;
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;
const CaptureLayers = @import("../forward_ctx.zig").CaptureLayers;
const Transformer = @import("../transformer.zig").Transformer;
const abi = @import("../../../abi/plugin.zig");
const quant_abi = @import("../../../abi/quant.zig");
const llama = @import("../../../plugins/llama/plugin.zig");
const HotPrefixCache = @import("../cache/prefix_cache.zig").HotPrefixCache;
const cache_ops = @import("../kv/cache_ops.zig");
const Generator = @import("../generate/generator.zig").Generator;
const Tokenizer = @import("../../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const both = @import("both.zig");

const testing = std.testing;
const Array = mlx.mlx_array;

/// A tiny llama pack's geometry and options.
pub const Geo = struct {
    hidden: u32 = 128,
    heads: u32 = 4,
    kv_heads: u32 = 2,
    head_dim: u32 = 32,
    inter: u32 = 256,
    vocab: u32 = 256,
    layers: u32 = 2,
    quantized: bool = false,
    llama3: bool = false,
    tied: bool = false,
};

pub fn configJson(a: std.mem.Allocator, g: Geo) ![]u8 {
    return std.fmt.allocPrint(a, "{{\"model_type\":\"llama\",\"hidden_size\":{d},\"intermediate_size\":{d},\"num_hidden_layers\":{d}," ++
        "\"num_attention_heads\":{d},\"num_key_value_heads\":{d},\"head_dim\":{d},\"vocab_size\":{d},\"rms_norm_eps\":1e-5," ++
        "\"rope_theta\":500000.0,\"max_position_embeddings\":4096,\"hidden_act\":\"silu\",\"bos_token_id\":1,\"eos_token_id\":[2,3]," ++
        "\"tie_word_embeddings\":{}{s}{s}}}", .{
        g.hidden,                                                                                                                                                                     g.inter,                                                                     g.layers, g.heads, g.kv_heads, g.head_dim, g.vocab, g.tied,
        if (g.llama3) ",\"rope_scaling\":{\"factor\":8.0,\"low_freq_factor\":1.0,\"high_freq_factor\":4.0,\"original_max_position_embeddings\":64,\"rope_type\":\"llama3\"}" else "", if (g.quantized) ",\"quantization\":{\"group_size\":64,\"bits\":4}" else "",
    });
}

fn at(buf: []u8, layer: usize, name: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "model.layers.{d}.{s}", .{ layer, name });
}

fn writePack(p: *fixture.Pack, g: Geo) !void {
    var buf: [128]u8 = undefined;
    const h: c_int = @intCast(g.hidden);
    const q: c_int = @intCast(g.heads * g.head_dim);
    const kv: c_int = @intCast(g.kv_heads * g.head_dim);
    const inter: c_int = @intCast(g.inter);
    try p.weight("model.embed_tokens", @intCast(g.vocab), h, g.quantized);
    try p.norm("model.norm.weight", h);
    if (!g.tied) try p.weight("lm_head", @intCast(g.vocab), h, g.quantized);
    for (0..g.layers) |i| {
        try p.norm(try at(&buf, i, "input_layernorm.weight"), h);
        try p.norm(try at(&buf, i, "post_attention_layernorm.weight"), h);
        try p.weight(try at(&buf, i, "self_attn.q_proj"), q, h, g.quantized);
        try p.weight(try at(&buf, i, "self_attn.k_proj"), kv, h, g.quantized);
        try p.weight(try at(&buf, i, "self_attn.v_proj"), kv, h, g.quantized);
        try p.weight(try at(&buf, i, "self_attn.o_proj"), h, q, g.quantized);
        try p.weight(try at(&buf, i, "mlp.gate_proj"), inter, h, g.quantized);
        try p.weight(try at(&buf, i, "mlp.up_proj"), inter, h, g.quantized);
        try p.weight(try at(&buf, i, "mlp.down_proj"), h, inter, g.quantized);
    }
}

/// The pack served through `parseConfig` and `driver.load`, as the engine loads it.
pub const Served = struct {
    tmp: testing.TmpDir,
    dir: []u8,
    cfg: model.ModelConfig,
    xfm: Transformer,
    layers: u32,

    pub fn open(sv: *Served, g: Geo, seed: u64) !void {
        const a = testing.allocator;
        const io = std.Io.Threaded.global_single_threaded.io();
        var p = fixture.Pack.init(seed);
        defer p.deinit();
        try writePack(&p, g);
        const json = try configJson(a, g);
        defer a.free(json);
        sv.* = .{ .tmp = testing.tmpDir(.{}), .dir = &.{}, .cfg = undefined, .xfm = undefined, .layers = g.layers };
        errdefer sv.tmp.cleanup();
        try sv.tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = json });
        var path_buf: [512]u8 = undefined;
        sv.dir = try a.dupe(u8, path_buf[0..try sv.tmp.dir.realPath(io, &path_buf)]);
        errdefer a.free(sv.dir);
        try p.save(sv.dir);
        sv.cfg = try model.parseConfig(io, a, sv.dir);
        errdefer sv.cfg.deinit(a);
        if (sv.cfg.plugin == null) return error.TestExpectedServedPack;
        sv.xfm = try driver.load(io, a, &sv.cfg, sv.dir, fixture.stream());
    }

    pub fn close(sv: *Served) void {
        sv.xfm.deinit();
        sv.cfg.deinit(testing.allocator);
        testing.allocator.free(sv.dir);
        sv.tmp.cleanup();
    }
};

/// One slot's cache and context.
pub const Slot = struct {
    kv: KVCache,
    off: usize = 0,
    ctx: ForwardCtx = undefined,

    pub fn init(s: *Slot, layers: u32) !void {
        s.* = .{ .kv = try KVCache.init(testing.allocator, layers) };
        s.ctx = .{ .cache = &s.kv, .moe_seq_offset = &s.off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    }
    pub fn deinit(s: *Slot) void {
        s.kv.deinit();
    }
};

/// The pack of `g` through the llama table on the legacy parse's config (as `parseConfig` builds it), against the
/// legacy forward's values recorded to `fixtures/<seed>.tape`.
fn openProof(p: *fixture.Pack, g: Geo, comptime seed: u64) !both.Both {
    const a = testing.allocator;
    try writePack(p, g);
    const json = try configJson(a, g);
    defer a.free(json);
    const name = std.fmt.comptimePrint("fixtures/{x}.tape", .{seed});
    return both.Both.replay(&llama.table, p, json, true, @embedFile(name));
}

fn proofCase(g: Geo, comptime seed: u64) !void {
    var p = fixture.Pack.init(seed);
    defer p.deinit();
    var b = try openProof(&p, g, seed);
    defer b.close();
    try testing.expect(b.xfm.plugin != null);
    if (g.llama3) try testing.expectEqualStrings("llama3-rope-v1", b.cfg.cacheLayoutNamespace().?);
    try b.expectSteps(&both.steps);
    try b.expectGreedy();
    try b.expectBatched();
    try b.expectDone();
}

// ── tests ──

test "plugin driver: a llama 4-bit pack served by its plugin is bit-equal to the legacy forward (steps, greedy, batched)" {
    try proofCase(.{ .quantized = true }, 0x11a3a);
}

test "plugin driver: a llama bf16 pack with the llama3 rope and a tied head is bit-equal to the legacy forward" {
    try proofCase(.{ .llama3 = true, .tied = true }, 0x5eed3);
}

test "plugin driver: a DFlash drafter on a served llama trunk reads its embedding and head and emits the legacy stream" {
    const a = testing.allocator;
    // The tiny assistant's geometry (`dflash.TinyFix`): hidden 64, targets layers 0 and 2, mask id 127.
    var p = fixture.Pack.init(0xdf1a5);
    defer p.deinit();
    var b = try openProof(&p, .{ .hidden = 64, .head_dim = 16, .inter = 128, .vocab = 128, .layers = 4, .tied = true }, 0xdf1a5);
    defer b.close();
    try testing.expect(b.xfm.supportsLayerCapture());
    var g = ops.Graph.init(a, fixture.stream());
    defer g.deinit();
    const ids = try fixture.tokens(&g, &.{ 4, 90, 127, 0, 33 });
    const hidden = try g.reshape(try g.adopt(try b.xfm.rawEmbedding(ids)), &.{ 1, 5, 64 });
    try b.check(try g.adopt(try b.xfm.rawEmbedding(ids)), false);
    try b.check(try g.adopt(try b.xfm.lmHeadForDraft(hidden)), false);
    var tokens: [16]u32 = undefined;
    var accepted: std.ArrayList(u32) = .empty;
    defer accepted.deinit(a);
    try both.dflashRun(&b.xfm, &tokens, &accepted);
    for ([_][]const u32{ &tokens, accepted.items }) |got| try b.check(try g.fromSlice(u32, got, &.{@intCast(got.len)}), true);
    try b.expectDone();
}

/// Fields the forward alone reads: the plugin keeps them, the adapter leaves their defaults.
const plugin_owned = [_][]const u8{ "rms_norm_eps", "rope_theta", "rope_local_base_freq", "rope_llama3", "tie_word_embeddings", "query_pre_attn_scalar", "plugin" };

fn expectGenericFieldsEqual(served: *const model.ModelConfig, legacy: *const model.ModelConfig) !void {
    @setEvalBranchQuota(100_000);
    inline for (@typeInfo(model.ModelConfig).@"struct".field_names) |name| {
        const owned = comptime for (plugin_owned) |n| {
            if (std.mem.eql(u8, n, name)) break true;
        } else false;
        // The window is read only on a sliding model.
        const idle = comptime std.mem.startsWith(u8, name, "sliding_window");
        if (!owned and !(idle and !legacy.has_sliding_window)) {
            const x = @field(served, name);
            const y = @field(legacy, name);
            const same = switch (@typeInfo(@FieldType(model.ModelConfig, name))) {
                .pointer => std.mem.eql(u8, x, y),
                .optional => |o| if (@typeInfo(o.child) == .pointer and @typeInfo(o.child).pointer.size == .slice) (x == null) == (y == null) and (x == null or std.mem.eql(u8, x.?, y.?)) else std.meta.eql(x, y),
                else => std.meta.eql(x, y),
            };
            if (!same) {
                std.debug.print("plugin config: field {s} differs from the legacy parse\n", .{name});
                return error.ConfigFieldDiffers;
            }
        }
    }
    try testing.expectEqual(legacy.contextCap(), served.contextCap());
    try testing.expectEqualSlices(u32, legacy.eosTokenSlice(), served.eosTokenSlice());
}

test "plugin config: the served ModelConfig equals the legacy parse on every generic field, and discovery's facts too" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const mistral = @embedFile("../../../fixtures/model-configs/mistral.json");
    // The fixture's bitsandbytes block keeps it on the legacy path; without it the pack is the llama plugin's.
    const mistral_plain = try std.mem.replaceOwned(u8, a, mistral, "\"quantization_config\"", "\"quantization_config_off\"");
    defer a.free(mistral_plain);
    const mistral_as_llama = try std.mem.replaceOwned(u8, a, mistral_plain, "\"mistral\"", "\"llama\"");
    defer a.free(mistral_as_llama);
    const q4 = try configJson(a, .{ .quantized = true });
    defer a.free(q4);
    const bf16 = try configJson(a, .{ .llama3 = true, .tied = true });
    defer a.free(bf16);
    for ([_][]const u8{ q4, bf16, mistral_as_llama }) |json| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = json });
        try tmp.dir.writeFile(io, .{ .sub_path = "generation_config.json", .data = "{\"temperature\":0.6,\"top_p\":0.9,\"eos_token_id\":[2,9]}" });
        var path_buf: [512]u8 = undefined;
        const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
        var served = try model.parseConfig(io, a, dir);
        defer served.deinit(a);
        try testing.expect(served.plugin != null);
        var legacy = try model.parseConfigFromJson(a, json);
        defer legacy.deinit(a);
        // The sidecar half of the legacy load (`parseConfig` past `parseConfigFromJson`).
        legacy.gen_temperature = 0.6;
        legacy.gen_top_p = 0.9;
        legacy.mergeEosTokens(&.{ 2, 9 });
        try expectGenericFieldsEqual(&served, &legacy);

        const stub = discovery.readStubMeta(io, a, dir);
        const want = discovery.parseStubMeta(a, json, false);
        inline for (.{ "vocab_size", "hidden_size", "num_hidden_layers", "max_position_embeddings", "quant_bits", "is_moe", "has_vision", "has_video" }) |f|
            try testing.expectEqual(@field(want, f), @field(stub, f));
    }
}

test "plugin config: a shape its plugin declines is refused by name; a drafter sidecar or launch overrides serve" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const q4 = try configJson(a, .{ .quantized = true });
    defer a.free(q4);
    const sliding = try std.mem.concat(a, u8, &.{ q4[0 .. q4.len - 1], ",\"layer_types\":[\"full_attention\",\"sliding_attention\"]}" });
    defer a.free(sliding);
    const cases = [_]struct { json: []const u8, drafter: bool = false, refused: bool = true }{
        .{ .json = "{\"model_type\":\"qwen3\",\"hidden_size\":128,\"num_attention_heads\":4}" },
        .{ .json = sliding },
        .{ .json = q4, .drafter = true, .refused = false },
    };
    for (cases) |c| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = c.json });
        if (c.drafter) {
            try tmp.dir.createDirPath(io, "drafter");
            try tmp.dir.writeFile(io, .{ .sub_path = "drafter/config.json", .data = "{\"block_size\":16,\"mask_token_id\":5,\"target_layer_ids\":[0,1]}" });
        }
        var path_buf: [512]u8 = undefined;
        const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
        if (c.refused) {
            try testing.expectError(error.PluginDeclinedNoLegacy, plugin_config.parseServed(io, a, dir, c.json, null));
        } else {
            var got = (try plugin_config.parseServed(io, a, dir, c.json, null)) orelse return error.TestExpectedPluginParse;
            got.deinit(a);
        }
    }
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = q4 });
    var path_buf: [512]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    // The overrides reach the plugin's parse as they reach the legacy one.
    model.setConfigOverrides("{\"max_position_embeddings\":8192}");
    defer model.setConfigOverrides(null);
    var got = (try plugin_config.parseServed(io, a, dir, q4, null)) orelse return error.TestExpectedPluginParse;
    defer got.deinit(a);
    try testing.expectEqual(@as(u32, 8192), got.max_position_embeddings);
    // A served load (an outside plugin's too: both bind in `resolve`) reads its bill's terms once, where it binds.
    try testing.expect(got.plugin.?.bill_terms != null);
}

test "plugin config: a served pack's engine config is the legacy parse with the binding attached" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var b: Served = undefined;
    try b.open(.{ .quantized = true }, 0xc0f6);
    defer b.close();
    try testing.expect(b.cfg.plugin != null);
    var legacy = try model.parseConfigLegacy(io, a, b.dir);
    defer legacy.deinit(a);
    try testing.expect(legacy.plugin == null);
    try both.expectGenericFieldsEqual(&b.cfg, &legacy, &.{});
}

test "plugin load: a trunk_weight that refuses serves the model without drafters" {
    const T = struct {
        fn refuse(m: *anyopaque, which: abi.TrunkWeight, out: *quant_abi.Weight) callconv(.c) abi.Verdict {
            if (which == .head) return abi.Verdict.refuse(.unsupported, "a head in no shape a drafter reads");
            return llama.table.spec.?.trunk_weight.?(m, which, out);
        }
        const spec: abi.SpecHooks = .{ .trunk_weight = &refuse };
        const table: abi.ModelTable = blk: {
            var t = llama.table;
            t.spec = &spec;
            break :blk t;
        };
    };
    var b: Served = undefined;
    try b.open(.{ .quantized = true }, 0x7e5f);
    defer b.close();
    try testing.expect(b.xfm.plugin.?.drafters);
    const io = std.Io.Threaded.global_single_threaded.io();
    const llama_table = b.cfg.plugin.?.table;
    b.cfg.plugin.?.table = &T.table;
    defer b.cfg.plugin.?.table = llama_table;
    var x = try driver.load(io, testing.allocator, &b.cfg, b.dir, fixture.stream());
    defer x.deinit();
    try testing.expect(!x.plugin.?.drafters and !x.supportsLayerCapture() and x.emb_w.ctx == null);
}

test "plugin load: a tower map takes the pack's vision tower tensors, a text load reads none" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const g: Geo = .{ .quantized = true };
    var p = fixture.Pack.init(0x70e7);
    defer p.deinit();
    try writePack(&p, g);
    try p.norm("vision_tower.blocks.0.norm1.weight", 32);
    try p.norm("multi_modal_projector.norm.weight", 32);
    const json = try configJson(a, g);
    defer a.free(json);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = json });
    var path_buf: [512]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    try p.save(dir);
    var cfg = try model.parseConfig(io, a, dir);
    defer cfg.deinit(a);
    var tower = model.Weights.init(a);
    defer tower.deinit();
    var x = try driver.loadWith(io, a, &cfg, dir, fixture.stream(), &tower);
    defer x.deinit();
    try testing.expectEqual(@as(u32, 2), tower.map.count());
    try testing.expect(tower.map.contains("vision_tower.blocks.0.norm1.weight") and tower.map.contains("multi_modal_projector.norm.weight"));
    var y = try driver.load(io, a, &cfg, dir, fixture.stream());
    y.deinit();
}

test "plugin load: a table that keeps none of the pack's tensors reads its own, the engine loads none" {
    const T = struct {
        var lent: ?bool = null;
        fn keepNone(_: *const abi.Parsed, _: abi.Str) callconv(.c) bool {
            return false;
        }
        fn load(ctx: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
            lent = ctx.weights != null;
            if (ctx.weights) |src| {
                if (src.tensor("model.norm.weight").ctx != null) return null;
                var own = model.loadWeightsFile(testing.allocator, ctx.model_dir.slice(), "model.safetensors") catch return null;
                defer own.deinit();
                var local = ctx.*;
                local.weights = &own.source();
                return llama.table.load(&local, out);
            }
            out.* = abi.Verdict.refuse(.failed, "the fixture reads only its load context");
            return null;
        }
        const hooks: abi.WeightHooks = .{ .keep_key = &keepNone };
        const table: abi.ModelTable = blk: {
            var t = llama.table;
            t.weights = &hooks;
            t.load = &load;
            break :blk t;
        };
    };
    var b: Served = undefined;
    try b.open(.{}, 0x6eed);
    defer b.close();
    const io = std.Io.Threaded.global_single_threaded.io();
    try b.tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"model.norm.weight\":\"model.safetensors\"}}" });
    const llama_table = b.cfg.plugin.?.table;
    b.cfg.plugin.?.table = &T.table;
    defer b.cfg.plugin.?.table = llama_table;
    try testing.expectError(error.PluginLoadFailed, driver.load(io, testing.allocator, &b.cfg, b.dir, fixture.stream()));
    try testing.expectEqual(@as(?bool, false), T.lent);

    // A tensor worker still scans the pack, with or without a shard index.
    b.cfg.dist_shard = .{ .rank = 1, .size = 2 };
    const dist: abi.DistOps = .{ .rank = 1, .world_size = 2, .all_sum = undefined, .all_gather = undefined };
    for ([_]bool{ true, false }) |indexed| {
        if (!indexed) try b.tmp.dir.deleteFile(io, "model.safetensors.index.json");
        var worker = try driver.loadWithDist(io, testing.allocator, &b.cfg, b.dir, mlx.mlx_default_cpu_stream_new(), &dist);
        defer worker.deinit();
        try mlx.checkError();
        try testing.expectEqual(@as(?bool, true), T.lent);
    }
    try b.tmp.dir.deleteFile(io, "model.safetensors");
    try testing.expectError(error.NoWeightFiles, model.loadModelWeights(io, testing.allocator, b.dir, &b.cfg, false));
}

test "plugin driver: a load is handed the kind of the stream it loads on (LoadCtx.stream_kind), GPU and CPU" {
    const T = struct {
        var kind: ?abi.StreamKind = null;
        fn keepNone(_: *const abi.Parsed, _: abi.Str) callconv(.c) bool {
            return false;
        }
        fn load(ctx: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
            kind = ctx.streamKind();
            out.* = abi.Verdict.refuse(.failed, "the fixture reads only its load context");
            return null;
        }
        const hooks: abi.WeightHooks = .{ .keep_key = &keepNone };
        const table: abi.ModelTable = blk: {
            var t = llama.table;
            t.weights = &hooks;
            t.load = &load;
            break :blk t;
        };
    };
    var b: Served = undefined;
    try b.open(.{}, 0x5c1d);
    defer b.close();
    const io = std.Io.Threaded.global_single_threaded.io();
    try b.tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"model.norm.weight\":\"model.safetensors\"}}" });
    const llama_table = b.cfg.plugin.?.table;
    b.cfg.plugin.?.table = &T.table;
    defer b.cfg.plugin.?.table = llama_table;
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    try testing.expectError(error.PluginLoadFailed, driver.load(io, testing.allocator, &b.cfg, b.dir, cpu));
    try testing.expectEqual(@as(?abi.StreamKind, .cpu), T.kind);
    // The GPU half needs a GPU stream that runs Metal kernels.
    if (mlx.noGpuBackend()) return;
    const gpu = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(gpu);
    if (!mlx.streamIsGpu(gpu)) return;
    T.kind = null;
    try testing.expectError(error.PluginLoadFailed, driver.load(io, testing.allocator, &b.cfg, b.dir, gpu));
    try testing.expectEqual(@as(?abi.StreamKind, .gpu), T.kind);
}

test "plugin cache: a module-owned state's resume point and resident bytes come from the table" {
    const T = struct {
        var media_seen = false;
        var asked: u32 = 0;
        fn resumeAt(_: *anyopaque, _: u32, prompt: abi.Span(u32), media: abi.Array) callconv(.c) u64 {
            media_seen = media.ctx != null;
            asked += 1;
            return prompt.len; // all of it: the engine keeps the last token to forward
        }
        fn bytes(_: *anyopaque) callconv(.c) u64 {
            return 4096;
        }
        const cache: abi.CacheHooks = .{ .resume_prompt = &resumeAt, .state_bytes = &bytes };
        const table: abi.ModelTable = blk: {
            var t = llama.table;
            t.cache = &cache;
            break :blk t;
        };
    };
    var b: Served = undefined;
    try b.open(.{}, 0x2e5a);
    defer b.close();
    const prompt = [_]u32{ 4, 8, 15, 16 };
    var ctx: ForwardCtx = undefined;
    ctx.plugin_slot = 0;
    try testing.expectEqual(@as(?u64, null), driver.resumePrompt(&b.xfm, &ctx, 0, &prompt, null));
    try testing.expectEqual(@as(u64, 0), driver.stateBytes(&b.xfm));
    b.xfm.plugin.?.table = &T.table;
    try testing.expectEqual(@as(?u64, 3), driver.resumePrompt(&b.xfm, &ctx, 0, &prompt, null));
    try testing.expectEqual(@as(?u64, null), driver.resumePrompt(&b.xfm, &ctx, 77, &prompt, null));
    try testing.expectEqual(@as(u32, 1), T.asked);
    try testing.expect(!T.media_seen);
    try testing.expectEqual(@as(u64, 4096), driver.stateBytes(&b.xfm));
}

test "plugin forward: a module-owned model's prompt reads only the last row's logits and the step moves by the rows" {
    const T = struct {
        /// The module keeps its own state: the double forwards on a scratch cache and never touches the slot's.
        fn forward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            var scratch = KVCache.init(testing.allocator, 2) catch return abi.Verdict.refuse(.failed, "scratch");
            defer scratch.deinit();
            var slot: cache_ops.Slot = .{ .kv = &scratch };
            const handles = [_]abi.Handle{slot.handle()};
            var g = f.*;
            g.caches = .of(&handles);
            g.positions = .of(&[_]u32{0});
            return llama.table.forward(m, &g, out);
        }
        const table: abi.ModelTable = blk: {
            var t = llama.table;
            t.forward = &forward;
            break :blk t;
        };
    };
    var b: Served = undefined;
    try b.open(.{ .quantized = true }, 0x30d5);
    defer b.close();
    var s: [2]Slot = undefined;
    for (&s) |*x| try x.init(b.layers);
    defer for (&s) |*x| x.deinit();
    var g = ops.Graph.init(testing.allocator, fixture.stream());
    defer g.deinit();
    const ids = try fixture.tokens(&g, &.{ 7, 8, 9, 10, 11 });
    const want = try g.adopt(try b.xfm.forwardWith(&s[0].ctx, ids));
    b.xfm.plugin.?.table = &T.table;
    b.xfm.config.plugin.?.parsed.caps.owns_decode_state = true;
    const got = try g.adopt(try b.xfm.forwardWith(&s[1].ctx, ids));
    try testing.expectEqualSlices(c_int, &.{ 1, 1, 256 }, ops.shape(got));
    try ops.expectBitEqual(got, try g.sliceAxis(want, 1, 4, 5));
    try testing.expectEqual(@as(usize, 5), s[1].kv.step);
}

test "plugin forward_group: rows carry the solo Forward and settle as solo forwards do" {
    const T = struct {
        const Seen = struct { mode: abi.Mode, logits: abi.Logits, rows: u32, pos: u32, eval_every: u32, adapter: u64, prefill: bool, abl_strengths: usize, abl_first: f32 };
        var seen: [4]Seen = undefined;
        var n_seen: usize = 0;
        var fail_group: bool = false;
        fn record(f: *const abi.Forward) void {
            const abl_strengths: usize = if (f.ablation) |a| a.strengths.len else 0;
            seen[n_seen] = .{
                .mode = f.mode,
                .logits = f.logits,
                .rows = f.rows,
                .pos = f.positions.slice()[0],
                .eval_every = f.eval_every,
                .adapter = f.adapter_id,
                .prefill = f.prefill,
                .abl_strengths = abl_strengths,
                .abl_first = if (abl_strengths > 0) f.ablation.?.strengths.slice()[0] else 0,
            };
            n_seen += 1;
        }
        /// The module keeps its own state: forward on a scratch cache, never the slot's
        /// (as a real `owns_decode_state` plugin does), so the slot's step moves only in settle.
        fn serve(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) abi.Verdict {
            var scratch = KVCache.init(testing.allocator, 2) catch return abi.Verdict.refuse(.failed, "scratch");
            defer scratch.deinit();
            var slot: cache_ops.Slot = .{ .kv = &scratch };
            const handles = [_]abi.Handle{slot.handle()};
            var g = f.*;
            g.caches = .of(&handles);
            g.positions = .of(&[_]u32{0});
            return llama.table.forward(m, &g, out);
        }
        fn forward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            record(f);
            return serve(m, f, out);
        }
        fn forwardGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
            if (fail_group) return abi.Verdict.refuse(.failed, "boom");
            for (fs[0..n]) |*f| record(f);
            for (fs[0..n], 0..) |*f, k| {
                const v = serve(m, f, &outs[k]);
                if (!v.isOk()) return v;
            }
            return abi.Verdict.ok;
        }
        const table: abi.ModelTable = blk: {
            var t = llama.table;
            t.forward = &forward;
            t.forward_group = &forwardGroup;
            break :blk t;
        };
    };
    var b: Served = undefined;
    try b.open(.{ .quantized = true }, 0x61d2);
    defer b.close();
    b.xfm.plugin.?.table = &T.table;
    b.xfm.config.plugin.?.parsed.caps.owns_decode_state = true;
    var s: [4]Slot = undefined;
    for (&s) |*x| try x.init(b.layers);
    defer for (&s) |*x| x.deinit();
    var g = ops.Graph.init(testing.allocator, fixture.stream());
    defer g.deinit();
    const ids0 = try fixture.tokens(&g, &.{ 7, 8, 9, 10, 11 });
    const ids1 = try fixture.tokens(&g, &.{ 3, 1, 4, 1, 5, 9, 2, 6 });
    // Solo baselines on slots 0 and 3 (their builds are recorded), then the same spans as
    // group rows 0 and 1 on slots 1 and 2. The solo logits are kept: the group rows must
    // match them value for value, not just in shape.
    const solo0 = try g.adopt(try b.xfm.forwardWith(&s[0].ctx, ids0));
    const solo1 = try g.adopt(try b.xfm.forwardWith(&s[3].ctx, ids1));
    const solo_seen = T.seen[0];
    T.n_seen = 0;
    var cap0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cap0);
    s[1].ctx.capture_hidden = &cap0;
    var outs: [2]Array = undefined;
    try driver.forwardPrefillGroup(&b.xfm, &.{ &s[1].ctx, &s[2].ctx }, &.{ ids0, ids1 }, &outs);
    defer for (outs) |o| {
        _ = mlx.mlx_array_free(o);
    };
    try testing.expectEqual(@as(usize, 2), T.n_seen);
    // Row 0's Forward is the solo Forward for the same ctx start, field for field.
    try testing.expectEqual(solo_seen.mode, T.seen[0].mode);
    try testing.expectEqual(solo_seen.logits, T.seen[0].logits);
    try testing.expectEqual(solo_seen.rows, T.seen[0].rows);
    try testing.expectEqual(solo_seen.pos, T.seen[0].pos);
    try testing.expectEqual(solo_seen.eval_every, T.seen[0].eval_every);
    try testing.expectEqual(solo_seen.adapter, T.seen[0].adapter);
    try testing.expectEqual(solo_seen.prefill, T.seen[0].prefill);
    try testing.expectEqual(@as(u32, 8), T.seen[1].rows);
    // Settle: last-row logits under owns_decode_state, steps advanced by the rows, capture filled.
    try testing.expectEqualSlices(c_int, &.{ 1, 1, 256 }, ops.shape(outs[0]));
    try testing.expectEqualSlices(c_int, &.{ 1, 1, 256 }, ops.shape(outs[1]));
    // Values: a swapped logits_out[k] would pass the shape checks above. The solo baseline
    // is already last-row shaped ([1, 1, vocab] under owns_decode_state), so compare directly.
    try ops.expectBitEqual(outs[0], solo0);
    try ops.expectBitEqual(outs[1], solo1);
    try testing.expectEqual(@as(usize, 5), s[1].off);
    try testing.expectEqual(@as(usize, 8), s[2].off);
    // Own-state rows forward on scratch caches (see `serve`), so each slot's step moves
    // only by its settle: the row count, and nothing the fake table appended to the slot.
    try testing.expectEqual(@as(usize, 5), s[1].kv.step);
    try testing.expectEqual(@as(usize, 8), s[2].kv.step);
    try testing.expect(cap0.ctx != null);
    // Ablation: an ablated row carries a one-row table with its own strength; the plain row none.
    b.xfm.config.plugin.?.parsed.caps.ablation = true;
    var dir: [128]f32 = @splat(0);
    dir[0] = 1;
    s[1].ctx.ablation = .{ .direction = &dir, .strength = 0.25, .key = 7 };
    T.n_seen = 0;
    var outs2: [2]Array = undefined;
    try driver.forwardPrefillGroup(&b.xfm, &.{ &s[1].ctx, &s[2].ctx }, &.{ ids0, ids1 }, &outs2);
    defer for (outs2) |o| {
        _ = mlx.mlx_array_free(o);
    };
    try testing.expectEqual(@as(usize, 1), T.seen[0].abl_strengths);
    try testing.expectEqual(@as(f32, 0.25), T.seen[0].abl_first);
    try testing.expectEqual(@as(usize, 0), T.seen[1].abl_strengths);
    s[1].ctx.ablation = null;
    // Failure path: a refusing group errors cleanly with an ablated row in flight (the
    // function-scope defer frees every row's table; a double free would crash here).
    s[0].ctx.ablation = .{ .direction = &dir, .strength = 0.5, .key = 9 };
    T.fail_group = true;
    var outs3: [2]Array = undefined;
    try testing.expectError(error.PluginForwardFailed, driver.forwardPrefillGroup(&b.xfm, &.{ &s[0].ctx, &s[2].ctx }, &.{ ids0, ids1 }, &outs3));
    T.fail_group = false;
    s[0].ctx.ablation = null;
    // A capture_layers request is refused before any row is built (the group call cannot
    // carry layer captures; the solo path serves them).
    var cap_out = [_]mlx.mlx_array{mlx.mlx_array_new()};
    defer _ = mlx.mlx_array_free(cap_out[0]);
    var cl: CaptureLayers = .{ .ids = &.{0}, .out = &cap_out };
    s[0].ctx.capture_layers = &cl;
    defer s[0].ctx.capture_layers = null;
    var outs4: [1]Array = undefined;
    try testing.expectError(error.PluginForwardUnsupported, driver.forwardPrefillGroup(&b.xfm, &.{&s[0].ctx}, &.{ids0}, &outs4));
}

test "plugin forward: the host asks a prompt_last_row model for one row of a prompt read only there, and every row of a verify, a capture, an all-rows read or a model without the cap" {
    const T = struct {
        var asked: ?abi.Logits = null;
        fn forward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            asked = f.logits;
            return llama.table.forward(m, f, out);
        }
        const table: abi.ModelTable = blk: {
            var t = llama.table;
            t.forward = &forward;
            break :blk t;
        };
    };
    const Case = struct { cap: bool, last_row: bool, verify: bool = false, capture: bool = false, asks: abi.Logits };
    const cases = [_]Case{
        .{ .cap = false, .last_row = true, .asks = .all_rows },
        .{ .cap = true, .last_row = false, .asks = .all_rows },
        .{ .cap = true, .last_row = true, .verify = true, .asks = .all_rows },
        .{ .cap = true, .last_row = true, .capture = true, .asks = .all_rows },
        .{ .cap = true, .last_row = true, .asks = .last_row },
    };
    var b: Served = undefined;
    try b.open(.{ .quantized = true }, 0x1a57);
    defer b.close();
    b.xfm.plugin.?.table = &T.table;
    var g = ops.Graph.init(testing.allocator, fixture.stream());
    defer g.deinit();
    const ids = try fixture.tokens(&g, &.{ 7, 8, 9, 10, 11 });
    var no_state: [0]SSMCacheEntry = .{};
    var every: ?Array = null;
    for (cases) |c| {
        var s: Slot = undefined;
        try s.init(b.layers);
        defer s.deinit();
        b.xfm.config.plugin.?.parsed.caps.prompt_last_row = c.cap;
        s.ctx.last_row_logits = c.last_row;
        s.ctx.spec_verify = c.verify;
        if (c.capture) {
            s.ctx.capture_ssm_seq = true;
            s.ctx.ssm_entries = &no_state;
        }
        const got = try g.adopt(try b.xfm.forwardWith(&s.ctx, ids));
        try testing.expectEqual(c.asks, T.asked.?);
        if (c.asks == .all_rows) {
            try testing.expectEqualSlices(c_int, &.{ 1, 5, 256 }, ops.shape(got));
            if (every == null) {
                try ops.eval(got);
                every = got;
            }
            continue;
        }
        // The one row is the all-rows prompt forward's last, bit for bit.
        try testing.expectEqualSlices(c_int, &.{ 1, 1, 256 }, ops.shape(got));
        try ops.expectBitEqual(got, try g.sliceAxis(every.?, 1, 4, 5));
    }
}

test "plugin forward: a prompt asks a prompt_last_row model for its last row, chunked or whole, an echo of prompt logprobs every row, and the generator keeps no ask" {
    const T = struct {
        var asked: ?abi.Logits = null;
        fn forward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            if (f.rows > 1) asked = f.logits;
            return llama.table.forward(m, f, out);
        }
        const table: abi.ModelTable = blk: {
            var t = llama.table;
            t.forward = &forward;
            break :blk t;
        };
    };
    const io = std.Io.Threaded.global_single_threaded.io();
    var b: Served = undefined;
    try b.open(.{}, 0x1a58);
    defer b.close();
    b.xfm.plugin.?.table = &T.table;
    const caps = &b.xfm.config.plugin.?.parsed.caps;
    caps.prompt_last_row = true;
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    for ([_]bool{ false, true }) |whole| {
        caps.whole_prompt_prefill = whole;
        try b.xfm.resetCache();
        T.asked = null;
        var gen = try Generator.initWithOptions(io, testing.allocator, &b.xfm, &tok, &prompt, 2, .{ .temperature = 0.0 }, &.{}, .{});
        defer gen.deinit(testing.allocator);
        try testing.expectEqual(abi.Logits.last_row, T.asked.?);
        try testing.expect(!gen.ctx.last_row_logits);
    }
    var lps: std.ArrayList(LogprobResult) = .empty;
    defer {
        for (lps.items) |lp| testing.allocator.free(lp.top_logprobs);
        lps.deinit(testing.allocator);
    }
    try b.xfm.resetCache();
    var gen = try Generator.initWithOptions(io, testing.allocator, &b.xfm, &tok, &prompt, 2, .{ .temperature = 0.0 }, &.{}, .{ .prompt_logprobs = &lps, .logprobs_n = 1 });
    defer gen.deinit(testing.allocator);
    try testing.expectEqual(abi.Logits.all_rows, T.asked.?);
    try testing.expectEqual(prompt.len - 1, lps.items.len);
}

test "plugin forward: interior prefill chunks of an owns_decode_state model ask for no logits unless prompt logprobs need them" {
    const T = struct {
        var asks: [16]abi.Logits = undefined;
        var rows_seen: [16]u32 = undefined;
        var want_hidden_seen: [16]bool = undefined;
        var count: usize = 0;
        fn forward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            if (count < asks.len) {
                asks[count] = f.logits;
                rows_seen[count] = f.rows;
                want_hidden_seen[count] = f.want_hidden;
                count += 1;
            }
            return llama.table.forward(m, f, out);
        }
        const table: abi.ModelTable = blk: {
            var t = llama.table;
            t.forward = &forward;
            break :blk t;
        };
    };
    const io = std.Io.Threaded.global_single_threaded.io();
    var b: Served = undefined;
    try b.open(.{}, 0x1a59);
    defer b.close();
    b.xfm.plugin.?.table = &T.table;
    const caps = &b.xfm.config.plugin.?.parsed.caps;
    caps.owns_decode_state = true;
    var tok: Tokenizer = undefined;
    var prompt: [1201]u32 = undefined;
    for (&prompt, 0..) |*p, i| p.* = @intCast((i * 7 + 3) % 60);
    try b.xfm.resetCache();
    T.count = 0;
    var gen = try Generator.initWithOptions(io, testing.allocator, &b.xfm, &tok, &prompt, 2, .{ .temperature = 0.0 }, &.{}, .{ .pinned_prefill_chunk = 300 });
    defer gen.deinit(testing.allocator);
    // Chunks: [0..300) (none), [300..600) (none), [600..1200) (last_row, tail-merged), [1200..1201) (last_row), lazy t1 (last_row)
    try testing.expectEqual(@as(usize, 5), T.count);
    try testing.expectEqualSlices(abi.Logits, &.{ .none, .none, .last_row, .last_row, .last_row }, T.asks[0..T.count]);
    try testing.expectEqualSlices(u32, &.{ 300, 300, 600, 1, 1 }, T.rows_seen[0..T.count]);
    try testing.expectEqualSlices(bool, &.{ false, false, false, false, false }, T.want_hidden_seen[0..T.count]);
    try testing.expect(!gen.ctx.no_logits);

    var s_cap: Slot = undefined;
    try s_cap.init(b.layers);
    defer s_cap.deinit();
    var g = ops.Graph.init(testing.allocator, fixture.stream());
    defer g.deinit();
    var cap_arr: Array = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cap_arr);
    s_cap.ctx.no_logits = true;
    s_cap.ctx.capture_hidden = &cap_arr;
    T.count = 0;
    _ = try g.adopt(try b.xfm.forwardWith(&s_cap.ctx, try fixture.tokens(&g, &.{ 7, 8, 9 })));
    try testing.expectEqual(@as(usize, 1), T.count);
    try testing.expectEqual(abi.Logits.last_row, T.asks[0]);
    try testing.expect(T.want_hidden_seen[0]);

    var s_ver: Slot = undefined;
    try s_ver.init(b.layers);
    defer s_ver.deinit();
    s_ver.ctx.no_logits = true;
    s_ver.ctx.spec_verify = true;
    T.count = 0;
    _ = try g.adopt(try b.xfm.forwardWith(&s_ver.ctx, try fixture.tokens(&g, &.{ 7, 8, 9 })));
    try testing.expectEqual(@as(usize, 1), T.count);
    try testing.expectEqual(abi.Logits.all_rows, T.asks[0]);

    caps.owns_decode_state = false;
    var lps: std.ArrayList(LogprobResult) = .empty;
    defer {
        for (lps.items) |lp| testing.allocator.free(lp.top_logprobs);
        lps.deinit(testing.allocator);
    }
    try b.xfm.resetCache();
    T.count = 0;
    var gen_lp = try Generator.initWithOptions(io, testing.allocator, &b.xfm, &tok, &prompt, 2, .{ .temperature = 0.0 }, &.{}, .{ .pinned_prefill_chunk = 300, .prompt_logprobs = &lps, .logprobs_n = 1 });
    defer gen_lp.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 5), T.count);
    try testing.expectEqualSlices(abi.Logits, &.{ .all_rows, .all_rows, .all_rows, .all_rows, .all_rows }, T.asks[0..T.count]);
}

test "plugin forward: a prompt forward hands the plugin the host's prefill counter, a decode step does not" {
    const T = struct {
        var saw_progress = false;
        /// A whole-prompt prefill reports the rows it has forwarded once its last chunk lands.
        fn forward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            saw_progress = f.progress != null;
            if (f.progress) |p| @atomicStore(u64, p, f.rows, .monotonic);
            return llama.table.forward(m, f, out);
        }
        const table: abi.ModelTable = blk: {
            var t = llama.table;
            t.forward = &forward;
            break :blk t;
        };
    };
    var b: Served = undefined;
    try b.open(.{}, 0x9f11);
    defer b.close();
    b.xfm.plugin.?.table = &T.table;
    var s: Slot = undefined;
    try s.init(b.layers);
    defer s.deinit();
    var counter = std.atomic.Value(u64).init(0);
    s.ctx.prefill_progress = &counter;
    var g = ops.Graph.init(testing.allocator, fixture.stream());
    defer g.deinit();
    _ = try g.adopt(try b.xfm.forwardWith(&s.ctx, try fixture.tokens(&g, &.{ 7, 8, 9, 10, 11 })));
    try testing.expect(T.saw_progress);
    try testing.expectEqual(@as(u64, 5), counter.load(.monotonic));
    _ = try g.adopt(try b.xfm.forwardWith(&s.ctx, try fixture.tokens(&g, &.{12})));
    try testing.expect(!T.saw_progress);
}

test "plugin forward: a whole-prompt prefill hands the plugin the engine's span ends and checkpoint positions, and its checkpoint reaches the engine's list" {
    const T = struct {
        var spans: [4]u64 = @splat(0);
        var n_spans: usize = 0;
        var cps: [4]u64 = @splat(0);
        var n_cps: usize = 0;
        var filed: ?abi.Verdict = null;
        fn forward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            n_spans = @min(f.prompt_spans.len, spans.len);
            @memcpy(spans[0..n_spans], f.prompt_spans.slice()[0..n_spans]);
            n_cps = @min(f.ssm_checkpoints.len, cps.len);
            @memcpy(cps[0..n_cps], f.ssm_checkpoints.slice()[0..n_cps]);
            if (n_cps > 0) if (f.cache_ops.?.checkpointOp()) |cp| {
                filed = cp(f.caches.slice()[0], cps[0], .{});
            };
            return llama.table.forward(m, f, out);
        }
        const table: abi.ModelTable = blk: {
            var t = llama.table;
            t.forward = &forward;
            break :blk t;
        };
    };
    const Sink = struct {
        var pos: u64 = 0;
        fn file(_: *anyopaque, p: u64, _: []const abi.LayerState) anyerror!void {
            pos = p;
        }
    };
    var b: Served = undefined;
    try b.open(.{}, 0x5a17);
    defer b.close();
    b.xfm.plugin.?.table = &T.table;
    var s: Slot = undefined;
    try s.init(b.layers);
    defer s.deinit();
    var anchor: u8 = 0;
    const sink: cache_ops.CheckpointSink = .{ .ctx = &anchor, .file = &Sink.file };
    s.ctx.prompt_spans = &.{ 3, 5 };
    s.ctx.ssm_cp_positions = &.{3};
    s.ctx.cp_sink = &sink;
    var g = ops.Graph.init(testing.allocator, fixture.stream());
    defer g.deinit();
    _ = try g.adopt(try b.xfm.forwardWith(&s.ctx, try fixture.tokens(&g, &.{ 7, 8, 9, 10, 11 })));
    try testing.expectEqualSlices(u64, &.{ 3, 5 }, T.spans[0..T.n_spans]);
    try testing.expectEqualSlices(u64, &.{3}, T.cps[0..T.n_cps]);
    try testing.expect(T.filed != null and T.filed.?.isOk());
    try testing.expectEqual(@as(u64, 3), Sink.pos);
    // A decode step carries neither list.
    _ = try g.adopt(try b.xfm.forwardWith(&s.ctx, try fixture.tokens(&g, &.{12})));
    try testing.expectEqual(@as(usize, 0), T.n_spans);
    try testing.expectEqual(@as(usize, 0), T.n_cps);
}

test "plugin forward: a whole-prompt prefill's spans reach the plugin, and its generator keeps neither the plan nor the sink" {
    const T = struct {
        var n_spans: usize = 0;
        var last_span: u64 = 0;
        fn forward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            if (f.rows > 1) {
                n_spans = f.prompt_spans.len;
                if (n_spans > 0) last_span = f.prompt_spans.slice()[n_spans - 1];
            }
            return llama.table.forward(m, f, out);
        }
        const table: abi.ModelTable = blk: {
            var t = llama.table;
            t.forward = &forward;
            break :blk t;
        };
    };
    var b: Served = undefined;
    try b.open(.{}, 0x5a18);
    defer b.close();
    b.xfm.plugin.?.table = &T.table;
    b.xfm.config.plugin.?.parsed.caps.whole_prompt_prefill = true;
    try b.xfm.resetCache();
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), testing.allocator, &b.xfm, &tok, &prompt, 2, .{ .temperature = 0.0 }, &.{}, .{});
    defer gen.deinit(testing.allocator);
    try testing.expect(T.n_spans > 0);
    try testing.expectEqual(@as(u64, prompt.len), T.last_span);
    // The plan and the sink live for the prefill's forward only; the generator's copy of the context outlives them.
    try testing.expectEqual(@as(usize, 0), gen.ctx.prompt_spans.len);
    try testing.expectEqual(@as(usize, 0), gen.ctx.ssm_cp_positions.len);
    try testing.expect(gen.ctx.cp_sink == null);
}

// Bar: a model that folds its prompt tail (`Caps.folds_prompt_tail`) forwards the chunk loop's last chunk and the final
// span as one forward on NAX; without the cap, or off NAX, the final span is a forward of its own.
test "plugin forward: a model that folds its prompt tail forwards the last chunk and the final span as one forward" {
    const T = struct {
        var rows: [8]u32 = @splat(0);
        var n: usize = 0;
        fn forward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            if (n < rows.len) rows[n] = f.rows;
            n += 1;
            return llama.table.forward(m, f, out);
        }
        const table: abi.ModelTable = blk: {
            var t = llama.table;
            t.forward = &forward;
            break :blk t;
        };
    };
    var b: Served = undefined;
    try b.open(.{}, 0x5a19);
    defer b.close();
    b.xfm.plugin.?.table = &T.table;
    var tok: Tokenizer = undefined; // never read by the Generator
    const prompt = [_]u32{ 3, 7, 1, 12, 30, 5 };
    for ([_]bool{ false, true }) |fold| {
        b.xfm.config.plugin.?.parsed.caps.folds_prompt_tail = fold;
        // The engine honours the cap only on NAX (`dispatch.foldsPromptTail`); elsewhere it runs its own span.
        const folds = fold and @import("../transformer.zig").verifyQmmNaxAvailable();
        try testing.expectEqual(folds, b.xfm.foldsPromptTail());
        try b.xfm.resetCache();
        T.n = 0;
        var gen = try Generator.initWithOptions(std.Io.Threaded.global_single_threaded.io(), testing.allocator, &b.xfm, &tok, &prompt, 2, .{ .temperature = 0.0 }, &.{}, .{ .skip_lazy_preforward = true });
        defer gen.deinit(testing.allocator);
        const want: []const u32 = if (folds) &.{prompt.len} else &.{ prompt.len - 1, 1 };
        try testing.expectEqualSlices(u32, want, T.rows[0..T.n]);
    }
}

// Bar: the load tells a model with a ready hook once (`driver.ready`), with its own model pointer; a table built before
// the hook, or without one, is never called.
test "plugin load: the ready hook reaches the model once, and a table without it is skipped" {
    const T = struct {
        var calls: u32 = 0;
        var seen: ?*anyopaque = null;
        fn ready(m: *anyopaque) callconv(.c) void {
            calls += 1;
            seen = m;
        }
        const table: abi.ModelTable = blk: {
            var t = llama.table;
            t.ready = &ready;
            break :blk t;
        };
        const older: abi.ModelTable = blk: {
            var t = table;
            t.size = abi.ModelTable.min_size;
            break :blk t;
        };
    };
    var b: Served = undefined;
    try b.open(.{}, 0x5a1b);
    defer b.close();
    driver.ready(&b.xfm);
    try testing.expectEqual(@as(u32, 0), T.calls);
    b.xfm.plugin.?.table = &T.table;
    driver.ready(&b.xfm);
    try testing.expectEqual(@as(u32, 1), T.calls);
    try testing.expect(T.seen.? == b.xfm.plugin.?.model);
    b.xfm.plugin.?.table = &T.older;
    driver.ready(&b.xfm);
    try testing.expectEqual(@as(u32, 1), T.calls);
}

// Bar: the load asks a model what it holds under its shards (`driver.shedBytes`); a table built before the hook, or
// without one, sheds none.
test "plugin load: the shed hook reports what the model holds under its shards, and a table without it sheds none" {
    const T = struct {
        fn shed(_: *anyopaque) callconv(.c) u64 {
            return 4096;
        }
        const table: abi.ModelTable = blk: {
            var t = llama.table;
            t.shed_bytes = &shed;
            break :blk t;
        };
        const older: abi.ModelTable = blk: {
            var t = table;
            t.size = @offsetOf(abi.ModelTable, "shed_bytes");
            break :blk t;
        };
    };
    var b: Served = undefined;
    try b.open(.{}, 0x5a1c);
    defer b.close();
    try testing.expectEqual(@as(u64, 0), driver.shedBytes(&b.xfm));
    b.xfm.plugin.?.table = &T.table;
    try testing.expectEqual(@as(u64, 4096), driver.shedBytes(&b.xfm));
    b.xfm.plugin.?.table = &T.older;
    try testing.expectEqual(@as(u64, 0), driver.shedBytes(&b.xfm));
}

test "plugin forward: an ablated request hands every forward and draft round its direction, a plain one none, a plugin without the cap refuses" {
    const T = struct {
        var seen: ?struct { rows: c_int, cols: c_int, strength: f32, key: u64, first: f32, dims: usize = 2, depth: u32 = 0, reads: bool = false, sites: u8 = 0, shared: u8 = 0 } = null;
        var calls: u32 = 0;
        fn note(f: *const abi.Forward) void {
            calls += 1;
            const a = f.ablation orelse {
                seen = null;
                return;
            };
            const d: Array = .{ .ctx = a.directions.ctx };
            _ = mlx.mlx_array_eval(d);
            const sh = ops.shape(d);
            seen = .{ .rows = sh[0], .cols = sh[sh.len - 1], .strength = a.strengths.slice()[0], .key = a.keys.slice()[0], .first = mlx.mlx_array_data_float32(d).?[0], .dims = sh.len, .depth = if (a.rows.len > 0) a.rows.slice()[0] else 0, .reads = a.reads.ctx != null, .sites = if (a.sites.len > 0) a.sites.slice()[0] else 0, .shared = if (a.shared.len > 0) a.shared.slice()[0] else 0 };
        }
        fn forward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            note(f);
            return llama.table.forward(m, f, out);
        }
        fn step(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            note(f);
            // `t1` alone, forwarded on the slot's cache: the round commits the one row it appended.
            var o: abi.ForwardOut = .{};
            const v = llama.table.forward(m, f, &o);
            if (o.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = o.logits.ctx });
            if (!v.isOk()) return v;
            out.round = .{ .n = 1, .rows = 1, .position = f.positions.slice()[0] + 1 };
            out.round.tokens[0] = f.tokens.slice()[0];
            return .ok;
        }
        const drafter: abi.NativeDrafter = .{ .step = &step };
        const spec: abi.SpecHooks = .{ .native_drafter = &drafter };
        const table: abi.ModelTable = blk: {
            var t = llama.table;
            t.forward = &forward;
            t.spec = &spec;
            break :blk t;
        };
    };
    var b: Served = undefined;
    try b.open(.{}, 0xab1a);
    defer b.close();
    b.xfm.plugin.?.table = &T.table;
    var s: Slot = undefined;
    try s.init(b.layers);
    defer s.deinit();
    const hidden: usize = @intCast(b.xfm.config.hidden_size);
    const dir = try testing.allocator.alloc(f32, hidden);
    defer testing.allocator.free(dir);
    @memset(dir, 0);
    dir[0] = 1;
    var g = ops.Graph.init(testing.allocator, fixture.stream());
    defer g.deinit();
    s.ctx.ablation = .{ .direction = dir, .strength = 0.5, .key = 0x5eed };
    // The served plugin has not declared `Caps.ablation`: the host refuses rather than run it unablated.
    try testing.expectError(error.PluginForwardUnsupported, b.xfm.forwardWith(&s.ctx, try fixture.tokens(&g, &.{ 7, 8, 9 })));
    try testing.expectEqual(@as(u32, 0), T.calls);
    b.xfm.config.plugin.?.parsed.caps.ablation = true;
    _ = try g.adopt(try b.xfm.forwardWith(&s.ctx, try fixture.tokens(&g, &.{ 7, 8, 9 })));
    const seen = T.seen orelse return error.TestExpectedAblation;
    try testing.expectEqual(@as(c_int, 1), seen.rows);
    try testing.expectEqual(@as(c_int, @intCast(hidden)), seen.cols);
    try testing.expectEqual(@as(f32, 0.5), seen.strength);
    try testing.expectEqual(@as(u64, 0x5eed), seen.key);
    try testing.expectEqual(@as(f32, 1), seen.first);
    try testing.expectEqual(@as(u8, 0), seen.shared);
    try testing.expectEqual(@as(usize, 2), seen.dims);
    try testing.expect(!seen.reads);
    T.seen = null;
    _ = try driver.nativeRound(&b.xfm, &s.ctx, 9, .{ .cap = 4 });
    const round = T.seen orelse return error.TestExpectedAblation;
    try testing.expectEqual(@as(usize, 2), round.dims);
    try testing.expect(!round.reads and round.key == 0x5eed);
    // A layered profile: a `[slots, rows, hidden]` table with its read rows, row count and sites.
    const layered = try testing.allocator.alloc(f32, 2 * hidden);
    defer testing.allocator.free(layered);
    @memset(layered, 0);
    layered[hidden] = 3;
    const unit = try testing.allocator.dupe(f32, layered);
    defer testing.allocator.free(unit);
    unit[hidden] = 1;
    s.ctx.ablation = .{ .direction = layered, .strength = 1, .key = 0x1a7e, .rows = 2, .read = unit, .sites = abi.ablation_site_attn, .prefix = .shared };
    _ = try g.adopt(try b.xfm.forwardWith(&s.ctx, try fixture.tokens(&g, &.{11})));
    const deep = T.seen orelse return error.TestExpectedAblation;
    try testing.expectEqual(@as(usize, 3), deep.dims);
    try testing.expectEqual(@as(u32, 2), deep.depth);
    try testing.expect(deep.reads);
    try testing.expectEqual(abi.ablation_site_attn, deep.sites);
    try testing.expectEqual(@as(u8, 1), deep.shared);
    s.ctx.ablation = null;
    _ = try g.adopt(try b.xfm.forwardWith(&s.ctx, try fixture.tokens(&g, &.{10})));
    try testing.expect(T.seen == null);
}

test "plugin caps: module decode state, readonly sharing, spec rollback, whole-prompt prefill and the prefix cache read the served caps" {
    var b: Served = undefined;
    try b.open(.{}, 0xca95);
    defer b.close();
    const caps = &b.xfm.config.plugin.?.parsed.caps;
    try testing.expect(!b.xfm.ownsModuleDecodeState() and !b.xfm.moduleSpecWiring() and !b.xfm.prefillsWholePrompt());
    try testing.expect(HotPrefixCache.shouldUse(&b.xfm.config, true));
    caps.owns_decode_state = true;
    caps.shared_readonly_state = true;
    caps.spec_rollback = true;
    caps.whole_prompt_prefill = true;
    caps.prefix_cache = false;
    try testing.expect(b.xfm.ownsModuleDecodeState() and b.xfm.sharesModuleReadonlyState() and b.xfm.moduleStateSpecRollback());
    try testing.expect(b.xfm.prefillsWholePrompt() and !HotPrefixCache.shouldUse(&b.xfm.config, true));
}

fn expectLegacy(got: ?model.ModelConfig) !void {
    var c = got orelse return;
    c.deinit(testing.allocator);
    return error.TestExpectedLegacyParse;
}

test {
    _ = @import("served.zig");
    _ = @import("proof_mtp.zig");
    _ = @import("proof_native.zig");
    _ = @import("proof_settle.zig");
    _ = @import("mlx_lm_configs_test.zig");
    _ = @import("media.zig");
    _ = @import("intree.zig");
    _ = plugin_config;
    _ = driver;
}

