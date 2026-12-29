//! Who serves a pack, and the engine's `ModelConfig` for one a plugin serves: the registry's claimant parses the pack
//! into `Parsed` and one adapter builds the generic config the engine reads from it. A served type's pack its plugin
//! declines is refused by name; a pack of another type (an mlx-stream pack) keeps the legacy parse alone.

const std = @import("std");
const abi = @import("../../../abi/plugin.zig");
const abi_quant = @import("../../../abi/quant.zig");
const common = @import("../../../abi/common.zig");
const quant_block = @import("../../../sdk/quant/block.zig");
const sdk_plugin = @import("../../../sdk/plugin.zig");
const registry = @import("../../../plugins/registry.zig");
const served = @import("served.zig");
const model = @import("../../../sdk/config/model.zig");
const log = @import("../../../sdk/util/log.zig");
const env = @import("../../../env.zig");
const json_text = @import("../../../sdk/util/json_text.zig");
const shard_mod = @import("../../../sdk/weights/shard.zig");
const pack_dir_mod = @import("../../../host/registry/pack_dir.zig");
const FsPackDir = pack_dir_mod.FsPackDir;
const intree = @import("intree.zig");
const outside = @import("../../../host/plugins/loader.zig");
const model_settings = @import("../../../host/registry/model_settings.zig");

const ModelConfig = model.ModelConfig;

/// A served pack's plugin and what its parse produced; owned by the `ModelConfig` it rides (`ModelConfig.deinit`).
pub const Binding = struct {
    table: *const abi.ModelTable,
    parsed: abi.Parsed = .{},
    /// An outside plugin's (`host/plugins`): its config is its facts alone (`adapted`) unless its parse asks for the
    /// legacy parse's (`Parsed.engine_config`).
    outside: bool = false,
    /// The bill's shape-free terms, read once where a load binds the table (`readBillTerms`); null on a binding made
    /// without it, which reads the bill at each use.
    bill_terms: ?BillTerms = null,

    /// The bill terms admission reads at every request; none depends on the shape.
    pub const BillTerms = struct {
        /// null from a plugin whose Bill predates them.
        flags: ?abi.BillFlags,
        prices_prompt: bool,
        kv_per_token: u64 = 0,
        fixed_slot_bytes: u64 = 0,
        state_per_token: u64 = 0,
        prefill_attn_keys: ?*const fn (p: *const abi.Parsed, seq: u64) callconv(.c) u64 = null,
    };

    pub fn billTerms(b: *const Binding) BillTerms {
        if (b.bill_terms) |t| return t;
        var bill: abi.Bill = .{};
        b.table.bill(&b.parsed, &.{ .context = abi.stream_room_cell }, &bill);
        return .{
            .flags = bill.billFlags(),
            .prices_prompt = bill.prefill_bytes != null,
            .kv_per_token = bill.kv_per_token,
            .fixed_slot_bytes = bill.fixed_slot_bytes,
            .state_per_token = bill.state_per_token,
            .prefill_attn_keys = bill.prefill_attn_keys,
        };
    }

    /// Called once, after the parse and before any other thread reads the binding.
    pub fn readBillTerms(b: *Binding) void {
        b.bill_terms = b.billTerms();
    }

    pub fn destroy(b: *Binding, a: std.mem.Allocator) void {
        b.table.free_parsed(&b.parsed);
        a.destroy(b);
    }
};

/// The pack's claimant: a loaded outside plugin that wins it over the built-ins, else the registry's when its type is
/// served; null otherwise (two claimants at one rank too).
pub fn claimant(model_type: []const u8, config_json: []const u8, dir: *const abi.PackDir) ?*const abi.ModelTable {
    if (outside.winner(model_type, config_json, dir)) |p| if (p.entry().model) |t| return t;
    return claimantIn(&registry.entries, model_type, config_json, dir);
}

fn claimantIn(list: []const sdk_plugin.Entry, model_type: []const u8, config_json: []const u8, dir: *const abi.PackDir) ?*const abi.ModelTable {
    if (!served.serves(model_type)) return null;
    var ranks: [64]abi.Claim = undefined;
    if (list.len > ranks.len) return null;
    const got = sdk_plugin.claimsOf(list, model_type, config_json, dir, &ranks);
    const i = (common.pick(got) catch return null) orelse return null;
    return list[i].model;
}

/// The plugin's parse of the pack at `model_dir` (`config_json` its config.json), as the generic `ModelConfig` of its
/// facts alone carrying its binding (`adapted`); null when no plugin serves it.
pub fn parseServed(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, config_json: []const u8, per_model: ?[]const u8) !?ModelConfig {
    const b = (try bindServed(io, a, model_dir, config_json, per_model)) orelse return null;
    return adapted(b);
}

/// The generic `ModelConfig` of a binding's facts, owning it: for a type the legacy parse cannot read.
pub fn adapted(b: *Binding) ModelConfig {
    var cfg = modelConfig(&b.parsed);
    applyLayout(&cfg, b.table, &b.parsed);
    applyMedia(&cfg, b.table, &b.parsed);
    cfg.plugin = b;
    return cfg;
}

/// The plugin's claim and parse of the pack at `model_dir` (caller owns the binding); null for a pack of a type no
/// plugin serves, `error.UnsupportedQuantMode`/`error.UnsupportedQuantBits` for an unsupported quantization block, or
/// `error.PluginDeclinedNoLegacy` for a served type's pack its plugin declines.
pub fn bindServed(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, config_json: []const u8, per_model: ?[]const u8) !?*Binding {
    return switch (try resolveCore(io, a, model_dir, config_json, per_model, true)) {
        .bound => |b| b,
        .declined => null,
    };
}

/// `table`'s parse of the pack at `dir` (caller owns the binding), for an engine that serves a pack through one named
/// plugin whatever else claims it (a decision pack's trunk); null when the parse declines it.
pub fn bindTable(io: std.Io, a: std.mem.Allocator, dir: []const u8, table: *const abi.ModelTable) !?*Binding {
    return bindTableWith(io, a, dir, table, "{}");
}

/// `bindTable` over the pack's config.json with `overrides` deep-merged in (`model.mergeConfigJson`).
pub fn bindTableWith(io: std.Io, a: std.mem.Allocator, dir: []const u8, table: *const abi.ModelTable, overrides: []const u8) !?*Binding {
    var fs = try FsPackDir.open(io, dir);
    defer fs.close();
    const pd = fs.packDir();
    const buf = try a.alloc(u8, 1 << 20);
    defer a.free(buf);
    var why: abi.Verdict = .{};
    const raw = pd.readFile("config.json", buf, &why) orelse pd.readFile("params.json", buf, &why) orelse return error.ConfigUnreadable;
    const cfg = try model.mergeConfigJson(a, raw, overrides, "a trunk override");
    defer a.free(cfg);
    var pack = model_settings.settingsForPack(a, io, dir);
    defer pack.deinit(a);
    const settings = try parseSettingsOf(a, pack);
    defer a.free(settings);
    const b = try a.create(Binding);
    b.* = .{ .table = table };
    if (!table.parse(&pd, .of(cfg), .of(settings), null, false, &b.parsed).isOk()) {
        a.destroy(b);
        return null;
    }
    b.readBillTerms();
    return b;
}

/// The `settings_json` a plugin's parse reads, from the pack's model settings it was looked up under:
/// `stream_experts` (the caps of a pack that can stream) and a looped model's `loopcd`. Caller frees.
fn parseSettingsOf(a: std.mem.Allocator, o: model_settings.Override) ![]const u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    defer w.deinit();
    if (o.stream_experts) |st| switch (st) {
        .on => try w.writer.writeAll(",\"stream_experts\":true"),
        .rows => |n| try w.writer.print(",\"stream_experts\":{d}", .{n}),
    };
    if (o.loopcd) |l| try w.writer.print(",\"loopcd\":{s}", .{l});
    const body = w.written();
    if (body.len == 0) return a.dupe(u8, "");
    return std.fmt.allocPrint(a, "{{{s}}}", .{body[1..]});
}

/// The overrides a pack's config.json is served under, deep-merged in order: the pack's per-model
/// `config_overrides` first, then the launch's `--config-overrides`, so the launch flag wins a key both name.
/// Returns `config_json` itself when neither is set; an intermediate is freed, so `a` owns the result.
pub fn mergeOverrides(a: std.mem.Allocator, config_json: []const u8, per_model: ?[]const u8, launch: ?[]const u8) ![]const u8 {
    const layers = [_]struct { ov: ?[]const u8, name: []const u8 }{
        .{ .ov = per_model, .name = "a model's config_overrides in model-settings.json" },
        .{ .ov = launch, .name = "server-wide --config-overrides" },
    };
    var cur = config_json;
    var owned = false;
    for (layers) |l| if (l.ov) |o| {
        const next = try model.mergeConfigJson(a, cur, o, l.name);
        if (owned) a.free(cur);
        cur = next;
        owned = true;
    };
    return cur;
}

/// Who serves a pack: its plugin's binding (caller owns it), or why none does (static text).
pub const Outcome = union(enum) { bound: *Binding, declined: []const u8 };

/// `per_model` is the pack's `config_overrides` document; null when `raw_json` already has it merged
/// (`model.parseConfigWith`), so one load merges the layer ONCE and the fingerprint hashes what was parsed.
pub fn resolve(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, raw_json: []const u8, per_model: ?[]const u8) !Outcome {
    return resolveCore(io, a, model_dir, raw_json, per_model, false);
}

fn resolveCore(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, raw_json: []const u8, per_model: ?[]const u8, strict: bool) !Outcome {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    // The plugin parses what the legacy parse reads: the overrides land in both.
    var pack = model_settings.settingsForPack(a, io, model_dir);
    defer pack.deinit(a);
    const config_json = try mergeOverrides(aa, raw_json, per_model, model.getConfigOverrides());
    const model_type = try sdk_plugin.modelTypeOf(aa, config_json);
    const is_served = served.serves(model_type);
    var fs = FsPackDir.open(io, model_dir) catch null;
    defer if (fs) |*f| f.close();
    const dir = if (fs) |*f| f.packDir() else pack_dir_mod.none;
    const outside_model: ?*const abi.ModelTable = if (outside.winner(model_type, config_json, &dir)) |p| p.entry().model else null;
    if (strict and outside_model == null) {
        var out_quant: [16]*const abi_quant.QuantTable = undefined;
        if (try quant_block.refusal(aa, config_json, outside.quantTables(&out_quant), &quant_block.builtins, &dir)) |r| {
            log.err("[quant] {s}: unsupported quantization '{s}'\n", .{ model_type, r.name });
            return switch (r.kind) {
                .mode => error.UnsupportedQuantMode,
                .bits => error.UnsupportedQuantBits,
            };
        }
    }
    const declined_why: []const u8 = blk: {
        if (!is_served and outside.loaded().len == 0) break :blk "type not served";
        if (fs == null) break :blk "pack dir unreadable";
        const table = outside_model orelse
            claimantIn(&registry.entries, model_type, config_json, &dir) orelse
            break :blk if (is_served) "no single claimant" else "type not served";
        const settings = try parseSettingsOf(aa, pack);
        const b = try a.create(Binding);
        b.* = .{ .table = table, .outside = outside_model != null };
        const v = table.parse(&dir, abi.Str.of(config_json), .of(settings), null, false, &b.parsed);
        if (!v.isOk()) {
            if (settings.len > 0) log.err("[plugin] {s}: refused under its model settings {s}\n", .{ model_type, settings });
            a.destroy(b);
            break :blk v.why.slice();
        }
        if (!ringCoversWindows(table, &b.parsed)) {
            b.destroy(a);
            break :blk "sliding ring narrower than a sliding window";
        }
        // The engine reads an embedding pack's pooling from its folder name, which `parse` never sees: an encoder serves
        // under that config's pooling, a decoder only where its plugin serves the embedding batch.
        if (!b.parsed.caps.embed and !served.servesDecoderEmbedding(model_type) and model.poolingFromDirName(model_dir, model_type) != null) {
            b.destroy(a);
            break :blk "an embedding pack by its folder name";
        }
        b.readBillTerms();
        return .{ .bound = b };
    };
    if (strict and is_served) {
        log.err("[plugin] {s}: {s}; no other path serves it\n", .{ model_type, declined_why });
        return error.PluginDeclinedNoLegacy;
    }
    return .{ .declined = declined_why };
}

/// What discovery reads of a served pack: the stub parse's shell and caps.
pub const Stub = @import("../../../host/engines/mlx.zig").PluginStub;

/// The plugin's stub parse of the pack at `model_dir`; null when no plugin serves it.
pub fn stubOf(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, raw_json: []const u8) ?Stub {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var pack = model_settings.settingsForPack(a, io, model_dir);
    defer pack.deinit(a);
    const config_json = mergeOverrides(arena.allocator(), raw_json, pack.config_overrides, model.getConfigOverrides()) catch return null;
    const model_type = sdk_plugin.modelTypeOf(arena.allocator(), config_json) catch return null;
    if (!served.serves(model_type) and outside.loaded().len == 0) return null;
    var fs = FsPackDir.open(io, model_dir) catch return null;
    defer fs.close();
    const dir = fs.packDir();
    const table = claimant(model_type, config_json, &dir) orelse return null;
    var p: abi.Parsed = .{};
    if (!table.parse(&dir, abi.Str.of(config_json), .{}, null, true, &p).isOk()) return null;
    defer table.free_parsed(&p);
    return .{ .shell = p.shell, .caps = p.caps, .speaks = p.speech.codebooks != 0, .thinking_default = p.chat.thinking_default };
}

fn optF32(v: f32) ?f32 {
    return if (std.math.isNan(v)) null else v;
}

/// The engine's generic config of a parsed pack. Fields the forward alone reads (norm epsilon, rope schedule, tied
/// head, attention scale) stay the plugin's and keep their defaults here; `contextCap` and the SSD namespace read
/// the binding.
pub fn modelConfig(p: *const abi.Parsed) ModelConfig {
    const s = &p.shell;
    var c: ModelConfig = .{
        .model_type = s.model_type.slice(),
        .weight_prefix = if (p.weights.prefix.len > 0) p.weights.prefix.slice() else "model",
        .vocab_size = s.vocab_size,
        .hidden_size = s.hidden_size,
        .intermediate_size = s.intermediate_size,
        .intermediate_size_declared = s.intermediate_size > 0,
        .num_hidden_layers = s.num_hidden_layers,
        .num_attention_heads = s.num_attention_heads,
        .num_key_value_heads = s.num_key_value_heads,
        .head_dim = s.head_dim,
        .max_position_embeddings = std.math.cast(u32, s.max_position_embeddings) orelse std.math.maxInt(u32),
        .num_experts_per_tok = s.num_experts_per_tok,
        .moe_intermediate_size = s.moe_intermediate_size,
        .bos_token_id = if (s.bos >= 0) std.math.cast(u32, s.bos) else null,
        .gen_temperature = optF32(s.gen.temperature),
        .gen_top_p = optF32(s.gen.top_p),
        .gen_min_p = optF32(s.gen.min_p),
        .gen_top_k = if (s.gen.top_k > 0) @intCast(s.gen.top_k) else null,
        .gen_enable_thinking = switch (s.gen.enable_thinking) {
            .unset => null,
            .on => true,
            .off => false,
        },
        // The generic model: every layer full attention, plain norms, no Gemma traits.
        .has_sliding_window = false,
        .norm_has_offset = false,
        .scale_embeddings = p.spec.embed_scale > 0,
        .has_pre_ff_norm = false,
        .has_qk_norm = false,
        .hidden_act = .silu,
        .has_vision = p.caps.images,
        .image_token_id = p.placeholder_ids.image,
        .video_token_id = p.placeholder_ids.video,
        .audio_token_id = p.placeholder_ids.audio,
        // Recurrent layers: the slots get SSM entries, the prefix cache keeps checkpoints.
        .has_hybrid_layers = p.cache.ssm_state.entries > 0,
        .ssm_state_f32 = p.cache.ssm_state.dtype == .f32,
        .pooling_mode = switch (p.embed.pooling) {
            .unset => null,
            .mean => .mean,
            .cls => .cls,
            .last_token => .last_token,
        },
    };
    if (s.quant.bits > 0) {
        c.quant_bits = s.quant.bits;
        if (s.quant.group_size > 0) c.quant_group_size = s.quant.group_size;
        c.quant_mode = switch (s.quant.mode) {
            .none, .affine => .affine,
            .nvfp4 => .nvfp4,
            .mxfp4 => .mxfp4,
            .mxfp8 => .mxfp8,
            .gguf => .gguf,
        };
    }
    for (s.eos[0..@min(s.eos_count, abi.max_eos)]) |e| c.addEosToken(e);
    applySamplingDefaults(&c, p.chat.sampling_defaults);
    return c;
}

/// The family's sampling defaults where the pack's generation_config left a knob null; a wild 1.0/1.0 signature the
/// reference ignores resolves to its temperature (`applyFamilySamplingDefaults`, `applyDsv4ReferenceSampling`).
fn applySamplingDefaults(c: *ModelConfig, d: abi.SamplingDefaults) void {
    if (c.gen_top_k == null and d.top_k >= 0) c.gen_top_k = @intCast(d.top_k);
    if (c.gen_top_p == null) c.gen_top_p = optF32(d.top_p);
    const wild = (c.gen_temperature orelse 0) == 1.0 and (c.gen_top_p orelse 0) == 1.0;
    if (wild) if (optF32(d.wild_temp_override)) |t| {
        c.gen_temperature = t;
    };
}

/// A plugin with its own towers: an encoder loads for any media its caps declare.
pub fn applyMedia(c: *ModelConfig, table: *const abi.ModelTable, p: *const abi.Parsed) void {
    if (table.media == null) return;
    c.plugin_media = true;
    c.has_vision = p.caps.images or p.caps.video or p.caps.audio;
}

/// The plugin's distributed hooks (`ModelTable.dist`), checking struct sizes safely; null when absent.
pub fn tableDist(table: *const abi.ModelTable) ?*const abi.DistHooks {
    if (table.size < @offsetOf(abi.ModelTable, "dist") + @sizeOf(?*const abi.DistHooks)) return null;
    const d = table.dist orelse return null;
    if (d.size < abi.DistHooks.min_size) return null;
    return d;
}

/// Whether the host can keep a tensor group's prompts of this model itself (`HostPrefix`): the caches are its own, and
/// every rank of the group runs the model.
pub fn hostKeepsPrompts(b: *const Binding) bool {
    const caps = b.parsed.caps;
    return b.table.cache.aux == null and tableDist(b.table) != null and caps.prefix_cache and !caps.owns_decode_state and !caps.streamed_weights;
}

/// Whether `config` is served by a plugin that declares `ModelTable.dist` and supports `hosts`-way tensor sharding.
pub fn supportsTensor(config: *const ModelConfig, hosts: u32) bool {
    const b = config.plugin orelse return false;
    const d = tableDist(b.table) orelse return false;
    return d.supportsTensor(&b.parsed, hosts);
}

/// Whether `config` is served by a plugin that declares `ModelTable.dist` and supports `hosts`-way pipeline splitting.
pub fn supportsPipeline(config: *const ModelConfig, hosts: u32) bool {
    const b = config.plugin orelse return false;
    const d = tableDist(b.table) orelse return false;
    return d.supportsPipeline(&b.parsed, hosts);
}

/// The plugin's weight key filter (`WeightHooks.keep_key`), checking struct sizes safely; null when absent.
pub fn tableKeepKey(table: *const abi.ModelTable) @FieldType(abi.WeightHooks, "keep_key") {
    if (table.size < @offsetOf(abi.ModelTable, "weights") + @sizeOf(*const abi.WeightHooks)) return null;
    if (table.weights.size < @offsetOf(abi.WeightHooks, "keep_key") + @sizeOf(@FieldType(abi.WeightHooks, "keep_key"))) return null;
    return table.weights.keep_key;
}

/// Whether `config` is served by a plugin that declares `ModelTable.dist`.
pub fn hasDist(config: *const ModelConfig) bool {
    const b = config.plugin orelse return false;
    return tableDist(b.table) != null;
}

/// Re-parses `config.plugin` under `span` (`abi.LayerSpan`), updating `config` to the rank's local layers
/// (`num_hidden_layers`, `dist_span`, `layer_is_global`, `sliding_window`, `num_kv_shared_layers`) and refreshing
/// the binding's `Parsed` and bill terms. Leaves `config` unchanged on error.
pub fn reparseWithSpan(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, config: *ModelConfig, span: shard_mod.LayerSpan) !void {
    const b = config.plugin orelse return error.NotPluginServed;
    if (span.total != config.num_hidden_layers or span.end > span.total or span.start >= span.end) return error.DistLayerSpanMismatch;
    if (config.full_attention_interval != 0 and span.start % config.full_attention_interval != 0) return error.DistSplitOffInterval;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var fs = FsPackDir.open(io, model_dir) catch return error.ConfigUnreadable;
    defer fs.close();
    const dir = fs.packDir();
    const raw_buf = try arena.allocator().alloc(u8, 1 << 20);
    var why: abi.Verdict = .{};
    const raw = dir.readFile("config.json", raw_buf, &why) orelse return error.ConfigUnreadable;
    const quoted = try json_text.quoteNonFinite(arena.allocator(), raw);
    var pack = model_settings.settingsForPack(a, io, model_dir);
    defer pack.deinit(a);
    const config_json = try mergeOverrides(arena.allocator(), quoted, pack.config_overrides, model.getConfigOverrides());
    const settings = try parseSettingsOf(arena.allocator(), pack);
    const abi_span: abi.LayerSpan = .{ .first = span.start, .count = span.len() };
    var next: abi.Parsed = .{};
    const v = b.table.parse(&dir, abi.Str.of(config_json), .of(settings), &abi_span, false, &next);
    if (!v.isOk()) {
        log.err("[plugin] {s}: span {d}..{d} refused: {s}\n", .{ b.table.name.slice(), span.start, span.end, v.why.slice() });
        return error.DistLayerSpanMismatch;
    }
    errdefer b.table.free_parsed(&next);
    if (next.shell.num_hidden_layers != span.len()) {
        log.err("[plugin] {s}: span {d}..{d} parsed {d} layers, expected {d}\n", .{ b.table.name.slice(), span.start, span.end, next.shell.num_hidden_layers, span.len() });
        return error.DistLayerSpanMismatch;
    }
    if (!ringCoversWindows(b.table, &next)) {
        log.err("[plugin] {s}: sliding ring narrower than a sliding window on span {d}..{d}\n", .{ b.table.name.slice(), span.start, span.end });
        return error.DistLayerSpanMismatch;
    }
    try config.applyLayerSpan(span);
    b.table.free_parsed(&b.parsed);
    b.parsed = next;
    b.bill_terms = null;
    b.readBillTerms();
    if (b.parsed.shell.model_type.len > 0) config.model_type = b.parsed.shell.model_type.slice();
    if (b.parsed.weights.prefix.len > 0) config.weight_prefix = b.parsed.weights.prefix.slice();
    config.has_hybrid_layers = b.parsed.cache.ssm_state.entries > 0;
    config.ssm_state_f32 = b.parsed.cache.ssm_state.dtype == .f32;
    if (b.table.cache.layout != null) {
        config.layer_is_global = @splat(false);
        config.num_kv_shared_layers = 0;
        config.has_sliding_window = false;
        config.has_explicit_layer_types = false;
        config.sliding_window = 0;
        applyLayout(config, b.table, &b.parsed);
    }
}

/// Queries a plugin's `WeightHooks.resident_bytes` under a temporary dry-run parse for `span` so preflight
/// bills rank 0's unsharded tensors (embedding + FP32 LM head) accurately without scaling them by `span / total`.
/// Returns null if the plugin declares no `resident_bytes` hook.
pub fn spannedResidentBytes(
    io: std.Io,
    a: std.mem.Allocator,
    model_dir: []const u8,
    b: *const Binding,
    span: shard_mod.LayerSpan,
    settings_json: []const u8,
    shards: u64,
) !?u64 {
    const f = b.table.weights.resident_bytes orelse return null;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var fs = FsPackDir.open(io, model_dir) catch return error.ConfigUnreadable;
    defer fs.close();
    const dir = fs.packDir();
    const raw_buf = try arena.allocator().alloc(u8, 1 << 20);
    var why: abi.Verdict = .{};
    const raw = dir.readFile("config.json", raw_buf, &why) orelse return error.ConfigUnreadable;
    const quoted = try json_text.quoteNonFinite(arena.allocator(), raw);
    var pack = model_settings.settingsForPack(a, io, model_dir);
    defer pack.deinit(a);
    const config_json = try mergeOverrides(arena.allocator(), quoted, pack.config_overrides, model.getConfigOverrides());
    const parse_settings = try parseSettingsOf(arena.allocator(), pack);
    const abi_span: abi.LayerSpan = .{ .first = span.start, .count = span.len() };
    var spanned: abi.Parsed = .{};
    const pv = b.table.parse(&dir, abi.Str.of(config_json), .of(parse_settings), &abi_span, true, &spanned);
    if (!pv.isOk()) return error.DistLayerSpanMismatch;
    defer b.table.free_parsed(&spanned);
    var out = shards;
    const rv = f(&spanned, .of(model_dir), .of(settings_json), shards, &out);
    if (!rv.isOk()) {
        log.err("[preflight] {s}: {s}\n", .{ b.table.name.slice(), rv.why.slice() });
        return error.ResidentBytesRefused;
    }
    return out;
}

/// The per-layer facts the engine reads off the config (`isGlobalLayer`, the sliding window, KV sharing), from the
/// plugin's cache layout: a model without the hook keeps every layer full attention.
pub fn applyLayout(c: *ModelConfig, table: *const abi.ModelTable, p: *const abi.Parsed) void {
    const layout = table.cache.layout orelse return;
    var buf: [128]abi.LayerCache = undefined;
    const n = layout(p, null, &buf, buf.len);
    var window: u32 = 0;
    for (buf[0..n], 0..) |l, i| {
        if (l.kind == .sliding and (window == 0 or l.window < window)) window = l.window;
        c.layer_is_global[i] = l.kind == .full;
        if (l.kv_source >= 0) c.num_kv_shared_layers += 1;
    }
    if (window == 0) return;
    c.has_sliding_window = true;
    c.has_explicit_layer_types = true;
    c.sliding_window = window;
}

/// A declared `CacheFacts.sliding_ring` keeps at least the widest sliding window: a narrower ring drops keys the
/// layer still reads.
fn ringCoversWindows(table: *const abi.ModelTable, p: *const abi.Parsed) bool {
    if (p.cache.sliding_ring == 0) return true;
    const layout = table.cache.layout orelse return true;
    var buf: [128]abi.LayerCache = undefined;
    const n = layout(p, null, &buf, buf.len);
    for (buf[0..n]) |l| if (l.kind == .sliding and l.window > p.cache.sliding_ring) return false;
    return true;
}

// ── tests ──

const testing = std.testing;
const fixture = @import("../../../sdk/testing/fixture.zig");

test "plugin parse settings: the pack's stream_experts and loopcd, as the plugin reads them" {
    const a = testing.allocator;
    for ([_]struct { o: model_settings.Override, want: []const u8 }{
        .{ .o = .{}, .want = "" },
        .{ .o = .{ .stream_experts = .on }, .want = "{\"stream_experts\":true}" },
        .{ .o = .{ .stream_experts = .{ .rows = 32 } }, .want = "{\"stream_experts\":32}" },
        .{ .o = .{ .loopcd = "\"hidden\"" }, .want = "{\"loopcd\":\"hidden\"}" },
        .{ .o = .{ .stream_experts = .on, .loopcd = "{\"mode\":\"logits\"}" }, .want = "{\"stream_experts\":true,\"loopcd\":{\"mode\":\"logits\"}}" },
    }) |k| {
        const got = try parseSettingsOf(a, k.o);
        defer a.free(got);
        try testing.expectEqualStrings(k.want, got);
    }
}

test "plugin claimant: a served type goes to its one claimant; an unserved type or two claimants to legacy" {
    const T = struct {
        fn mk(comptime name: []const u8, comptime types: []const []const u8) abi.ModelTable {
            return .{ .name = .of(name), .claims = sdk_plugin.claimsByType(types), .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = undefined, .weights = undefined };
        }
    };
    const a = comptime T.mk("a", &.{"llama"});
    const twin = comptime T.mk("twin", &.{"llama"});
    const other = comptime T.mk("other", &.{"not_served"});
    const mem: fixture.MemDir = .{ .files = &.{} };
    const dir = mem.packDir();
    const one = [_]sdk_plugin.Entry{ .{ .plugin = .{ .name = "a", .kind = .model }, .model = &a }, .{ .plugin = .{ .name = "other", .kind = .model }, .model = &other } };
    try testing.expectEqual(@as(?*const abi.ModelTable, &a), claimantIn(&one, "llama", "{}", &dir));
    try testing.expectEqual(@as(?*const abi.ModelTable, null), claimantIn(&one, "not_served", "{}", &dir));
    const two = [_]sdk_plugin.Entry{ .{ .plugin = .{ .name = "a", .kind = .model }, .model = &a }, .{ .plugin = .{ .name = "twin", .kind = .model }, .model = &twin } };
    try testing.expectEqual(@as(?*const abi.ModelTable, null), claimantIn(&two, "llama", "{}", &dir));
}

test "plugin claimant: every type a registered model plugin claims is served" {
    // An arch hint inside a qwen3_asr pack, never a pack's root type.
    const hints = [_][]const u8{"qwen3_forced_aligner"};
    var missing: usize = 0;
    for (registry.entries) |e| if (e.plugin.kind == .model) for (e.plugin.claims) |t| if (!served.serves(t)) {
        if (for (hints) |h| (if (std.mem.eql(u8, h, t)) break true) else false) continue;
        std.debug.print("{s} claims {s}, missing from served.types\n", .{ e.plugin.name, t });
        missing += 1;
    };
    try testing.expectEqual(0, missing);
}

test "plugin config: the cache layout sets the sliding window, the global layers and KV sharing; embed_scale the scaling" {
    const T = struct {
        fn layout(_: *const abi.Parsed, _: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
            const ls = [_]abi.LayerCache{ .{ .kind = .sliding, .window = 512 }, .{ .kind = .full }, .{ .kind = .sliding, .window = 512, .kv_source = 0 }, .{ .kind = .full, .kv_source = 1 } };
            const n = @min(cap, ls.len);
            @memcpy(out[0..n], ls[0..n]);
            return n;
        }
    };
    const t: abi.ModelTable = .{ .name = .of("t"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = &.{ .layout = &T.layout }, .weights = undefined };
    const p: abi.Parsed = .{ .shell = .{ .num_hidden_layers = 4, .hidden_size = 64 }, .spec = .{ .embed_scale = 8 } };
    var c = modelConfig(&p);
    applyLayout(&c, &t, &p);
    try testing.expect(c.has_sliding_window and c.scale_embeddings);
    try testing.expectEqual(@as(u32, 512), c.sliding_window);
    try testing.expectEqual(@as(u32, 2), c.num_kv_shared_layers);
    for ([_]bool{ false, true, false, true }, 0..) |g, i| try testing.expectEqual(g, c.isGlobalLayer(@intCast(i)));
    var plain = modelConfig(&.{});
    applyLayout(&plain, &t, &.{ .shell = .{ .num_hidden_layers = 0 } });
    try testing.expect(!plain.scale_embeddings);
}

test "plugin config: a sliding ring must hold every sliding layer's window" {
    const T = struct {
        fn layout(_: *const abi.Parsed, _: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
            const ls = [_]abi.LayerCache{ .{ .kind = .sliding, .window = 512 }, .{ .kind = .full }, .{ .kind = .sliding, .window = 1024 } };
            const n = @min(cap, ls.len);
            @memcpy(out[0..n], ls[0..n]);
            return n;
        }
    };
    const t: abi.ModelTable = .{ .name = .of("t"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = &.{ .layout = &T.layout }, .weights = undefined };
    for ([_]struct { ring: u32, ok: bool }{ .{ .ring = 0, .ok = true }, .{ .ring = 1024, .ok = true }, .{ .ring = 3072, .ok = true }, .{ .ring = 1023, .ok = false }, .{ .ring = 512, .ok = false } }) |c| {
        const p: abi.Parsed = .{ .shell = .{ .num_hidden_layers = 3 }, .cache = .{ .sliding_ring = c.ring } };
        try testing.expectEqual(c.ok, ringCoversWindows(&t, &p));
    }
}

test "plugin config: a served model's facts layer on the legacy config; an unset fact keeps the legacy arm" {
    const t: abi.ModelTable = .{ .name = .of("t"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = &.{}, .weights = undefined };
    var b: Binding = .{ .table = &t };
    // A legacy dense qwen3_5 config: its arm answers while the plugin states nothing.
    var c: ModelConfig = .{ .model_type = "qwen3_5", .legacy = .{ .caps = .{ .long_ctx = true } } };
    c.plugin = &b;
    try testing.expect(c.rowExactArch() and !c.isMoe() and !c.longCtxGated());
    // A generic legacy config: the facts answer.
    c.model_type = "llama";
    try testing.expect(!c.rowExactArch());
    try testing.expectEqual(@as(u32, 0), c.mtpDepth(0));
    b.parsed.caps = .{ .moe = true, .long_ctx = true, .exact_drafted = true };
    b.parsed.spec = .{ .mtp_default_depth = 3 };
    b.parsed.chat = .{ .thinking_default = .on_with_tools };
    try testing.expect(c.isMoe() and c.longCtxGated() and c.rowExactArch());
    try testing.expectEqual(@as(u32, 3), c.mtpDepth(0));
    try testing.expectEqual(@as(u32, 5), c.mtpDepth(5));
    try testing.expect(c.defaultEnableThinking(true) and !c.defaultEnableThinking(false));
    c.gen_enable_thinking = false;
    try testing.expect(!c.defaultEnableThinking(true));
    // Unbound, the legacy parse's caps answer.
    c.plugin = null;
    try testing.expect(c.longCtxGated() and !c.isMoe());
}

test "plugin config: sampling defaults fill the knobs the pack left null; a wild signature takes the reference temperature" {
    var p: abi.Parsed = .{ .shell = .{ .model_type = .of("qwen3") }, .chat = .{ .sampling_defaults = .{ .top_k = 64, .top_p = 0.95 } } };
    const c = modelConfig(&p);
    try testing.expectEqual(@as(?u32, 64), c.gen_top_k);
    try testing.expectEqual(@as(?f32, 0.95), c.gen_top_p);
    p.shell.gen = .{ .top_p = 0.8 };
    try testing.expectEqual(@as(?f32, 0.8), modelConfig(&p).gen_top_p);
    // No family facts: nothing is filled, whatever the display type says.
    try testing.expectEqual(@as(?u32, null), modelConfig(&.{ .shell = .{ .model_type = .of("qwen3") } }).gen_top_k);
    var wild: abi.Parsed = .{ .shell = .{ .gen = .{ .temperature = 1.0, .top_p = 1.0 } }, .chat = .{ .sampling_defaults = .{ .wild_temp_override = 0.6 } } };
    try testing.expectEqual(@as(?f32, 0.6), modelConfig(&wild).gen_temperature);
    wild.shell.gen.temperature = 0.7;
    try testing.expectEqual(@as(?f32, 0.7), modelConfig(&wild).gen_temperature);
}

/// An outside MODEL plugin (`toy.dylib`) that claims glm5_next, bailing_hybrid and a type the legacy parse cannot
/// read; its parse leaves its own facts (hidden 7, moe) so a test sees which config the engine got, and asks for the
/// engine's config (`Parsed.engine_config`) as `engine_config` says.
const ToyOutside = struct {
    var freed: u32 = 0;
    var engine_config = false;
    /// Its caps: `streamed_weights`, and `served_context` (a plugin built before it declares none).
    var streams = false;
    var reports = false;
    fn parse(_: *const abi.PackDir, _: abi.Str, _: abi.Str, _: ?*const abi.LayerSpan, _: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
        out.* = .{ .shell = .{ .model_type = .of("toy"), .hidden_size = 7, .num_hidden_layers = 2 }, .caps = .{ .moe = true, .streamed_weights = streams, .served_context = reports }, .engine_config = engine_config };
        return .ok;
    }
    fn freeParsed(_: *abi.Parsed) callconv(.c) void {
        freed += 1;
    }
    /// Every term the engine's: a load reads the bill where it binds the table.
    fn bill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
        out.* = .{};
    }
    const cache: abi.CacheHooks = .{};
    const table: abi.ModelTable = .{ .name = .of("toy_outside"), .claims = sdk_plugin.claimsByType(&.{ "glm5_next", "bailing_hybrid", "toy_outside_arch" }), .parse = &parse, .free_parsed = &freeParsed, .bill = &bill, .load = undefined, .unload = undefined, .forward = undefined, .cache = &cache, .weights = undefined };
    const manifest: @import("../../../abi/dylib.zig").Manifest = .{ .name = .of("toy_outside"), .kind = .model, .mlx = .of(""), .table = &table, .fixture = undefined, .fixture_free = undefined };
    /// The same plugin with media hooks (`with_media`).
    const media: abi.MediaHooks = .{ .tower = undefined, .prepare = undefined };
    const table_media: abi.ModelTable = blk: {
        var t = table;
        t.media = &media;
        break :blk t;
    };
    const manifest_media: @import("../../../abi/dylib.zig").Manifest = .{ .name = .of("toy_outside"), .kind = .model, .mlx = .of(""), .table = &table_media, .fixture = undefined, .fixture_free = undefined };
    var with_media = false;

    /// `model.parseConfig` of a pack whose config.json is `json`, with this plugin the process's one outside plugin
    /// and its parse asking for the engine's config when `ask`.
    fn parseConfig(json: []const u8, ask: bool) !ModelConfig {
        const io = testing.io;
        const st = outside.process.get();
        const saved = st.*;
        defer st.* = saved;
        const plugin: outside.Plugin = .{ .path = "toy.dylib", .manifest = if (with_media) &manifest_media else &manifest, .sha256 = @splat('0') };
        var plugins: [1]outside.Plugin = undefined;
        var entries: [1]sdk_plugin.Entry = undefined;
        st.* = .{ .set = .{ .plugins = .initBuffer(&plugins), .entries = .initBuffer(&entries) } };
        st.set.plugins.appendAssumeCapacity(plugin);
        st.set.entries.appendAssumeCapacity(plugin.entry());
        engine_config = ask;
        defer engine_config = false;
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = json });
        var path: [std.fs.max_path_bytes]u8 = undefined;
        const n = try tmp.dir.realPath(io, &path);
        return model.parseConfig(io, testing.allocator, path[0..n]);
    }

    /// The config carries this plugin's binding, marked outside, with its parse.
    fn expectBound(c: *const ModelConfig) !void {
        const b = c.plugin orelse return error.TestNotBound;
        try testing.expect(b.outside);
        try testing.expectEqual(@as(*const abi.ModelTable, &table), b.table);
        try testing.expectEqual(@as(u32, 7), b.parsed.shell.hidden_size);
        try testing.expect(b.parsed.caps.moe);
    }

    /// The config is this plugin's facts alone (`adapted`), not the engine's parse.
    fn expectAdapted(c: *const ModelConfig) !void {
        try expectBound(c);
        try testing.expectEqualStrings("toy", c.model_type);
        try testing.expectEqual(@as(u32, 7), c.hidden_size);
        try testing.expectEqual(@as(u32, 2), c.num_hidden_layers);
        try testing.expect(!c.expert_bank);
    }
};

test "plugin config: a plugin that streams its weights binds whether or not it reports its context" {
    ToyOutside.streams = true;
    defer ToyOutside.streams = false;
    defer ToyOutside.reports = false;
    for ([_]bool{ false, true }) |reports| {
        ToyOutside.reports = reports;
        var c = try ToyOutside.parseConfig("{\"model_type\":\"toy_outside_arch\"}", false);
        defer c.deinit(testing.allocator);
        try testing.expect(c.plugin.?.parsed.caps.streamed_weights);
        try testing.expectEqual(reports, c.plugin.?.parsed.caps.served_context);
    }
}

/// The GLM streaming pack: the mlx-community release's config.json beside a turboexl3 `expert_streaming` bank.
fn glmStreamingJson() ![]u8 {
    const base = @embedFile("../../../fixtures/model-configs/glm5_next-mlx-community-4bit.json");
    const bank = "{\"expert_streaming\":{\"family\":\"turboexl3\",\"manifest\":\"expert-manifest-v2.json\"},";
    return std.mem.concat(testing.allocator, u8, &.{ bank, std.mem.trimStart(u8, base, " \n{") });
}

const ling_stream_json = @embedFile("../../../fixtures/model-configs/bailing_hybrid-ling-3.1-flash-exl3-2.60bpw.json");

// A plain MLX pack its in-tree plugin parses: root max_position_embeddings 131072.
const ling_tiny_json = @embedFile("../../../fixtures/model-configs/bailing_hybrid-ling-3.0-tiny-4bit.json");

// Bar: an outside model plugin that asks for the engine's config (`Parsed.engine_config`) over a type the engine
// parses gets the engine's own config with its binding attached, as an in-tree plugin does: the GLM streaming pack's
// expert_bank (the trunk renames) and every family field the engine's bills read. Without the ask, or over a type the
// engine cannot parse, it gets the plugin's facts alone, as before.
test "outside model plugin keeps the engine's config: glm5_next streaming pack, asked" {
    const json = try glmStreamingJson();
    defer testing.allocator.free(json);
    const freed = ToyOutside.freed;
    {
        var c = try ToyOutside.parseConfig(json, true);
        defer c.deinit(testing.allocator);
        try ToyOutside.expectBound(&c);
        try testing.expect(c.isGlm5() and c.expert_bank and !c.has_vision);
        try testing.expectEqual(@as(u32, 4096), c.hidden_size);
        try testing.expectEqual(@as(u32, 45), c.num_hidden_layers);
        try testing.expectEqual(@as(u32, 512), c.dsa_kv_lora_rank);
        try testing.expectEqual(@as(u32, 2048), c.dsa_index_topk);
        try testing.expectEqual(@as(u32, 4), c.dsa_index_kpool);
        try testing.expectEqual(@as(u32, 64), c.linear_num_key_heads);
        try testing.expect(c.kvBytesPerToken() > 0 and c.ssmCheckpointBytes() > 0);
    }
    // The config's deinit frees the binding once.
    try testing.expectEqual(freed + 1, ToyOutside.freed);
}

test "outside model plugin keeps the engine's config: bailing_hybrid streaming pack, asked" {
    var c = try ToyOutside.parseConfig(ling_stream_json, true);
    defer c.deinit(testing.allocator);
    try ToyOutside.expectBound(&c);
    try testing.expectEqualStrings("bailing_hybrid", c.model_type);
    try testing.expectEqual(@as(u32, 4096), c.hidden_size);
    try testing.expectEqual(@as(u32, 72), c.num_hidden_layers);
    try testing.expectEqual(@as(u32, 8), c.full_attention_interval);
    try testing.expectEqual(@as(u32, 64), c.linear_num_key_heads);
    try testing.expectEqual(@as(u32, 512), c.mla_kv_lora_rank);
    try testing.expect(c.isMla() and c.kda_vector_gate);
    try testing.expect(c.kvBytesPerToken() > 0 and c.ssmCheckpointBytes() > 0);
}

test "outside model plugin keeps the engine's config: unasked, an engine-parsed type stays the plugin's facts" {
    const json = try glmStreamingJson();
    defer testing.allocator.free(json);
    for ([_][]const u8{ json, ling_stream_json }) |j| {
        var c = try ToyOutside.parseConfig(j, false);
        defer c.deinit(testing.allocator);
        try ToyOutside.expectAdapted(&c);
    }
}

test "outside model plugin keeps the engine's config: asked, a type the engine cannot parse is the plugin's facts" {
    var c = try ToyOutside.parseConfig("{\"model_type\":\"toy_outside_arch\",\"hidden_size\":4096,\"num_hidden_layers\":45}", true);
    defer c.deinit(testing.allocator);
    try ToyOutside.expectAdapted(&c);
}

// Bar: an outside plugin's media hooks run where an in-tree plugin's do (`plugin_media`), whether its config is its
// facts alone or the engine's parse it asked for; one without media hooks gets no media path.
test "outside model plugin with media hooks takes the in-tree media path, asked or not" {
    ToyOutside.with_media = true;
    defer ToyOutside.with_media = false;
    for ([_]struct { []const u8, bool }{ .{ "{\"model_type\":\"toy_outside_arch\"}", false }, .{ ling_stream_json, true } }) |case| {
        var c = try ToyOutside.parseConfig(case[0], case[1]);
        defer c.deinit(testing.allocator);
        try testing.expect(c.plugin.?.outside);
        try testing.expectEqual(@as(?*const abi.MediaHooks, &ToyOutside.media), c.plugin.?.table.media);
        try testing.expect(c.plugin_media);
    }
    ToyOutside.with_media = false;
    var plain = try ToyOutside.parseConfig("{\"model_type\":\"toy_outside_arch\"}", false);
    defer plain.deinit(testing.allocator);
    try testing.expect(!plain.plugin_media);
}

test "plugin config: the recipe the row advertises comes from the plugin's facts" {
    const t: abi.ModelTable = .{ .name = .of("t"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = &.{}, .weights = undefined };
    var b: Binding = .{ .table = &t };
    var c: ModelConfig = .{ .model_type = "qwen4_exp" };
    c.plugin = &b;
    // No facts yet (a plugin built before the field, or one that offers nothing): no recipe.
    try testing.expect(c.scalingRecipe() == null);
    b.parsed.scaling = .{ .overrides = .of("{\"a\":1}"), .window = 1_048_576 };
    try testing.expectEqual(@as(u32, 1_048_576), c.scalingRecipe().?.window);
    // A document without a window is not a recipe either, and an unbound config never has one.
    b.parsed.scaling = .{ .overrides = .of("{}"), .window = 0 };
    try testing.expect(c.scalingRecipe() == null);
    c.plugin = null;
    try testing.expect(c.scalingRecipe() == null);
}

/// The integer at `path` in `json`; a failure names a missing field or another type.
fn jsonInt(a: std.mem.Allocator, json: []const u8, path: []const []const u8) !i64 {
    var doc = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer doc.deinit();
    var v: std.json.Value = doc.value;
    for (path) |k| {
        if (v != .object) return error.TestUnexpectedResult;
        v = v.object.get(k) orelse return error.TestUnexpectedResult;
    }
    if (v != .integer) return error.TestUnexpectedResult;
    return v.integer;
}

test "plugin config: a pack's config_overrides merge under the launch's --config-overrides" {
    const t = testing.allocator;
    const base = "{\"model_type\":\"qwen4_exp\",\"text_config\":{\"max_position_embeddings\":262144}}";
    const per_model = "{\"text_config\":{\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4},\"max_position_embeddings\":1048576}}";
    const launch = "{\"text_config\":{\"max_position_embeddings\":524288}}";

    // Neither layer: the pack's own bytes, untouched.
    try testing.expectEqualStrings(base, try mergeOverrides(t, base, null, null));
    // The pack's layer alone: its rope and window land beside the siblings it did not name.
    const one = try mergeOverrides(t, base, per_model, null);
    defer t.free(one);
    try testing.expectEqual(@as(i64, 1048576), try jsonInt(t, one, &.{ "text_config", "max_position_embeddings" }));
    try testing.expectEqual(@as(i64, 4), try jsonInt(t, one, &.{ "text_config", "rope_parameters", "factor" }));
    // Both layers: the launch flag wins the key they share, the pack keeps the one it names alone.
    const both = try mergeOverrides(t, base, per_model, launch);
    defer t.free(both);
    try testing.expectEqual(@as(i64, 524288), try jsonInt(t, both, &.{ "text_config", "max_position_embeddings" }));
    try testing.expectEqual(@as(i64, 4), try jsonInt(t, both, &.{ "text_config", "rope_parameters", "factor" }));
}

test "plugin config: a pack's config_overrides reach the config its parse reads" {
    const t = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    try tmp.dir.createDirPath(io, "pack");
    // A pack the registry really serves, at its released window (131072).
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/config.json", .data = ling_tiny_json });
    try tmp.dir.createDirPath(io, ".mlx-serve");

    const pack_dir = try std.fmt.allocPrint(t, "{s}/pack", .{root});
    defer t.free(pack_dir);
    const ov = "{\"max_position_embeddings\":1048576,\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4}}";
    const file = try std.fmt.allocPrint(t, "{{\"{s}\":{{\"config_overrides\":{s}}}}}", .{ pack_dir, ov });
    defer t.free(file);
    try tmp.dir.writeFile(io, .{ .sub_path = ".mlx-serve/model-settings.json", .data = file });

    const home = try t.dupeSentinel(u8, root, 0);
    defer t.free(home);
    const prev = if (env.get(.HOME)) |h| try t.dupeSentinel(u8, std.mem.span(h), 0) else null;
    defer if (prev) |p| {
        env.set(.HOME, p);
        t.free(p);
    } else env.unset(.HOME);
    env.set(.HOME, home);

    // The load's own parse, not a hand-built merge: the merged window is what the engine reads, and the document
    // rides on the config so the SSD root hashes what this load used.
    var cfg = try model.parseConfig(io, t, pack_dir);
    defer cfg.deinit(t);
    try testing.expectEqual(@as(u32, 1048576), cfg.max_position_embeddings);
    const applied = cfg.config_overrides_applied orelse return error.TestExpectedStampedDocument;
    try testing.expectEqualStrings(ov, applied);

    // The plugin's own parse gets the same document: `resolve` merges what it is handed, and `parseConfigWith`
    // hands it null because its bytes already carry the layer. One merge per load, one rope.
    switch (try resolve(io, t, pack_dir, ling_tiny_json, ov)) {
        .bound => |b| {
            defer b.destroy(t);
            try testing.expectEqual(@as(u32, 1_048_576), b.parsed.shell.max_position_embeddings);
        },
        .declined => return error.TestExpectedBound,
    }

    // With nothing set for the pack, its own config stands and nothing is stamped.
    try tmp.dir.writeFile(io, .{ .sub_path = ".mlx-serve/model-settings.json", .data = "{\"/other\":{\"ctx_size\":1}}" });
    var bare = try model.parseConfig(io, t, pack_dir);
    defer bare.deinit(t);
    try testing.expectEqual(@as(u32, 131072), bare.max_position_embeddings);
    try testing.expectEqual(@as(?[]const u8, null), bare.config_overrides_applied);
}

test "plugin config: tableDist and hasDist check table.size and dist.size safely" {
    const Fake = struct {
        fn plan(_: *const abi.Parsed, _: u32, _: [*]abi.LayerSpan, _: u32) callconv(.c) u32 {
            return 0;
        }
        fn serve(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
            return .ok;
        }
    };
    var hooks: abi.DistHooks = .{ .plan = &Fake.plan, .serve = &Fake.serve };
    var table: abi.ModelTable = .{
        .name = .of("toy_dist"),
        .claims = undefined,
        .parse = undefined,
        .free_parsed = undefined,
        .bill = undefined,
        .load = undefined,
        .unload = undefined,
        .forward = undefined,
        .cache = &.{},
        .weights = &.{},
        .dist = &hooks,
    };
    var binding: Binding = .{ .table = &table };
    var cfg: ModelConfig = .{ .plugin = &binding };
    try testing.expect(tableDist(&table) == &hooks);
    try testing.expect(hasDist(&cfg));

    // Short DistHooks struct is rejected safely.
    hooks.size = @sizeOf(u32);
    try testing.expect(tableDist(&table) == null);
    try testing.expect(!hasDist(&cfg));
    hooks.size = @sizeOf(abi.DistHooks);

    // Short ModelTable predating `dist` is rejected without reading past its end.
    table.size = @offsetOf(abi.ModelTable, "dist");
    try testing.expect(tableDist(&table) == null);
    try testing.expect(!hasDist(&cfg));

    // Null dist or unbound config returns false.
    table.size = @sizeOf(abi.ModelTable);
    table.dist = null;
    try testing.expect(!hasDist(&cfg));
    cfg.plugin = null;
    try testing.expect(!hasDist(&cfg));
}

test "plugin config: reparseWithSpan updates local layer count and global-indexed sliding/full layout" {
    const io = testing.io;
    const a = testing.allocator;
    const SpanFake = struct {
        const Priv = struct { first: u32, count: u32 };
        var frees: u32 = 0;
        fn parse(_: *const abi.PackDir, _: abi.Str, _: abi.Str, span: ?*const abi.LayerSpan, _: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
            const first: u32 = if (span) |s| s.first else 0;
            const count: u32 = if (span) |s| s.count else 16;
            if (count == 0 or first + count > 16) return abi.Verdict.refuse(.failed, "bad span");
            const priv = std.heap.c_allocator.create(Priv) catch return abi.Verdict.refuse(.failed, "oom");
            priv.* = .{ .first = first, .count = count };
            out.* = .{
                .shell = .{ .model_type = .of("toy_dist"), .hidden_size = 64, .num_hidden_layers = count },
                .cache = .{ .sliding_ring = 512 },
                .private = priv,
            };
            return .ok;
        }
        fn freeParsed(p: *abi.Parsed) callconv(.c) void {
            if (p.private) |ptr| {
                std.heap.c_allocator.destroy(@as(*Priv, @ptrCast(@alignCast(ptr))));
                p.private = null;
                frees += 1;
            }
        }
        fn bill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
            out.* = .{};
        }
        fn layout(p: *const abi.Parsed, _: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
            const priv: *const Priv = @ptrCast(@alignCast(p.private.?));
            const n = @min(priv.count, cap);
            // Global layers 3, 7, 11, 15 are full; all others sliding-512.
            for (0..n) |i| {
                const g = priv.first + @as(u32, @intCast(i));
                out[i] = if ((g + 1) % 4 == 0) .{ .kind = .full } else .{ .kind = .sliding, .window = 512 };
            }
            return n;
        }
        const cache: abi.CacheHooks = .{ .layout = &layout };
        const weights: abi.WeightHooks = .{};
        const table: abi.ModelTable = .{
            .name = .of("toy_span"),
            .claims = undefined,
            .parse = &parse,
            .free_parsed = &freeParsed,
            .bill = &bill,
            .load = undefined,
            .unload = undefined,
            .forward = undefined,
            .cache = &cache,
            .weights = &weights,
        };
    };

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"toy_dist\"}" });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    const freed_before = SpanFake.frees;
    const b = try a.create(Binding);
    b.* = .{ .table = &SpanFake.table };
    var fs = try FsPackDir.open(io, dir);
    defer fs.close();
    const pd = fs.packDir();
    try testing.expect(SpanFake.table.parse(&pd, .of("{}"), .{}, null, false, &b.parsed).isOk());
    b.readBillTerms();
    var cfg = adapted(b);
    defer cfg.deinit(a);
    try testing.expectEqual(@as(u32, 16), cfg.num_hidden_layers);

    // Invalid span leaves original config intact.
    try testing.expectError(error.DistLayerSpanMismatch, reparseWithSpan(io, a, dir, &cfg, .{ .start = 0, .end = 17, .total = 17 }));
    try testing.expectEqual(@as(u32, 16), cfg.num_hidden_layers);
    try testing.expect(cfg.dist_span == null);

    // Unaligned span [5..11) maps global layers 5..10 -> local 0..5, with global layer 7 landing at local index 2.
    try reparseWithSpan(io, a, dir, &cfg, .{ .start = 5, .end = 11, .total = 16 });
    try testing.expectEqual(freed_before + 1, SpanFake.frees);
    try testing.expectEqual(@as(u32, 6), cfg.num_hidden_layers);
    try testing.expectEqual(@as(u32, 6), cfg.plugin.?.parsed.shell.num_hidden_layers);
    try testing.expectEqual(@as(u32, 5), cfg.dist_span.?.start);
    try testing.expectEqual(@as(u32, 11), cfg.dist_span.?.end);
    try testing.expect(cfg.has_sliding_window and cfg.sliding_window == 512);
    for ([_]bool{ false, false, true, false, false, false }, 0..) |want, i| {
        try testing.expectEqual(want, cfg.isGlobalLayer(@intCast(i)));
    }
}

test "spannedResidentBytes bills rank-0 unsharded embed and FP32 head accurately instead of scaling by layer share" {
    const a = testing.allocator;
    const io = testing.io;
    const GiB: u64 = 1 << 30;
    const embed_head_disk: u64 = 12 * GiB;
    const head_extra: u64 = 4 * GiB;

    const BillFake = struct {
        const SpanInfo = struct { first: u32, count: u32, total: u32 };
        fn parse(_: *const abi.PackDir, _: abi.Str, _: abi.Str, span: ?*const abi.LayerSpan, _: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
            const total: u32 = 64;
            const first: u32 = if (span) |sp| sp.first else 0;
            const count: u32 = if (span) |sp| sp.count else total;
            if (count == 0 or first + count > total) return abi.Verdict.refuse(.unsupported, "bad span");
            const st = std.heap.c_allocator.create(SpanInfo) catch return abi.Verdict.refuse(.failed, "oom");
            st.* = .{ .first = first, .count = count, .total = total };
            out.* = .{ .private = st, .shell = .{ .model_type = .of("bill_dist"), .num_hidden_layers = count } };
            return .ok;
        }
        fn freeParsed(p: *abi.Parsed) callconv(.c) void {
            if (p.private) |ptr| {
                std.heap.c_allocator.destroy(@as(*SpanInfo, @ptrCast(@alignCast(ptr))));
                p.private = null;
            }
        }
        fn residentBytes(p: *const abi.Parsed, _: abi.Str, _: abi.Str, shards: u64, out: *u64) callconv(.c) abi.Verdict {
            const st: *const SpanInfo = @ptrCast(@alignCast(p.private.?));
            const layers_disk = shards - embed_head_disk;
            const local_layers = layers_disk * st.count / st.total;
            out.* = if (st.first == 0) local_layers + embed_head_disk + head_extra else local_layers;
            return .ok;
        }
        const cache: abi.CacheHooks = .{};
        const weights: abi.WeightHooks = .{ .resident_bytes = &residentBytes };
        const table: abi.ModelTable = .{
            .name = .of("bill_dist"),
            .claims = undefined,
            .parse = &parse,
            .free_parsed = &freeParsed,
            .bill = undefined,
            .load = undefined,
            .unload = undefined,
            .forward = undefined,
            .cache = &cache,
            .weights = &weights,
        };
    };

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"bill_dist\"}" });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    const b: Binding = .{ .table = &BillFake.table };
    const shards: u64 = 584 * GiB;
    const rank0_bill = (try spannedResidentBytes(io, a, dir, &b, .{ .start = 0, .end = 20, .total = 64 }, "{}", shards)).?;
    const worker_bill = (try spannedResidentBytes(io, a, dir, &b, .{ .start = 20, .end = 42, .total = 64 }, "{}", shards)).?;
    const naive_rank0 = (shards + head_extra) * 20 / 64;
    // Rank 0 must bill full unsharded embed+head (+11 GiB above naive layer-share scaling).
    try testing.expect(rank0_bill > naive_rank0 + 10 * GiB);
    try testing.expectEqual((shards - embed_head_disk) * 20 / 64 + embed_head_disk + head_extra, rank0_bill);
    try testing.expectEqual((shards - embed_head_disk) * 22 / 64, worker_bill);
}

test "bindServed refuses unclaimed quant blocks by name and honors loaded outside quant plugins" {
    const a = testing.allocator;
    const io = testing.io;
    const cases = [_]struct { json: []const u8, err: anyerror }{
        .{ .json = @embedFile("../../../fixtures/model-configs/mistral.json"), .err = error.UnsupportedQuantMode },
        .{ .json = @embedFile("../../../fixtures/model-configs/nemotron-h.json"), .err = error.UnsupportedQuantMode },
        .{ .json = "{\"model_type\":\"deepseek_v41\",\"quantization_config\":{\"quant_method\":\"bitsandbytes\"}}", .err = error.UnsupportedQuantMode },
        .{ .json = "{\"model_type\":\"qwen4_exp\",\"quantization_config\":{\"quant_method\":\"compressed-tensors\"}}", .err = error.UnsupportedQuantMode },
        .{ .json = "{\"model_type\":\"qwen3\",\"quantization\":{\"bits\":7,\"group_size\":64}}", .err = error.UnsupportedQuantBits },
    };
    for (cases) |c| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = c.json });
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        try testing.expectError(c.err, bindServed(io, a, dir, c.json, null));
    }

    const ToyQuant = struct {
        fn claims(blk: abi_quant.Str, _: abi_quant.Str) callconv(.c) abi_quant.Claim {
            return if (std.mem.indexOf(u8, blk.slice(), "\"toy_quant\"") != null) .by_type else .no;
        }
        fn validate(_: abi_quant.Str, _: abi_quant.Str, _: *const abi_quant.PackDir) callconv(.c) abi_quant.Verdict {
            return .ok;
        }
        const table: abi_quant.QuantTable = .{
            .name = abi_quant.Str.of("toy_quant"),
            .claims = &claims,
            .validate = &validate,
            .bill = undefined,
            .open = undefined,
            .close = undefined,
            .load_tensor = undefined,
            .load_bank = undefined,
            .release = undefined,
            .matmul = undefined,
            .moe = undefined,
        };
    };
    const qwen4_toy = try std.mem.replaceOwned(u8, a, @embedFile("../../../fixtures/model-configs/qwen4_exp-nvidia-fp4.json"), "\"modelopt\"", "\"toy_quant\"");
    defer a.free(qwen4_toy);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = qwen4_toy });
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    try testing.expectError(error.UnsupportedQuantMode, bindServed(io, a, dir, qwen4_toy, null));

    const st = outside.process.get();
    const saved = st.*;
    defer st.* = saved;
    var entries: [1]sdk_plugin.Entry = undefined;
    st.* = .{ .set = .{ .entries = .initBuffer(&entries) } };
    st.set.entries.appendAssumeCapacity(.{ .plugin = .{ .name = "toy_quant", .kind = .quant }, .quant = &ToyQuant.table });
    const b = (try bindServed(io, a, dir, qwen4_toy, null)) orelse return error.TestExpectedBound;
    b.destroy(a);
}
