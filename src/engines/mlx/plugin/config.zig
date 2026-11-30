//! Who serves a pack, and the engine's `ModelConfig` for one a plugin serves: the registry's claimant parses the pack
//! into `Parsed` and one adapter builds the generic config the engine reads from it. A served type's pack its plugin
//! declines is refused by name; a pack of another type (an mlx-stream pack) keeps the legacy parse alone.

const std = @import("std");
const abi = @import("../../../abi/plugin.zig");
const common = @import("../../../abi/common.zig");
const sdk_plugin = @import("../../../sdk/plugin.zig");
const registry = @import("../../../plugins/registry.zig");
const served = @import("served.zig");
const model = @import("../../../sdk/config/model.zig");
const log = @import("../../../sdk/util/log.zig");
const FsPackDir = @import("../../../host/registry/pack_dir.zig").FsPackDir;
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

    /// The bill terms admission reads at every request; none depends on the shape. The rates and layer counts are a
    /// priced bill's (`BillFlags.prices_request`) at the activation dtype, read by `admission/price.zig` alone.
    pub const BillTerms = struct {
        /// null from a plugin whose Bill predates them.
        flags: ?abi.BillFlags,
        prices_prompt: bool,
        kv_per_token: u64 = 0,
        fixed_slot_bytes: u64 = 0,
        state_per_token: u64 = 0,
        prefill_attn_keys: ?*const fn (p: *const abi.Parsed, seq: u64) callconv(.c) u64 = null,
        ring_row_bytes: u64 = 0,
        score_width: u32 = 0,
        prefill_bytes: @FieldType(abi.Bill, "prefill_bytes") = null,
        decode_bytes: @FieldType(abi.Bill, "decode_bytes") = null,
        media_tower_bytes: @FieldType(abi.Bill, "media_tower_bytes") = null,
        kv_widths: abi.KvWidths = .{},
        /// Why the priced Bill breaks the contract (`validatePriced`); null = it keeps it.
        refusal: ?[]const u8 = null,
        /// The plugin's own row stores (`Bill.row_groups`), `row_group_count` of them.
        row_groups: [abi.max_row_groups]abi.RowGroup = @splat(.{}),
        row_group_count: u32 = 0,
        /// Full-attention and sliding layers that keep their own KV (`CacheHooks.layout`).
        full_layers: u32 = 0,
        sliding_layers: u32 = 0,
        /// The geometries of the layers that keep their own KV (`CacheHooks.layout`'s `kv_heads`, `k_dim`, `v_dim`),
        /// `kv_shape_count` of them: the memory facts the price rounds each KV buffer from. Conformance checks they sum
        /// to `kv_per_token` and `fixed_slot_bytes`.
        kv_shapes: [max_kv_shapes]KvLayers = @splat(.{}),
        kv_shape_count: u32 = 0,
        /// The prompt chunk width the plugin serves at (`Bill.prefill_chunk`); 0 = the engine's rule.
        prefill_chunk: u32 = 0,

        pub fn kvLayers(t: *const BillTerms) []const KvLayers {
            return t.kv_shapes[0..t.kv_shape_count];
        }

        pub fn prices(t: BillTerms) bool {
            return if (t.flags) |f| f.prices_request else false;
        }
    };

    /// One geometry of layers that keep their own KV, how many layers have it, and whether they keep a ring
    /// (`CacheFacts.sliding_ring`; a sliding layer without one keeps every row, as a full layer does).
    /// One own-KV layer geometry of the layout: its heads and widths, whether it is a ring, whether it keeps the
    /// activation dtype at every width, and its affine scales' dtype (`LayerCache.scale_dtype`, unset = activation).
    pub const KvLayers = struct { heads: u32 = 0, k_dim: u32 = 0, v_dim: u32 = 0, ring: bool = false, activation: bool = false, scale: abi.DType = .unset, layers: u32 = 0 };
    pub const max_kv_shapes = 8;

    pub fn billTerms(b: *const Binding) BillTerms {
        if (b.bill_terms) |t| return t;
        var bill: abi.Bill = .{};
        b.table.bill(&b.parsed, &.{ .context = abi.stream_room_cell, .stream_kind = servedStreamKind() }, &bill);
        var t: BillTerms = .{
            .flags = bill.billFlags(),
            .prices_prompt = bill.prefill_bytes != null,
            .kv_per_token = bill.kv_per_token,
            .fixed_slot_bytes = bill.fixed_slot_bytes,
            .state_per_token = bill.state_per_token,
            .prefill_attn_keys = bill.prefill_attn_keys,
        };
        if (!t.prices()) return t;
        t.ring_row_bytes = bill.fixed_slot_bytes;
        t.score_width = bill.prefill_score_width;
        t.prefill_bytes = bill.prefill_bytes;
        t.decode_bytes = bill.decodeBytes();
        t.media_tower_bytes = bill.mediaTowerBytes();
        t.kv_widths = bill.kvWidths();
        t.prefill_chunk = bill.prefillChunk();
        t.refusal = validatePriced(&bill, &b.parsed);
        const groups = bill.rowGroups();
        @memcpy(t.row_groups[0..groups.len], groups);
        t.row_group_count = @intCast(groups.len);
        if (b.table.cache.layout != null) {
            var buf: [128]abi.LayerCache = undefined;
            const n = b.table.cache.readLayout(&b.parsed, null, &buf);
            for (buf[0..n]) |l| if (l.kv_source < 0) switch (l.kind) {
                .full, .sliding => {
                    if (l.kind == .full) t.full_layers += 1 else t.sliding_layers += 1;
                    addKvLayer(&t, l, l.kind == .sliding and b.parsed.cache.sliding_ring > 0);
                },
                else => {},
            };
        } else t.full_layers = b.parsed.shell.num_hidden_layers;
        return t;
    }

    /// Counts layer `l`'s KV geometry in `t`. A layer that names no heads keeps its rows in a row group (amendment
    /// A3) and counts nothing here; a layout with more geometries than `max_kv_shapes` leaves the rest to the rate
    /// (`kv_per_token`), which conformance then fails by name.
    fn addKvLayer(t: *BillTerms, l: abi.LayerCache, ring: bool) void {
        if (l.kv_heads == 0 or l.k_dim == 0) return;
        const act = l.activation_width;
        for (t.kv_shapes[0..t.kv_shape_count]) |*k| if (k.heads == l.kv_heads and k.k_dim == l.k_dim and k.v_dim == l.v_dim and k.ring == ring and k.activation == act and k.scale == l.scale_dtype) {
            k.layers += 1;
            return;
        };
        if (t.kv_shape_count == max_kv_shapes) return;
        t.kv_shapes[t.kv_shape_count] = .{ .heads = l.kv_heads, .k_dim = l.k_dim, .v_dim = l.v_dim, .ring = ring, .activation = act, .scale = l.scale_dtype, .layers = 1 };
        t.kv_shape_count += 1;
    }

    /// Why a priced bill cannot be served, or null: the bounded reply headroom replaces a whole-request reservation and a
    /// decode room of its own, and its state's bytes are `ssm_checkpoint`'s.
    pub fn pricedRefusal(b: *const Binding) ?[]const u8 {
        const t = b.billTerms();
        if (!t.prices()) return null;
        const f = t.flags.?;
        if (f.reserves_request) return "a Bill that sets prices_request cannot set reserves_request";
        if (f.decode_room != .by_name) return "a Bill that sets prices_request cannot name a decode room";
        if (t.state_per_token != 0) return "a Bill that sets prices_request bills its state in ssm_checkpoint, not state_per_token";
        return t.refusal;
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

/// Why a priced Bill breaks the contract the engine prices it by, or null. The unread fields must stay unset, so no
/// unread number reads as a price; the row groups and the ring rate must be ones the engine can count.
pub fn validatePriced(bill: *const abi.Bill, p: *const abi.Parsed) ?[]const u8 {
    if (bill.prefill_streams != 0 or bill.load_bytes != 0 or bill.prefill_attn_keys != null or bill.batched_kv_len != null)
        return "a Bill that sets prices_request leaves prefill_streams, load_bytes, prefill_attn_keys and batched_kv_len unset";
    if (bill.decodeBytes() == null) return "a Bill that sets prices_request gives no decode_bytes (a decode or verify forward's working set)";
    if (bill.fixed_slot_bytes != 0 and p.cache.sliding_ring == 0) return "a Bill prices ring rows (fixed_slot_bytes) without CacheFacts.sliding_ring";
    if (bill.size >= @offsetOf(abi.Bill, "row_groups") + @sizeOf([abi.max_row_groups]abi.RowGroup)) {
        if (bill.row_group_count > abi.max_row_groups) return "a Bill declares more row groups than max_row_groups";
        const groups = bill.rowGroups();
        if (groups.len > 0 and !p.caps.owns_decode_state) return "a Bill declares row groups without keeping its own decode state";
        for (groups) |g| {
            if (g.size != @sizeOf(abi.RowGroup)) return "a row group's size is not this host's";
            if (g.ratio == 0) return "a row group's ratio is 0";
        }
    }
    return null;
}

/// The stream kind the engine serves every model on (`abi.StreamKind`): the one decider, read by the price, the
/// resident-bytes preflight and the load (`LoadCtx.stream_kind`).
pub fn servedStreamKind() abi.StreamKind {
    return if (@import("../../../mlx/ffi.zig").servesMetalKernels()) .gpu else .cpu;
}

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
pub fn parseServed(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, config_json: []const u8) !?ModelConfig {
    const b = (try bindServed(io, a, model_dir, config_json)) orelse return null;
    return adapted(b);
}

/// The generic `ModelConfig` of a binding's facts, owning it: for a type the legacy parse cannot read.
pub fn adapted(b: *Binding) ModelConfig {
    // Without the contract bit the engine's generic estimate over the shell prices the request, which a plugin's
    // own geometry can drift from.
    if (!b.billTerms().prices()) log.warn("[plugin] {s}: its Bill does not set prices_request; admission estimates its requests from the shell\n", .{b.table.name.slice()});
    var cfg = modelConfig(&b.parsed);
    applyLayout(&cfg, b.table, &b.parsed);
    // An outside plugin's images ride the host's patch-grid path (`host/media/plugin_media.zig`).
    if (!b.outside) applyMedia(&cfg, b.table, &b.parsed);
    cfg.plugin = b;
    return cfg;
}

/// The plugin's claim and parse of the pack at `model_dir` (caller owns the binding); null for a pack of a type no
/// plugin serves, `error.PluginDeclinedNoLegacy` for a served type's pack
/// its plugin declines. The engine's config of a served pack is the legacy parse with this binding attached.
pub fn bindServed(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, config_json: []const u8) !?*Binding {
    const why = switch (try resolve(io, a, model_dir, config_json)) {
        .bound => |b| return b,
        .declined => |why| why,
    };
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const model_type = sdk_plugin.modelTypeOf(arena.allocator(), config_json) catch return null;
    if (!served.serves(model_type)) return null;
    log.err("[plugin] {s}: {s}; no other path serves it\n", .{ model_type, why });
    return error.PluginDeclinedNoLegacy;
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
    const raw = pd.readFile("config.json", buf, &why) orelse return error.ConfigUnreadable;
    const cfg = try model.mergeConfigJson(a, raw, overrides);
    defer a.free(cfg);
    const settings = try parseSettings(a, io, dir);
    defer a.free(settings);
    const b = try a.create(Binding);
    b.* = .{ .table = table };
    if (!table.parse(&pd, .of(cfg), .of(settings), null, false, &b.parsed).isOk()) {
        a.destroy(b);
        return null;
    }
    b.readBillTerms();
    if (b.pricedRefusal()) |reason| {
        log.err("[plugin] {s}: {s}\n", .{ table.name.slice(), reason });
        b.destroy(a);
        return null;
    }
    return b;
}

/// The settings a plugin's parse reads, from the pack's model settings: `stream_experts`, which decides the caps of a
/// pack that can stream, and a looped model's `loopcd`. Caller frees.
fn parseSettings(a: std.mem.Allocator, io: std.Io, model_dir: []const u8) ![]const u8 {
    var path: [std.fs.max_path_bytes]u8 = undefined;
    var s = model_settings.load(a, io, model_settings.defaultPath(&path));
    defer s.deinit();
    var o = model_settings.lookupPack(&s, a, io, model_dir);
    defer o.deinit(a);
    return parseSettingsOf(a, o);
}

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

/// `config_json` with the launch's `--config-overrides` merged in, as the legacy parse reads it; in `a`.
pub fn withOverrides(a: std.mem.Allocator, config_json: []const u8) ![]const u8 {
    const ov = model.getConfigOverrides() orelse return config_json;
    return model.mergeConfigJson(a, config_json, ov);
}

/// Who serves a pack: its plugin's binding (caller owns it), or why none does (static text).
pub const Outcome = union(enum) { bound: *Binding, declined: []const u8 };

pub fn resolve(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, raw_json: []const u8) !Outcome {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    // The plugin parses what the legacy parse reads: the overrides land in both.
    const config_json = try withOverrides(arena.allocator(), raw_json);
    const model_type = try sdk_plugin.modelTypeOf(arena.allocator(), config_json);
    if (!served.serves(model_type) and outside.loaded().len == 0) return .{ .declined = "type not served" };
    var fs = FsPackDir.open(io, model_dir) catch return .{ .declined = "pack dir unreadable" };
    defer fs.close();
    const dir = fs.packDir();
    const table = claimant(model_type, config_json, &dir) orelse
        return .{ .declined = if (served.serves(model_type)) "no single claimant" else "type not served" };
    const settings = try parseSettings(arena.allocator(), io, model_dir);
    const b = try a.create(Binding);
    b.* = .{ .table = table, .outside = outside.ownerOf(table) != null };
    const v = table.parse(&dir, abi.Str.of(config_json), .of(settings), null, false, &b.parsed);
    if (!v.isOk()) {
        if (settings.len > 0) log.err("[plugin] {s}: refused under its model settings {s}\n", .{ model_type, settings });
        a.destroy(b);
        return .{ .declined = v.why.slice() };
    }
    if (!ringCoversWindows(table, &b.parsed)) {
        b.destroy(a);
        return .{ .declined = "sliding ring narrower than a sliding window" };
    }
    // The engine reads an embedding pack's pooling from its folder name, which `parse` never sees: an encoder serves
    // under that config's pooling, a decoder only where its plugin serves the embedding batch.
    if (!b.parsed.caps.embed and !served.servesDecoderEmbedding(model_type) and model.poolingFromDirName(std.fs.path.basename(model_dir), model_type) != null) {
        b.destroy(a);
        return .{ .declined = "an embedding pack by its folder name" };
    }
    b.readBillTerms();
    if (b.pricedRefusal()) |reason| {
        b.destroy(a);
        return .{ .declined = reason };
    }
    return .{ .bound = b };
}

/// What discovery reads of a served pack: the stub parse's shell and caps.
pub const Stub = @import("../../../host/engines/mlx.zig").PluginStub;

/// The plugin's stub parse of the pack at `model_dir`; null when no plugin serves it.
pub fn stubOf(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, raw_json: []const u8) ?Stub {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const config_json = withOverrides(arena.allocator(), raw_json) catch return null;
    const model_type = sdk_plugin.modelTypeOf(arena.allocator(), config_json) catch return null;
    if (!served.serves(model_type) and outside.loaded().len == 0) return null;
    var fs = FsPackDir.open(io, model_dir) catch return null;
    defer fs.close();
    const dir = fs.packDir();
    const table = claimant(model_type, config_json, &dir) orelse return null;
    var p: abi.Parsed = .{};
    if (!table.parse(&dir, abi.Str.of(config_json), .{}, null, true, &p).isOk()) return null;
    defer table.free_parsed(&p);
    return .{ .shell = p.shell, .caps = p.caps, .speaks = p.speech.codebooks != 0 };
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

/// The per-layer facts the engine reads off the config (`isGlobalLayer`, the sliding window, KV sharing), from the
/// plugin's cache layout: a model without the hook keeps every layer full attention.
pub fn applyLayout(c: *ModelConfig, table: *const abi.ModelTable, p: *const abi.Parsed) void {
    if (table.cache.layout == null) return;
    var buf: [128]abi.LayerCache = undefined;
    const n = table.cache.readLayout(p, null, &buf);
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
    if (table.cache.layout == null) return true;
    var buf: [128]abi.LayerCache = undefined;
    const n = table.cache.readLayout(p, null, &buf);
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
    fn parse(_: *const abi.PackDir, _: abi.Str, _: abi.Str, _: ?*const abi.LayerSpan, _: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
        out.* = .{ .shell = .{ .model_type = .of("toy"), .hidden_size = 7, .num_hidden_layers = 2 }, .caps = .{ .moe = true }, .engine_config = engine_config };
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

    /// `model.parseConfig` of a pack whose config.json is `json`, with this plugin the process's one outside plugin
    /// and its parse asking for the engine's config when `ask`.
    fn parseConfig(json: []const u8, ask: bool) !ModelConfig {
        const io = testing.io;
        const st = outside.process.get();
        const saved = st.*;
        defer st.* = saved;
        const plugin: outside.Plugin = .{ .path = "toy.dylib", .manifest = &manifest, .sha256 = @splat('0') };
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

/// The GLM streaming pack: the mlx-community release's config.json beside a turboexl3 `expert_streaming` bank.
fn glmStreamingJson() ![]u8 {
    const base = @embedFile("../../../fixtures/model-configs/glm5_next-mlx-community-4bit.json");
    const bank = "{\"expert_streaming\":{\"family\":\"turboexl3\",\"manifest\":\"expert-manifest-v2.json\"},";
    return std.mem.concat(testing.allocator, u8, &.{ bank, std.mem.trimStart(u8, base, " \n{") });
}

const ling_stream_json = @embedFile("../../../fixtures/model-configs/bailing_hybrid-ling-3.1-flash-exl3-2.60bpw.json");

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

test "validatePriced: a priced Bill must price its decode forward; a clean one passes" {
    const Fx = struct {
        fn decode(_: *const abi.Parsed, _: u64, _: u32, _: u8) callconv(.c) u64 {
            return 0;
        }
    };
    const p: abi.Parsed = .{};
    var bill: abi.Bill = .{ .flags = .{ .prices_request = true } };
    try std.testing.expect(std.mem.indexOf(u8, validatePriced(&bill, &p).?, "decode_bytes") != null);
    bill.decode_bytes = &Fx.decode;
    try std.testing.expect(validatePriced(&bill, &p) == null);
    bill.load_bytes = 1;
    try std.testing.expect(validatePriced(&bill, &p) != null);
}
