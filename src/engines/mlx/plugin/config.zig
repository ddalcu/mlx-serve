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
const accel_outside = @import("../../../sdk/accel/outside.zig");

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
pub fn parseServed(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, config_json: []const u8) !?ModelConfig {
    const b = (try bindServed(io, a, model_dir, config_json)) orelse return null;
    return adapted(b);
}

/// The generic `ModelConfig` of a binding's facts, owning it: for a type the legacy parse cannot read.
pub fn adapted(b: *Binding) ModelConfig {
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
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const model_type = try sdk_plugin.modelTypeOf(arena.allocator(), cfg);
    const b = try a.create(Binding);
    b.* = .{ .table = table };
    if (!parseWithAccel(table, &pd, model_type, cfg, settings, false, &b.parsed).isOk()) {
        a.destroy(b);
        return null;
    }
    b.readBillTerms();
    return b;
}

/// `table`'s parse of a pack, then the host's part of it: the order-class schedules the accelerator that claims the
/// model asks for (`sdk/accel/outside.zig`, `abi/accel.zig` `Schedules`), as the host owns the quant claimant
/// (`Host.quant_claimant`). A model's parse declares none of them. `Caps.folds_prompt_tail` is on only where that
/// accelerator asks for `Schedules.prompt_tail`, on a Metal build; the engine adds the NAX check
/// (`dispatch.foldsPromptTail`). With no accelerator, or one that does not ask, the engine's chunks and tail span serve
/// (main's path).
pub fn parseWithAccel(table: *const abi.ModelTable, dir: *const abi.PackDir, model_type: []const u8, config_json: []const u8, settings: []const u8, stub: bool, out: *abi.Parsed) abi.Verdict {
    const v = table.parse(dir, .of(config_json), .of(settings), null, stub, out);
    if (v.isOk()) out.caps.folds_prompt_tail = accelSchedules(model_type).prompt_tail;
    return v;
}

/// The schedules of the accelerator that claims `model_type`; none off Metal or where none claims it. The claim and
/// the schedules read no config, as the model's load asks the same claimant (inkling2 `accel.claimant`).
fn accelSchedules(model_type: []const u8) @import("../../../abi/accel.zig").Schedules {
    if (!@import("builtin").os.tag.isDarwin()) return .{};
    const t = accel_outside.claimant(model_type, "") orelse return .{};
    return t.schedules(.of(""));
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
    const v = parseWithAccel(table, &dir, model_type, config_json, settings, false, &b.parsed);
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
    if (!parseWithAccel(table, &dir, model_type, config_json, "", true, &p).isOk()) return null;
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

// Bar: the prompt's last chunk and its final span are one forward only where a loaded accelerator asks for the
// schedule, on a Metal build; without one, or one that does not ask, the engine's chunks and tail span (main's). The
// host applies it after the model's parse (inkling2 declares nothing); the engine adds NAX (inkling2 nax_proof_test).
test "plugin parse: inkling2's prompt tail rides its last chunk only where the accelerator asks" {
    const accel_abi = @import("../../../abi/accel.zig");
    const ink = @import("../../../plugins/inkling2/config.zig");
    const F = struct {
        var tail = false;
        fn claims(mt: accel_abi.Str, _: accel_abi.Str) callconv(.c) accel_abi.Claim {
            return if (std.mem.eql(u8, mt.slice(), "inkling2_loop")) .by_type else .no;
        }
        fn schedules(_: accel_abi.Str) callconv(.c) accel_abi.Schedules {
            return .{ .prompt_tail = tail };
        }
    };
    const t: accel_abi.AccelTable = .{ .name = .of("tail_test"), .claims = &F.claims, .schedules = &F.schedules, .bill = undefined, .open = undefined, .attach = undefined, .close = undefined };
    const one = [_]*const accel_abi.AccelTable{&t};
    const table: abi.ModelTable = .{ .name = .of("inkling2"), .claims = undefined, .parse = &ink.parse, .free_parsed = &ink.freeParsed, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = undefined, .weights = undefined };
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = ink.fixture_config }} };
    const dir = mem.packDir();
    const saved = accel_outside.swapForTest(one[0..0]);
    defer accel_outside.restoreForTest(saved);
    for ([_]bool{ false, true }) |registered| for ([_]bool{ false, true }) |asks| {
        _ = accel_outside.swapForTest(if (registered) one[0..] else one[0..0]);
        F.tail = asks;
        var p: abi.Parsed = .{};
        try testing.expect(parseWithAccel(&table, &dir, "inkling2_loop", ink.fixture_config, "", true, &p).isOk());
        defer ink.freeParsed(&p);
        try testing.expectEqual(registered and asks and @import("builtin").os.tag.isDarwin(), p.caps.folds_prompt_tail);
    };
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
