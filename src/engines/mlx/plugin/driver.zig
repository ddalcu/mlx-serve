//! The MLX engine's side of a served plugin: the load (the engine's loader reads the pack's tensors, the plugin's
//! `load` builds its model from them) into a `Transformer` shell, and the forwards the generator and the batched tick
//! call, translated to `ModelTable.forward` with the slot's KV cache behind `cache_ops`. A request feature the plugin
//! table has no hook for yet is refused by name, never served on a path that ignores it.

const std = @import("std");
const abi = @import("../../../abi/plugin.zig");
const quant_abi = @import("../../../abi/quant.zig");
const mlx = @import("../../../mlx/ffi.zig");
const evalMany = @import("../../../mlx/ops.zig").evalMany;
const log = @import("../../../sdk/util/log.zig");
const model = @import("../../../sdk/config/model.zig");
const served = @import("served.zig");
const cache_ops = @import("../kv/cache_ops.zig");
const HostPrefix = @import("host_prefix.zig");
const eval_cadence = @import("../eval_cadence.zig");
const transformer_mod = @import("../transformer.zig");
const qmm_int8 = @import("../../../sdk/blocks/qmm/qmm_int8.zig");
const lmHeadMxfp8On = @import("../../../sdk/quant/mxfp8.zig").lmHeadMxfp8On;
const quantizeHeadMxfp8 = @import("../../../sdk/quant/mxfp8.zig").quantizeHeadMxfp8;
const floatDtypeTable = @import("../load/weights.zig").floatDtypeTable;
const plugin_config = @import("config.zig");
const owner = @import("../../../host/registry/served_context.zig");
const Resident = @import("../../../sdk/weights/resident.zig").Resident;
const mtp_nax_profile = @import("../spec/mtp_nax_profile.zig");
const firstRowExactMiss = @import("../../../sdk/quant/ternary.zig").firstRowExactMiss;
const FsPackDir = @import("../../../host/registry/pack_dir.zig").FsPackDir;
const configuredKvQuantFor = @import("../../../host/http/server.zig").configuredKvQuantFor;
const moduleShell = @import("../modules/shell.zig").moduleShell;
const dsv41VisionKey = @import("../../../sdk/weights/load.zig").dsv41VisionKey;
const KVCache = @import("../kv/cache.zig").KVCache;
const bf16Scalar = @import("../load/weights.zig").bf16Scalar;
const mrope = @import("../../../sdk/vision/mrope.zig");
const mropeContext = @import("../methods/mrope.zig").mropeContext;
const SSMCacheEntry = @import("../ssm/entry.zig").SSMCacheEntry;
const ForwardCtx = @import("../forward_ctx.zig").ForwardCtx;
const MAX_BATCH_ROWS = @import("../batched/layered.zig").MAX_BATCH_ROWS;
const EMBED_MAX_BATCH = @import("../embed/pooling.zig").EMBED_MAX_BATCH;
const settle = @import("settle.zig");
const rht = @import("../../../sdk/quant/hadamard/rht.zig");
const hadamard = @import("../../../sdk/quant/hadamard/format.zig");
const intree = @import("intree.zig");
const distributed = @import("../cluster/distributed.zig");
const weights_load = @import("../../../sdk/weights/load.zig");
const cold_load = @import("../runtime/cold_load.zig");
const decodeBilled = @import("../admission/glm5_bill.zig").decodeBilled;
const outside_model = @import("../../../sdk/quant/outside_model.zig");
const group = @import("../ssm/group.zig");
const entry_mod = @import("../ssm/entry.zig");
const rounds = @import("../../../sdk/spec/rounds.zig");
const lora_stack = @import("../../../sdk/weights/lora.zig");

const Transformer = transformer_mod.Transformer;
const ModelConfig = model.ModelConfig;
const Array = mlx.mlx_array;

/// A finished slot's sequence (`Bound.seqs`). `retained` is true while the plugin still holds GPU state for `slot`
/// awaiting adoption (`Forward.adopt_slot`); eviction or adoption transfers/releases it.
pub const Seq = struct { slot: u32 = 0, tokens: std.ArrayList(u32) = .empty, at: u64 = 0, retained: bool = false };

/// A loaded plugin model behind a `Transformer` shell (`Transformer.plugin`).
pub const Bound = struct {
    table: *const abi.ModelTable,
    model: *anyopaque,
    /// The shell carries the trunk's embedding table and head and the forward captures layers: drafters bind.
    drafters: bool = false,
    /// The shell carries the trunk's embedding table and head (an MTP head reads them without layer capture).
    trunk: bool = false,
    /// Where a slot's position lives and how a spec rollback treats `cache.step`.
    positions: Positions = .kv_step,
    /// The last slot id handed out (`settle.slotId`).
    next_slot: u32 = 0,
    /// The sequences the latest finished slots ran, for a native drafter (`noteSequence`, `adoptFor`).
    seqs: [4]Seq = @splat(.{}),
    clock: u64 = 0,
    /// What a native drafter's rounds cost here, timed once after the load (`rounds.Timing`); null until then, and
    /// for good where the timing request (`ladder_asked`) could not time them: the drafter stays off.
    ladder: ?rounds.Ladder = null,
    /// The cells an interrupted timing request left priced: the next idle request resumes the sweep from them.
    timing: ?rounds.Timing = null,
    ladder_asked: bool = false,
    /// Each layer's kind (`CacheHooks.layout`), `.full` past the layout or without one.
    kinds: [128]abi.LayerKind = @splat(.full),
    tensor_live: u32 = 0,
    /// Rank 0's handle on its workers (`ModelTable.dist`), null when standalone or on a worker.
    dist_peer: ?*distributed.Peer = null,
    /// The prompt states of a tensor rank whose caches the host keeps; null where the module has `AuxHooks` of its own.
    host_prefix: ?*HostPrefix = null,

    /// True while `slot`'s plugin GPU state is retained in `seqs` for `adoptFor`.
    pub fn isRetainedSlot(b: *const Bound, slot: u32) bool {
        if (slot == 0) return false;
        for (b.seqs) |q| if (q.retained and q.slot == slot) return true;
        return false;
    }

    /// Marks `slot` as no longer owned by `seqs` once another slot adopts its GPU state.
    pub fn clearRetainedSlot(b: *Bound, slot: u32) void {
        if (slot == 0) return;
        for (&b.seqs) |*q| if (q.slot == slot) {
            q.retained = false;
        };
    }

    /// A layer holding recurrent state a batched tick merges.
    pub fn recurrentAt(b: *const Bound, layer: usize) bool {
        return layer < b.kinds.len and switch (b.kinds[layer]) {
            .linear, .conv, .ssm => true,
            .none, .full, .sliding => false,
        };
    }
};

/// `.kv_step`: no recurrent layer, a slot's position is `cache.step` (the legacy standard forward). A recurrent model
/// positions from `moe_seq_offset`, which the forward advances: `.gdn` when layer 0 is a linear-attention layer
/// (`cache.step` is a counter no forward reads, the legacy GDN path), `.hybrid` otherwise (the legacy hybrid path).
pub const Positions = enum { kv_step, gdn, hybrid };

fn bind(b: *Bound, p: *const abi.Parsed) void {
    var layers: [128]abi.LayerCache = undefined;
    const n = if (b.table.cache.layout) |layout| layout(p, null, &layers, layers.len) else 0;
    for (layers[0..n], 0..) |l, i| b.kinds[i] = l.kind;
    b.positions = if (p.cache.ssm_state.entries == 0) .kv_step else if (n > 0 and layers[0].kind == .linear) .gdn else .hybrid;
}

/// The served model's position source (`Positions`); `.kv_step` for a legacy shell.
pub fn positionsOf(xfm: *const Transformer) Positions {
    const b = xfm.plugin orelse return .kv_step;
    return b.positions;
}

/// The rows a request's caches hold, where its next forward or draft round starts.
pub fn positionOf(b: *const Bound, ctx: *const ForwardCtx) usize {
    return if (b.positions == .kv_step) ctx.cache.step else ctx.moe_seq_offset.*;
}

/// A tensor the engine's vision encoder reads: the shared tower names, and DeepSeek-V4.1's own (`vision.`,
/// `aligner.`, `image_*`), which the shared filter does not name.
fn towerKey(config: *const ModelConfig, key: []const u8) bool {
    return !model.shouldKeepWeightKey(key, false) or (config.isDsv41() and dsv41VisionKey(key));
}

/// The pack's map; with `tower`, loaded with the vision tower, whose tensors move there.
fn loadSplit(io: std.Io, a: std.mem.Allocator, model_dir: []const u8, config: *ModelConfig, tower: ?*model.Weights) !model.Weights {
    var w = try model.loadModelWeights(io, a, model_dir, config, tower != null);
    errdefer w.deinit();
    try model.narrowHadamardPackTables(config, &w, mlx.gpuStream());
    const t = tower orelse return w;
    // A plugin running its own towers reads their tensors through its load, beside the trunk's.
    if (config.plugin_media) return w;
    var keys: std.ArrayList([]const u8) = .empty;
    defer keys.deinit(a);
    var it = w.map.keyIterator();
    while (it.next()) |k| if (towerKey(config, k.*)) try keys.append(a, k.*);
    try t.map.ensureUnusedCapacity(@intCast(keys.items.len));
    for (keys.items) |k| {
        const kv = w.map.fetchRemove(k).?;
        t.map.putAssumeCapacity(kv.key, kv.value);
    }
    return w;
}

/// `lm_head_mxfp8` as the model's settings, else the launch flag, state it; null = the model's default.
fn headMxfp8Setting(config: *const ModelConfig) ?bool {
    return config.lm_head_mxfp8_override orelse transformer_mod.cli().lm_head_mxfp8_cli;
}

/// `LoadCtx.settings_json`: the load settings stated for this model (a plugin that serves them reads them): the lossy
/// `lm_head_mxfp8`, the `mtp` head, the lossy `int8_prefill`, `stream_experts`, the model's `ctx_size` and a declined accelerator. `buf` holds 256 bytes.
pub fn loadSettings(buf: []u8, config: *const ModelConfig) []const u8 {
    var w: std.Io.Writer = .fixed(buf);
    w.writeByte('{') catch unreachable;
    if (headMxfp8Setting(config)) |on| w.print("\"lm_head_mxfp8\":{s}", .{if (on) "true" else "false"}) catch unreachable;
    if (config.mtp_override) |on| w.print("{s}\"mtp\":{s}", .{ if (w.end > 1) "," else "", if (on) "true" else "false" }) catch unreachable;
    if (config.int8_prefill_override) |on| w.print("{s}\"int8_prefill\":{s}", .{ if (w.end > 1) "," else "", if (on) "true" else "false" }) catch unreachable;
    if (config.qwen4_w8a8_override) |mode| w.print("{s}\"qwen4_w8a8\":\"{s}\"", .{ if (w.end > 1) "," else "", @tagName(mode) }) catch unreachable;
    if (config.accel_declined) w.print("{s}\"accel\":false", .{if (w.end > 1) "," else ""}) catch unreachable;
    if (config.has_vision and !cold_load.coldLoadVision(config.has_vision)) {
        w.print("{s}\"vision\":false", .{if (w.end > 1) "," else ""}) catch unreachable;
    }
    if (config.stream_experts_override) |st| {
        if (w.end > 1) w.writeByte(',') catch unreachable;
        switch (st) {
            .on => w.writeAll("\"stream_experts\":true") catch unreachable,
            .rows => |n| w.print("\"stream_experts\":{d}", .{n}) catch unreachable,
        }
    }
    const ctx = @import("../admission/context.zig").manualServed(config);
    if (ctx > 0) w.print("{s}\"ctx_size\":{d}", .{ if (w.end > 1) "," else "", ctx }) catch unreachable;
    const kv = configuredKvQuantFor(config);
    if (kv.scheme != .off or (config.caps().owns_decode_state and config.caps().streamed_weights)) {
        w.print("{s}\"kv_quant\":\"{s}\"", .{ if (w.end > 1) "," else "", kv.wireName() }) catch unreachable;
    }
    w.writeByte('}') catch unreachable;
    return w.buffered();
}

/// The record once a plugin's load returned: its grant when it declares `Caps.served_context`, else the context it
/// was asked for, as before the grant existed. `unreported` = a streamed bank that said nothing: the host warns.
fn confirmGrant(r: owner.ServedContext, caps: abi.Caps, grant: abi.ContextGrant) struct { record: owner.ServedContext, unreported: bool } {
    if (!caps.served_context) return .{ .record = owner.confirm(r, 0, ""), .unreported = caps.streamed_weights };
    return .{ .record = owner.confirm(r, std.math.cast(u32, grant.granted) orelse std.math.maxInt(u32), grant.why.slice()), .unreported = false };
}

/// What `LoadCtx` asks the plugin to serve: the record's number and how (`served_context.askOf`); auto with no bound
/// for a config no owner decided.
fn servedAsk(config: *const ModelConfig) struct { tokens: u64, ask: abi.ContextAsk } {
    const r = config.served orelse return .{ .tokens = 0, .ask = .auto };
    return .{ .tokens = r.tokens, .ask = @fromBackingInt(@intCast(@backingInt(owner.askOf(r)))) };
}

/// The lossy `lm_head_mxfp8` setting: an untied bf16 head (`<prefix>.lm_head.weight`, else a root `lm_head.weight`)
/// quantized to MXFP8 in the map, where the plugin reads it as any MXFP8 projection. A plugin that builds its own
/// MXFP8 head is left to it (`intree.buildsMxfp8Head`).
fn quantizeHead(w: *model.Weights, b: *const plugin_config.Binding, config: *const ModelConfig, s: mlx.mlx_stream) !void {
    if (intree.buildsMxfp8Head(b.table)) return;
    if (!lmHeadMxfp8On(headMxfp8Setting(config), null, mlx.cudaIntegrated(), false, config.quant_bits)) return;
    var c = config.*;
    model.resolveWeightPrefix(&c, w);
    const lm_prefix = if (std.mem.eql(u8, c.weight_prefix, "language_model.model")) "language_model" else c.weight_prefix;
    var nb: [160]u8 = undefined;
    const nested = try std.fmt.bufPrint(&nb, "{s}.lm_head.weight", .{lm_prefix});
    const key = if (w.get(nested) != null) nested else if (w.get("lm_head.weight") != null) "lm_head.weight" else {
        log.info("[lm-head] mxfp8 declined: the head is the embedding\n", .{});
        return;
    };
    const head = w.get(key).?;
    if (!floatDtypeTable(mlx.mlx_array_dtype(head))) {
        log.info("[lm-head] mxfp8 declined: the head is already quantized\n", .{});
        return;
    }
    const sc = try quantizeHeadMxfp8(w, key, head, s);
    const shape = mlx.getShape(sc);
    log.info("[lm-head] mxfp8 (lossy): the {d}x{d} bf16 head quantized at load\n", .{ shape[0], shape[1] * 32 });
}

/// A streamed bank shares the ceiling with one prompt at 16K + 1K and the wired margin.
fn streamRoom(config: *const ModelConfig) u64 {
    return streamRoomAt(config, @import("../../../host/registry/memory_ceiling.zig").staticGpuMemoryCeiling(), @import("../../../host/http/server.zig").serverState().wired_limit_margin_bytes);
}

/// The decode phase's room (`LoadCtx.stream_room_decode`): a built-in GLM's or Ling's decode bill in place of its prompt
/// bill; 0 for every other model, whose decode room stays its prompt room (`LoadCtx.decodeRoom`).
fn streamRoomDecode(config: *const ModelConfig) u64 {
    return streamRoomDecodeAt(config, @import("../../../host/registry/memory_ceiling.zig").staticGpuMemoryCeiling(), @import("../../../host/http/server.zig").serverState().wired_limit_margin_bytes);
}

fn streamRoomDecodeAt(config: *const ModelConfig, ceiling: u64, margin: u64) u64 {
    if (!decodeBilled(config)) return 0;
    const need = @import("../admission/glm5_bill.zig").glm5DecodeMemoryNeeded(config, abi.stream_room_cell, 1, 16, @import("../generate.zig").WIDE_PREFILL_CHUNK);
    // The MTP bind's coarse head, built after the bank opens, is resident in decode too.
    const coarse = @import("../runtime/preflight.zig").mtpCoarseBytes(config, false);
    return ceiling -| need -| coarse -| margin;
}

/// The chunk the engine runs for a `seq`-token prompt (generate/init.zig's, at the prompt's final KV length): an explicit
/// `--prefill-chunk`, else the default, never past `prefillChunkMax`, narrowed so one layer's score sheet stays within
/// `PREFILL_SCORES_BUDGET_BYTES` (`boundedPrefillChunk`). A model that forms no score sheet keeps the base chunk.
fn promptChunkAt(config: *const ModelConfig, seq: u64) u32 {
    return @intCast(config.cappedPrefillChunk(@import("../generate/prefill_chunk.zig").effectivePrefillChunk(
        config.prefillScoreHeadDim(),
        config.num_attention_heads,
        @intCast(seq),
        config.has_sliding_window,
        config.isMoe(),
        config.longCtxGated(),
        config.pinned_prefill_chunk,
    )));
}

/// A streamed plugin's prompt bill for a `seq`-token request at `chunk`: its own term, plus the checkpoints a
/// whole-prompt pass holds (`ssm_checkpoint` each, in the prompt bill's 5/4), or a built-in GLM's engine bill
/// (`glm5PrefillMemoryNeeded`); null for a model with neither.
fn streamPromptNeed(config: *const ModelConfig, seq: u64, chunk: u32) ?u64 {
    const b = config.plugin orelse return null;
    if (!b.parsed.caps.streamed_weights) return null;
    var bill: abi.Bill = .{};
    b.table.bill(&b.parsed, &.{ .context = seq }, &bill);
    if (bill.prefill_bytes) |prefill| {
        const held: u64 = if (b.parsed.caps.whole_prompt_prefill) passCheckpoints(config, seq) else 0;
        return prefill(&b.parsed, seq, chunk, 16, 0) + held * bill.ssm_checkpoint * 5 / 4;
    }
    if (config.isGlm5()) return @import("../admission/glm5_bill.zig").glm5PrefillMemoryNeeded(config, seq, 1, 16, chunk, .{});
    return null;
}

/// The checkpoints a whole-prompt pass of up to `seq` tokens can hold (`wholePromptCheckpointBound`): at the stride
/// and cap every load hands the model (`launchSsmCheckpointStride`, `ssm_checkpoint_max`), its dense low grid
/// `longCtxGated`'s. A load that keeps no prefix cache files none, so this never bills fewer than the engine files.
fn passCheckpoints(config: *const ModelConfig, seq: u64) u64 {
    const stride = @import("../admission/hot_cache_plan.zig").launchSsmCheckpointStride();
    const max = @import("../../../host/http/server.zig").launch().ssm_checkpoint_max;
    return @import("../generate/prefill_chunk.zig").wholePromptCheckpointBound(@intCast(seq), stride, config.longCtxGated(), max);
}

/// The largest prompt bill from `lo` to `hi` tokens, each length at the chunk the engine runs for it: the bill at `hi`,
/// and at the longest prompt of each narrower chunk on the way (the chunk only narrows as the prompt grows, and a
/// narrower chunk can bill less than the last length of the wider one). Null for a model with no prompt bill.
fn streamPromptPeak(config: *const ModelConfig, lo: u64, hi: u64) ?u64 {
    var best = streamPromptNeed(config, hi, promptChunkAt(config, hi)) orelse return null;
    var seq = lo;
    while (seq < hi) {
        const c = promptChunkAt(config, seq);
        var a = seq;
        var b = hi;
        while (a < b) {
            const m = a + (b - a + 1) / 2;
            if (promptChunkAt(config, m) == c) a = m else b = m - 1;
        }
        best = @max(best, streamPromptNeed(config, a, c) orelse return null);
        seq = a + 1;
    }
    return best;
}

/// Each phase's bill growth from `from` tokens to the context limit `limit` (`LoadCtx.stream_grow_*`; the load passes
/// the server's, `getEffectiveContextLength`, and `growthStart`'s): the largest prompt up to the limit less one reply
/// token, against the request the bank was fitted at, each at the chunk the engine runs for it. The decode growth is a
/// built-in GLM's (its decode room's bill).
fn streamGrowAt(config: *const ModelConfig, limit: u64, from: u64) struct { prompt: u64, decode: u64 } {
    if (limit <= from) return .{ .prompt = 0, .decode = 0 };
    const p0 = streamPromptNeed(config, from, promptChunkAt(config, from)) orelse return .{ .prompt = 0, .decode = 0 };
    const p1 = streamPromptPeak(config, from, limit - 1) orelse return .{ .prompt = 0, .decode = 0 };
    const glm = @import("../admission/glm5_bill.zig");
    const wide = @import("../generate.zig").WIDE_PREFILL_CHUNK;
    const decode = if (decodeBilled(config))
        glm.glm5DecodeMemoryNeeded(config, limit - 1, 1, 16, wide) -| glm.glm5DecodeMemoryNeeded(config, from, 1, 16, wide)
    else
        0;
    return .{ .prompt = p1 -| p0, .decode = decode };
}

/// Where the bills' growth starts: the tokens the pack's calibration (its text or null) measured its bases at when it
/// applies at `ceiling` under the host's `key` (`outside_model.parseBankFit`, as the plugin reads it), else the cell.
fn growthStartOf(text: ?[]const u8, ceiling: u64, key: ?[]const u8) u64 {
    const cell = abi.stream_room_cell;
    const c = outside_model.parseBankFit(text orelse return cell, ceiling, cell, key) catch return cell;
    return c.evidence;
}

fn growthStart(dir: *const abi.PackDir, ceiling: u64, key: ?[]const u8) u64 {
    var buf: [16384]u8 = undefined;
    const f = outside_model.readBankFit(dir, key, &buf);
    return growthStartOf(if (f) |x| x.text else null, ceiling, key);
}

fn streamRoomAt(config: *const ModelConfig, ceiling: u64, margin: u64) u64 {
    const need = streamPromptNeed(config, abi.stream_room_cell, promptChunkAt(config, abi.stream_room_cell)) orelse return 0;
    // The MTP bind's coarse head is built after the bank opens: the room leaves it.
    const coarse = @import("../runtime/preflight.zig").mtpCoarseBytes(config, false);
    return ceiling -| need -| coarse -| margin;
}

test "driver: a streamed plugin that reports no context serves the one it was asked for, and is warned; one that reports serves its grant" {
    const testing = std.testing;
    const asked = owner.decide(.{ .model_max = 1_048_576, .launch_ctx = 262_144, .runtime_limit = null, .runtime = .mlx_bank, .key = 1 });
    try testing.expectEqual(owner.State.at_load, asked.state);
    // A plugin built before the grant: no cap, and its shorter LoadCtx leaves the grant unwritten.
    const old = confirmGrant(asked, .{ .streamed_weights = true }, .{});
    try testing.expect(old.unreported);
    try testing.expectEqual(owner.State.decided, old.record.state);
    try testing.expectEqual(@as(u32, 262_144), old.record.tokens);
    // A resident plugin has no context of its own to report: no warning.
    try testing.expect(!confirmGrant(asked, .{}, .{}).unreported);
    // A plugin that reports: its grant is the context.
    const new = confirmGrant(asked, .{ .streamed_weights = true, .served_context = true }, .{ .granted = 131_072, .why = .of("bank rung") });
    try testing.expect(!new.unreported);
    try testing.expectEqual(@as(u32, 131_072), new.record.tokens);
    try testing.expectEqual(owner.Source.launch_flag_clamped, new.record.source);
}

test "driver: streamed plugin room follows its own bill and preserves the margin" {
    const Probe = struct {
        fn prefill(_: *const abi.Parsed, seq: u64, _: u32, bits: u8, warm: u64) callconv(.c) u64 {
            return if (seq == 17_408 and bits == 16 and warm == 0) 3 << 30 else std.math.maxInt(u64);
        }
        fn bill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
            out.* = .{ .prefill_bytes = &prefill };
        }
        fn empty(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
            out.* = .{};
        }
    };
    var table: abi.ModelTable = undefined;
    table.passes = null;
    table.bill = &Probe.bill;
    var binding: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .streamed_weights = true } } };
    var cfg = ModelConfig{ .plugin = &binding };
    try std.testing.expectEqual(@as(u64, 16 << 30), streamRoomAt(&cfg, 20 << 30, 1 << 30));
    try std.testing.expectEqual(@as(u64, 0), streamRoomAt(&cfg, 2 << 30, 1 << 30));
    table.bill = &Probe.empty;
    try std.testing.expectEqual(@as(u64, 0), streamRoomAt(&cfg, 20 << 30, 1 << 30));
    table.bill = &Probe.bill;
    binding.parsed.caps.streamed_weights = false;
    try std.testing.expectEqual(@as(u64, 0), streamRoomAt(&cfg, 20 << 30, 1 << 30));
    cfg.plugin = null;
    try std.testing.expectEqual(@as(u64, 0), streamRoomAt(&cfg, 20 << 30, 1 << 30));
}

test "driver: a streamed built-in GLM's room is the ceiling less the engine's GLM prompt bill and the margin" {
    const Probe = struct {
        fn empty(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
            out.* = .{};
        }
    };
    var table: abi.ModelTable = undefined;
    table.passes = null;
    table.bill = &Probe.empty;
    var binding: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .streamed_weights = true } } };
    var cfg = @import("../admission/bills_test.zig").glm5TestConfig();
    cfg.plugin = &binding;
    const gen = @import("../generate.zig");
    const saved = gen.prefillCli().*;
    defer gen.prefillCli().* = saved;
    const saved_nax = nax_probe.vqmm_nax_probe_override;
    defer nax_probe.vqmm_nax_probe_override = saved_nax;
    for ([_]bool{ false, true }) |nax| {
        nax_probe.vqmm_nax_probe_override = nax;
        // GLM forms no score sheet (`prefillScoreHeadDim` 0): billed at the wide default, or at an explicit chunk.
        for ([_]PrefillCliCase{ .{ .cli = .{}, .chunk = gen.WIDE_PREFILL_CHUNK }, .{ .cli = .{ .override = 16384, .explicit = true }, .chunk = 16384 }, .{ .cli = .{ .override = 4096, .explicit = true }, .chunk = 4096 } }) |c| {
            gen.prefillCli().* = c.cli;
            const need = @import("../admission/glm5_bill.zig").glm5PrefillMemoryNeeded(&cfg, 16_384 + 1_024, 1, 16, c.chunk, .{});
            try std.testing.expect(need > 0);
            try std.testing.expectEqual(glm_ceiling - need - (1 << 30), streamRoomAt(&cfg, glm_ceiling, 1 << 30));
        }
    }
}

const PrefillCliCase = struct { cli: @import("../generate.zig").PrefillCli, chunk: u64 };
/// The GLM bill reads the NAX probe: off NAX it prices the composed indexer scores and the latent gather (about 79 GB
/// at the rooms' cell), so a GLM room test runs both arms under a ceiling above either.
const nax_probe = @import("../../../sdk/blocks/linear/verify_qmm_nax.zig");
const glm_ceiling: u64 = 256 << 30;

test "driver: a streamed plugin's room bills the widest chunk the engine runs: an explicit --prefill-chunk, else the default, never past the model's max" {
    const t = std.testing;
    const Probe = struct {
        fn prefill(_: *const abi.Parsed, _: u64, chunk: u32, _: u8, _: u64) callconv(.c) u64 {
            return @as(u64, chunk) << 20;
        }
        fn bill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
            out.* = .{ .prefill_bytes = &prefill };
        }
    };
    const gen = @import("../generate.zig");
    const saved = gen.prefillCli().*;
    defer gen.prefillCli().* = saved;
    var table: abi.ModelTable = undefined;
    table.passes = null;
    table.bill = &Probe.bill;
    var binding: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .streamed_weights = true } } };
    // A model with a score sheet (Ling's MLA): the default 8192, an explicit 4096, an explicit 16384.
    var cfg = ModelConfig{ .plugin = &binding, .head_dim = 128, .num_attention_heads = 64 };
    gen.prefillCli().* = .{};
    try t.expectEqual((64 << 30) - (8192 << 20) - (1 << 30), streamRoomAt(&cfg, 64 << 30, 1 << 30));
    gen.prefillCli().* = .{ .override = 4096, .explicit = true };
    try t.expectEqual((64 << 30) - (4096 << 20) - (1 << 30), streamRoomAt(&cfg, 64 << 30, 1 << 30));
    gen.prefillCli().* = .{ .override = 16384, .explicit = true };
    try t.expectEqual((64 << 30) - (16384 << 20) - (1 << 30), streamRoomAt(&cfg, 64 << 30, 1 << 30));
    // No score sheet (GLM's indexed rows): the wide default, as before.
    cfg.head_dim = 0;
    gen.prefillCli().* = .{};
    try t.expectEqual((64 << 30) - (@as(u64, gen.WIDE_PREFILL_CHUNK) << 20) - (1 << 30), streamRoomAt(&cfg, 64 << 30, 1 << 30));
    // DeepSeek-V4.1 runs at most 8192 rows (`prefillChunkMax`), an explicit 16384 included.
    var ds = try model.parseConfigFromJson(t.allocator, model.dsv41_release_config);
    const own = ds.plugin;
    defer {
        ds.plugin = own;
        ds.deinit(t.allocator);
    }
    ds.plugin = &binding;
    gen.prefillCli().* = .{ .override = 16384, .explicit = true };
    try t.expectEqual((64 << 30) - (8192 << 20) - (1 << 30), streamRoomAt(&ds, 64 << 30, 1 << 30));
    // A model whose facts declare an MTP head also leaves the coarse head its bind builds after the bank opens.
    cfg = .{ .plugin = &binding, .head_dim = 128, .num_attention_heads = 64, .vocab_size = 157_184, .hidden_size = 4096 };
    binding.parsed.spec.mtp_layout = .in_checkpoint;
    gen.prefillCli().* = .{};
    try t.expectEqual((64 << 30) - (8192 << 20) - 281_673_728 - (1 << 30), streamRoomAt(&cfg, 64 << 30, 1 << 30));
}

test "driver: a streamed built-in GLM's decode room is the ceiling less the engine's GLM decode bill; another model has none" {
    const Probe = struct {
        fn empty(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
            out.* = .{};
        }
    };
    var table: abi.ModelTable = undefined;
    table.passes = null;
    table.bill = &Probe.empty;
    var binding: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .streamed_weights = true } } };
    var cfg = @import("../admission/bills_test.zig").glm5TestConfig();
    cfg.plugin = &binding;
    const chunk = @import("../generate.zig").WIDE_PREFILL_CHUNK;
    const need = @import("../admission/glm5_bill.zig").glm5DecodeMemoryNeeded(&cfg, 16_384 + 1_024, 1, 16, chunk);
    try std.testing.expectEqual((64 << 30) - need - (1 << 30), streamRoomDecodeAt(&cfg, 64 << 30, 1 << 30));
    // The decode room is the larger: no prefill scratch.
    try std.testing.expect(streamRoomDecodeAt(&cfg, 64 << 30, 1 << 30) > streamRoomAt(&cfg, 64 << 30, 1 << 30));
    var other = ModelConfig{ .plugin = &binding };
    try std.testing.expectEqual(@as(u64, 0), streamRoomDecodeAt(&other, 64 << 30, 1 << 30));
    // A GLM whose facts declare an MTP head leaves the coarse head in decode too.
    binding.parsed.spec.mtp_layout = .in_checkpoint;
    const coarse = @import("../runtime/preflight.zig").mtpCoarseBytes(&cfg, false);
    try std.testing.expectEqual(@as(u64, 277_544_960), coarse);
    try std.testing.expectEqual((64 << 30) - need - coarse - (1 << 30), streamRoomDecodeAt(&cfg, 64 << 30, 1 << 30));
}

test "driver: a streamed built-in GLM's bills grow from the rooms' cell to its context limit, and not below the cell" {
    const Probe = struct {
        fn empty(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
            out.* = .{};
        }
    };
    var table: abi.ModelTable = undefined;
    table.passes = null;
    table.bill = &Probe.empty;
    var binding: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .streamed_weights = true } } };
    var cfg = @import("../admission/bills_test.zig").glm5TestConfig();
    cfg.plugin = &binding;
    const glm = @import("../admission/glm5_bill.zig");
    const chunk = promptChunkAt(&cfg, abi.stream_room_cell);
    const wide = @import("../generate.zig").WIDE_PREFILL_CHUNK;
    // The limit is the caller's: the server's own (`getEffectiveContextLength`) reads process state other tests set.
    const g = streamGrowAt(&cfg, 32_768, abi.stream_room_cell);
    try std.testing.expectEqual(glm.glm5PrefillMemoryNeeded(&cfg, 32_767, 1, 16, chunk, .{}) - glm.glm5PrefillMemoryNeeded(&cfg, abi.stream_room_cell, 1, 16, chunk, .{}), g.prompt);
    try std.testing.expectEqual(glm.glm5DecodeMemoryNeeded(&cfg, 32_767, 1, 16, wide) - glm.glm5DecodeMemoryNeeded(&cfg, abi.stream_room_cell, 1, 16, wide), g.decode);
    try std.testing.expect(g.prompt > 0 and g.decode > 0);
    try std.testing.expectEqual(@as(u64, 0), streamGrowAt(&cfg, 16_384, abi.stream_room_cell).prompt);
    try std.testing.expectEqual(@as(u64, 0), streamGrowAt(&cfg, abi.stream_room_cell, abi.stream_room_cell).decode);
    // Measured from a longer evidence request: its bases hold those tokens' KV, so the growth starts there.
    const ev = streamGrowAt(&cfg, 32_768, 18_380);
    try std.testing.expectEqual(glm.glm5PrefillMemoryNeeded(&cfg, 32_767, 1, 16, chunk, .{}) - glm.glm5PrefillMemoryNeeded(&cfg, 18_380, 1, 16, chunk, .{}), ev.prompt);
    try std.testing.expectEqual(glm.glm5DecodeMemoryNeeded(&cfg, 32_767, 1, 16, wide) - glm.glm5DecodeMemoryNeeded(&cfg, 18_380, 1, 16, wide), ev.decode);
    try std.testing.expect(ev.prompt < g.prompt and ev.decode < g.decode);
}

test "driver: the bills' growth starts at a bank fit's evidence tokens when the plugin applies it under the host's key, the cell otherwise" {
    var kb: [512]u8 = undefined;
    const key = outside_model.testFitKey(&kb, outside_model.test_fit_parts);
    var fb: [1024]u8 = undefined;
    const fit = outside_model.testFitV3(&fb, outside_model.test_fit_parts, "\"evidence_tokens\":18380,");
    try std.testing.expectEqual(@as(u64, 18_380), growthStartOf(fit, 118111600640, key));
    // Not applied (another ceiling, another machine, no host key, no file) or no evidence_tokens: the cell.
    try std.testing.expectEqual(abi.stream_room_cell, growthStartOf(fit, 112 << 30, key));
    var ob: [512]u8 = undefined;
    var other = outside_model.test_fit_parts;
    other.machine = "Apple M4 Max 128GB";
    try std.testing.expectEqual(abi.stream_room_cell, growthStartOf(fit, 118111600640, outside_model.testFitKey(&ob, other)));
    try std.testing.expectEqual(abi.stream_room_cell, growthStartOf(fit, 118111600640, null));
    try std.testing.expectEqual(abi.stream_room_cell, growthStartOf(null, 118111600640, key));
    var ub: [1024]u8 = undefined;
    try std.testing.expectEqual(abi.stream_room_cell, growthStartOf(outside_model.testFitV3(&ub, outside_model.test_fit_parts, ""), 118111600640, key));
    // A v2 file is not applied: the trunk refuses it (BankFitUnkeyed), so the host's growth starts at the cell too.
    const v2 = "{\"format\":\"mlx-serve-bank-fit-v2\",\"ceiling_bytes\":118111600640,\"cell_tokens\":17408,\"evidence_tokens\":18380,\"base_prompt_bytes\":40000000000,\"base_decode_bytes\":28000000000,\"rest_bytes\":15000000000}";
    try std.testing.expectEqual(abi.stream_room_cell, growthStartOf(v2, 118111600640, key));
}

test "driver: a streamed Ling's prompt is billed at the chunk the engine runs for its length, and its growth at the largest of them" {
    const t = std.testing;
    const Probe = struct {
        // One MLA layer's score sheet at the chunk the bill is asked (64 heads, bf16), plus a token's cache row.
        fn scores(_: *const abi.Parsed, seq: u64, chunk: u32, _: u8, _: u64) callconv(.c) u64 {
            return 64 * @min(@as(u64, chunk), seq) * seq * 2 + seq * 368_640;
        }
        fn scoresBill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
            out.* = .{ .prefill_bytes = &scores };
        }
        // A bill the chunk dominates: its largest is the last length of the widest chunk past the cell, not the limit.
        fn byChunk(_: *const abi.Parsed, seq: u64, chunk: u32, _: u8, _: u64) callconv(.c) u64 {
            return (@as(u64, chunk) << 20) + seq;
        }
        fn byChunkBill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
            out.* = .{ .prefill_bytes = &byChunk };
        }
    };
    const gen = @import("../generate.zig");
    const saved = gen.prefillCli().*;
    defer gen.prefillCli().* = saved;
    gen.prefillCli().* = .{ .override = 4096, .explicit = true };
    var table: abi.ModelTable = undefined;
    table.passes = null;
    table.bill = &Probe.scoresBill;
    var binding: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .streamed_weights = true } } };
    var cfg = try model.parseConfigFromJson(t.allocator, @embedFile("../../../fixtures/model-configs/bailing_hybrid-ling-3.1-flash-exl3-2.60bpw.json"));
    const own = cfg.plugin;
    defer {
        cfg.plugin = own;
        cfg.deinit(t.allocator);
    }
    cfg.plugin = &binding;
    try t.expectEqual(@as(u32, 192), cfg.prefillScoreHeadDim());
    try t.expectEqual(@as(u32, 64), cfg.num_attention_heads);
    // The engine's chunk: 4096 to 8192 tokens, then narrowed to keep 4 GiB of scores, to the 512 floor past 65536.
    try t.expectEqual(@as(u32, 4096), promptChunkAt(&cfg, 8_192));
    try t.expectEqual(@as(u32, 1536), promptChunkAt(&cfg, abi.stream_room_cell));
    try t.expectEqual(@as(u32, 1536), promptChunkAt(&cfg, 18_380));
    try t.expectEqual(@as(u32, 1024), promptChunkAt(&cfg, 32_767));
    try t.expectEqual(@as(u32, 512), promptChunkAt(&cfg, 131_071));
    // The room bills the cell at 1536, not the 4096 base.
    const cell_need = Probe.scores(&binding.parsed, abi.stream_room_cell, 1536, 16, 0);
    try t.expectEqual((64 << 30) - cell_need - (1 << 30), streamRoomAt(&cfg, 64 << 30, 1 << 30));
    // The growth to a 32K limit: the scores at 1024 x 32767 against 1536 x 17408, and the cache rows between.
    const g32 = streamGrowAt(&cfg, 32_768, abi.stream_room_cell);
    try t.expectEqual(Probe.scores(&binding.parsed, 32_767, 1024, 16, 0) - cell_need, g32.prompt);
    try t.expect(g32.prompt < 7 << 30);
    // From a calibration's evidence request (18,380 tokens, its own 1536 chunk), the growth starts there.
    try t.expectEqual(Probe.scores(&binding.parsed, 32_767, 1024, 16, 0) - Probe.scores(&binding.parsed, 18_380, 1536, 16, 0), streamGrowAt(&cfg, 32_768, 18_380).prompt);
    // At a 128K limit the 512 floor lets one layer's scores pass 4 GiB (about 8 GiB at 131071), and the growth bills it.
    const g128 = streamGrowAt(&cfg, 131_072, abi.stream_room_cell);
    try t.expect(64 * 512 * 131_071 * 2 > (4 << 30));
    try t.expectEqual(Probe.scores(&binding.parsed, 131_071, 512, 16, 0) - cell_need, g128.prompt);
    // A bill whose largest point is between the cell and the limit: the last length that runs 1536 (21845).
    table.bill = &Probe.byChunkBill;
    try t.expectEqual(@as(u32, 1536), promptChunkAt(&cfg, 21_845));
    try t.expectEqual(@as(u32, 1024), promptChunkAt(&cfg, 21_846));
    try t.expectEqual(@as(u64, 21_845 - abi.stream_room_cell), streamGrowAt(&cfg, 32_768, abi.stream_room_cell).prompt);
}

/// The launch's checkpoint settings as `serve` defaults them: stride 256, a cap of 16, a RAM prefix cache, no SSD tier.
fn defaultCheckpointLaunch() void {
    const l = @import("../../../host/http/server.zig").launch();
    l.ssm_checkpoint_stride = 256;
    l.ssm_checkpoint_max = 16;
    l.prefix_cache_capacity = 32;
    l.prefix_cache_ram_enabled = true;
    l.prefix_cache_disk_bytes = 0;
}

/// A plugin whose own prompt term is `seq + chunk` and whose recurrent checkpoint is `bytes`.
const CheckpointProbe = struct {
    const bytes: u64 = 1000;
    fn prefill(_: *const abi.Parsed, seq: u64, chunk: u32, _: u8, _: u64) callconv(.c) u64 {
        return seq + chunk;
    }
    fn bill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
        out.* = .{ .prefill_bytes = &prefill, .ssm_checkpoint = bytes };
    }
};

/// The checkpoints a `CheckpointProbe` plugin's prompt bill holds for `seq` tokens past its own term, at the chunk the
/// engine runs, each at the prompt bill's 5/4.
fn billedCheckpoints(cfg: *const ModelConfig, seq: u64) !u64 {
    const chunk = promptChunkAt(cfg, seq);
    const extra = (streamPromptNeed(cfg, seq, chunk) orelse return error.TestUnexpectedResult) - (seq + chunk);
    const each = CheckpointProbe.bytes * 5 / 4;
    try std.testing.expectEqual(@as(u64, 0), extra % each);
    return extra / each;
}

/// The checkpoints init.zig plans for a `seq`-token prompt restored at `offset`, run at `chunk`, on a model loaded
/// with the stride and cap main.zig's `withLaunchFlags` hands it from the launch settings.
fn enginePlanned(cfg: *const ModelConfig, seq: usize, offset: usize, chunk: usize) !usize {
    const gen = @import("../generate.zig");
    const plan = @import("../generate/prefill_chunk.zig");
    const l = @import("../../../host/http/server.zig").launch();
    const model_stride = @import("../admission/hot_cache_plan.zig").effectiveSsmCheckpointStride(l.ssm_checkpoint_stride, l.prefix_cache_capacity, l.prefix_cache_ram_enabled, l.prefix_cache_disk_bytes);
    const stride = plan.effectiveSsmCheckpointStride(model_stride, @max(chunk, gen.prefillCli().override));
    var p = try plan.wholePromptPlan(std.testing.allocator, seq - offset, chunk, stride > 0, stride, offset, false, cfg.longCtxGated(), .{ .max = l.ssm_checkpoint_max });
    defer p.deinit(std.testing.allocator);
    return p.checkpoints.len;
}

// Bar: a whole-prompt pass is billed the checkpoints the engine's plan files at the chunk the bill prices (the default,
// 64 to 4,096), and no plan at a narrower chunk or a warm offset names more, under every launch setting that moves the
// stride, the cap or whether the model keeps a prefix cache.
test "driver: a whole-prompt pass is billed the checkpoints the engine's plan files, and never fewer" {
    const t = std.testing;
    const gen = @import("../generate.zig");
    const server = @import("../../../host/http/server.zig");
    const saved = gen.prefillCli().*;
    const saved_launch = server.launch().*;
    defer {
        gen.prefillCli().* = saved;
        server.launch().* = saved_launch;
    }
    var table: abi.ModelTable = undefined;
    table.passes = null;
    table.bill = &CheckpointProbe.bill;
    var binding: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .streamed_weights = true, .whole_prompt_prefill = true } } };
    var cfg = try model.parseConfigFromJson(t.allocator, @embedFile("../../../fixtures/model-configs/bailing_hybrid-ling-3.1-flash-exl3-2.60bpw.json"));
    const own = cfg.plugin;
    defer {
        cfg.plugin = own;
        cfg.deinit(t.allocator);
    }
    cfg.plugin = &binding;
    const Case = struct { cli: gen.PrefillCli, at_18k: u64, at_32k: u64 };
    const cases = [_]Case{
        .{ .cli = .{}, .at_18k = 3, .at_32k = 4 },
        .{ .cli = .{ .override = 64, .explicit = true }, .at_18k = 16, .at_32k = 16 },
        .{ .cli = .{ .override = 256, .explicit = true }, .at_18k = 16, .at_32k = 16 },
        .{ .cli = .{ .override = 1024, .explicit = true }, .at_18k = 16, .at_32k = 16 },
        .{ .cli = .{ .override = 4096, .explicit = true }, .at_18k = 5, .at_32k = 8 },
    };
    const Launch = server.Launch;
    const Flags = struct { name: []const u8, set: *const fn (*Launch) void, off: bool = false };
    const flags = [_]Flags{
        .{ .name = "defaults", .set = struct {
            fn f(_: *Launch) void {}
        }.f },
        .{ .name = "--prefix-cache-entries 0", .off = true, .set = struct {
            fn f(l: *Launch) void {
                l.prefix_cache_capacity = 0;
            }
        }.f },
        .{ .name = "--no-prefix-cache-ram", .off = true, .set = struct {
            fn f(l: *Launch) void {
                l.prefix_cache_ram_enabled = false;
            }
        }.f },
        .{ .name = "--no-prefix-cache-ram --prefix-cache-disk", .set = struct {
            fn f(l: *Launch) void {
                l.prefix_cache_ram_enabled = false;
                l.prefix_cache_disk_bytes = 64 << 30;
            }
        }.f },
        .{ .name = "--ssm-checkpoint-stride 0", .off = true, .set = struct {
            fn f(l: *Launch) void {
                l.ssm_checkpoint_stride = 0;
            }
        }.f },
        .{ .name = "--ssm-checkpoint-stride 3000", .set = struct {
            fn f(l: *Launch) void {
                l.ssm_checkpoint_stride = 3000;
            }
        }.f },
        .{ .name = "--ssm-checkpoint-max 4", .set = struct {
            fn f(l: *Launch) void {
                l.ssm_checkpoint_max = 4;
            }
        }.f },
        .{ .name = "--ssm-checkpoint-max 0", .set = struct {
            fn f(l: *Launch) void {
                l.ssm_checkpoint_max = 0;
            }
        }.f },
    };
    // A long-context arch lays the dense low grid as well; only the bound's "never fewer" holds there.
    for ([_]bool{ false, true }) |gated| for (flags) |fl| for (cases) |c| {
        binding.parsed.caps.long_ctx = gated;
        defaultCheckpointLaunch();
        fl.set(server.launch());
        gen.prefillCli().* = c.cli;
        for ([_]u64{ 18_380, 32_767 }, [_]u64{ c.at_18k, c.at_32k }) |seq, want| {
            const billed = try billedCheckpoints(&cfg, seq);
            if (fl.off) {
                try t.expectEqual(@as(u64, 0), billed);
                continue;
            }
            const chunk = promptChunkAt(&cfg, seq);
            const n: usize = @intCast(seq);
            const planned: u64 = try enginePlanned(&cfg, n, 0, chunk);
            try t.expect(planned <= billed);
            if (!gated) {
                if (std.mem.eql(u8, fl.name, "defaults")) {
                    try t.expectEqual(want, billed);
                    try t.expectEqual(planned, billed);
                }
                // Under a cap the bill is the plan, or one more where the tail merge runs past the stride's last multiple.
                if (server.launch().ssm_checkpoint_max != 0) try t.expect(billed - planned <= 1);
            }
            // A narrower chunk the prefill may run (the decode share, a pin), and a warm request restored partway.
            for ([_]usize{ 64, 256, 1024, chunk }) |run| for ([_]usize{ 0, 5_000, n - 40 }) |offset| {
                try t.expect(try enginePlanned(&cfg, n, offset, @min(run, chunk)) <= billed);
            };
        }
    };
}

// Bar: a whole-prompt plugin's prompt bill is its own term plus the planned checkpoints at its `ssm_checkpoint` in the
// 5/4; one that runs no pass, and DeepSeek-V4.1's (no recurrent state), bill their own term, byte for byte.
test "driver: a whole-prompt pass's checkpoints are billed at the plugin's checkpoint bytes, and DeepSeek-V4.1's bill is its own" {
    const t = std.testing;
    const gen = @import("../generate.zig");
    const server = @import("../../../host/http/server.zig");
    const saved = gen.prefillCli().*;
    const saved_launch = server.launch().*;
    defer {
        gen.prefillCli().* = saved;
        server.launch().* = saved_launch;
    }
    gen.prefillCli().* = .{};
    defaultCheckpointLaunch();
    var table: abi.ModelTable = undefined;
    table.passes = null;
    table.bill = &CheckpointProbe.bill;
    var binding: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .streamed_weights = true, .whole_prompt_prefill = true } } };
    var cfg = try model.parseConfigFromJson(t.allocator, @embedFile("../../../fixtures/model-configs/bailing_hybrid-ling-3.1-flash-exl3-2.60bpw.json"));
    const own = cfg.plugin;
    defer {
        cfg.plugin = own;
        cfg.deinit(t.allocator);
    }
    cfg.plugin = &binding;
    // At the default chunk the stride is 8,192: 3 checkpoints at 18,380 tokens.
    const chunk = promptChunkAt(&cfg, 18_380);
    try t.expectEqual(@as(u64, 18_380) + chunk + 3 * CheckpointProbe.bytes * 5 / 4, streamPromptNeed(&cfg, 18_380, chunk).?);
    binding.parsed.caps.whole_prompt_prefill = false;
    try t.expectEqual(@as(u64, 18_380) + chunk, streamPromptNeed(&cfg, 18_380, chunk).?);

    const v41_config = @import("../../../plugins/deepseek_v41/config.zig");
    const v41_bill = @import("../../../plugins/deepseek_v41/bill.zig");
    const json = model.dsv41_release_config;
    const mem: @import("../../../sdk/root.zig").fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    var p: abi.Parsed = .{};
    try t.expect(v41_config.parse(&dir, .of(json), .{}, null, true, &p).isOk());
    defer v41_config.freeParsed(&p);
    // As its streamed pack declares.
    p.caps.streamed_weights = true;
    p.caps.whole_prompt_prefill = true;
    var v41_table: abi.ModelTable = undefined;
    v41_table.passes = null;
    v41_table.bill = &v41_bill.bill;
    var v41_binding: plugin_config.Binding = .{ .table = &v41_table, .parsed = p };
    var ds = try model.parseConfigFromJson(t.allocator, json);
    const ds_own = ds.plugin;
    defer {
        ds.plugin = ds_own;
        ds.deinit(t.allocator);
    }
    ds.plugin = &v41_binding;
    var b: abi.Bill = .{};
    v41_bill.bill(&v41_binding.parsed, &.{ .context = 1 << 20 }, &b);
    try t.expectEqual(@as(u64, 0), b.ssm_checkpoint);
    for ([_]u64{ 640, 4096, 18_380, 131_071 }) |seq| {
        const c = promptChunkAt(&ds, seq);
        try t.expectEqual(b.prefill_bytes.?(&v41_binding.parsed, seq, c, 16, 0), streamPromptNeed(&ds, seq, c).?);
    }
}

test "driver: a streamed GLM, which forms no score sheet, keeps the base chunk at every length: its rooms and growth as before" {
    const t = std.testing;
    const Probe = struct {
        fn empty(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
            out.* = .{};
        }
    };
    var table: abi.ModelTable = undefined;
    table.passes = null;
    table.bill = &Probe.empty;
    var binding: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .streamed_weights = true } } };
    var cfg = @import("../admission/bills_test.zig").glm5TestConfig();
    cfg.plugin = &binding;
    const gen = @import("../generate.zig");
    const saved = gen.prefillCli().*;
    defer gen.prefillCli().* = saved;
    const glm = @import("../admission/glm5_bill.zig");
    const saved_nax = nax_probe.vqmm_nax_probe_override;
    defer nax_probe.vqmm_nax_probe_override = saved_nax;
    for ([_]bool{ false, true }) |nax| {
        nax_probe.vqmm_nax_probe_override = nax;
        for ([_]PrefillCliCase{ .{ .cli = .{}, .chunk = gen.WIDE_PREFILL_CHUNK }, .{ .cli = .{ .override = 4096, .explicit = true }, .chunk = 4096 } }) |c| {
            gen.prefillCli().* = c.cli;
            for ([_]u64{ 8_192, abi.stream_room_cell, 32_767, 131_071 }) |seq| try t.expectEqual(@as(u32, @intCast(c.chunk)), promptChunkAt(&cfg, seq));
            // the room and the growth at the base chunk, as they were billed before the per-length chunk
            try t.expectEqual(glm_ceiling - glm.glm5PrefillMemoryNeeded(&cfg, abi.stream_room_cell, 1, 16, c.chunk, .{}) - (1 << 30), streamRoomAt(&cfg, glm_ceiling, 1 << 30));
            try t.expectEqual(glm.glm5PrefillMemoryNeeded(&cfg, 32_767, 1, 16, c.chunk, .{}) - glm.glm5PrefillMemoryNeeded(&cfg, abi.stream_room_cell, 1, 16, c.chunk, .{}), streamGrowAt(&cfg, 32_768, abi.stream_room_cell).prompt);
        }
    }
}

test "driver: a streamed Ling's decode room is the ceiling less the engine's decode bill, the coarse head and the margin" {
    const t = std.testing;
    const Probe = struct {
        fn prefill(_: *const abi.Parsed, _: u64, _: u32, _: u8, _: u64) callconv(.c) u64 {
            return 3 << 30;
        }
        fn bill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
            out.* = .{ .prefill_bytes = &prefill };
        }
    };
    var table: abi.ModelTable = undefined;
    table.passes = null;
    table.bill = &Probe.bill;
    var binding: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .streamed_weights = true }, .spec = .{ .mtp_layout = .in_checkpoint } } };
    var cfg = try model.parseConfigFromJson(t.allocator, @embedFile("../../../fixtures/model-configs/bailing_hybrid-ling-3.0-tiny-4bit.json"));
    const own = cfg.plugin;
    const mt = cfg.model_type;
    defer {
        cfg.plugin = own;
        cfg.model_type = mt;
        cfg.deinit(t.allocator);
    }
    cfg.plugin = &binding;
    const need = @import("../admission/glm5_bill.zig").glm5DecodeMemoryNeeded(&cfg, 16_384 + 1_024, 1, 16, @import("../generate.zig").WIDE_PREFILL_CHUNK);
    const coarse = @import("../runtime/preflight.zig").mtpCoarseBytes(&cfg, false);
    try t.expect(need > 0 and coarse > 0);
    try t.expectEqual((64 << 30) - need - coarse - (1 << 30), streamRoomDecodeAt(&cfg, 64 << 30, 1 << 30));
    // A model outside GLM's trunk that prices its own prompt keeps one room.
    cfg.model_type = "qwen3";
    try t.expectEqual(@as(u64, 0), streamRoomDecodeAt(&cfg, 64 << 30, 1 << 30));
}

test "driver: Ling's streaming pack, whose plugin prices its prompt, is decode-billed through its own table" {
    const t = std.testing;
    const ling_plugin = @import("../../../plugins/bailing_hybrid/plugin.zig");
    const json = @embedFile("../../../fixtures/model-configs/bailing_hybrid-ling-3.1-flash-exl3-2.60bpw.json");
    const mem: @import("../../../sdk/testing/fixture.zig").MemDir = .{ .files = &.{ .{ .name = "config.json", .bytes = json }, .{ .name = "experts.bin", .bytes = "" } } };
    const dir = mem.packDir();
    var binding: plugin_config.Binding = .{ .table = &ling_plugin.table };
    try t.expect(ling_plugin.config.parse(&dir, abi.Str.of(json), .{}, null, true, &binding.parsed).isOk());
    defer ling_plugin.config.freeParsed(&binding.parsed);
    var cfg = try model.parseConfigFromJson(t.allocator, json);
    const own = cfg.plugin;
    defer {
        cfg.plugin = own;
        cfg.deinit(t.allocator);
    }
    cfg.plugin = &binding;
    var bill: abi.Bill = .{};
    binding.table.bill(&binding.parsed, &.{ .context = abi.stream_room_cell }, &bill);
    try t.expect(binding.parsed.caps.streamed_weights and bill.prefill_bytes != null);
    try t.expect(decodeBilled(&cfg));
}

test "driver: Ling's decode room leaves GLM's rooms as they were: the built-in's own bills, a plugin-priced GLM one room" {
    const t = std.testing;
    const Probe = struct {
        fn prefill(_: *const abi.Parsed, _: u64, _: u32, _: u8, _: u64) callconv(.c) u64 {
            return 3 << 30;
        }
        fn priced(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
            out.* = .{ .prefill_bytes = &prefill };
        }
        fn empty(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
            out.* = .{};
        }
    };
    var table: abi.ModelTable = undefined;
    table.passes = null;
    table.bill = &Probe.empty;
    var binding: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .streamed_weights = true }, .spec = .{ .mtp_layout = .in_checkpoint } } };
    var cfg = @import("../admission/bills_test.zig").glm5TestConfig();
    cfg.plugin = &binding;
    // the built-in GLM: its decode room is its own decode bill, the coarse head and the margin, as before Ling's
    const glm = @import("../admission/glm5_bill.zig");
    const need = glm.glm5DecodeMemoryNeeded(&cfg, abi.stream_room_cell, 1, 16, @import("../generate.zig").WIDE_PREFILL_CHUNK);
    const coarse = @import("../runtime/preflight.zig").mtpCoarseBytes(&cfg, false);
    try t.expectEqual((64 << 30) - need - coarse - (1 << 30), streamRoomDecodeAt(&cfg, 64 << 30, 1 << 30));
    const saved_nax = nax_probe.vqmm_nax_probe_override;
    defer nax_probe.vqmm_nax_probe_override = saved_nax;
    for ([_]bool{ false, true }) |nax| {
        nax_probe.vqmm_nax_probe_override = nax;
        const prompt_room = streamRoomAt(&cfg, glm_ceiling, 1 << 30);
        try t.expectEqual(glm_ceiling - glm.glm5PrefillMemoryNeeded(&cfg, abi.stream_room_cell, 1, 16, promptChunkAt(&cfg, abi.stream_room_cell), .{}) - coarse - (1 << 30), prompt_room);
    }
    // a GLM whose plugin prices its own prompt keeps one room (only Ling's trunk is exempt)
    table.bill = &Probe.priced;
    try t.expectEqual(@as(u64, 0), streamRoomDecodeAt(&cfg, 64 << 30, 1 << 30));
}

/// Streamed bills for the decode-room tests, each as a plugin writes it: `out.* = .{ ... }` at the current size, or an
/// older plugin's struct (sized before `flags`).
const FlagProbe = struct {
    fn prefill(_: *const abi.Parsed, _: u64, _: u32, _: u8, _: u64) callconv(.c) u64 {
        return 3 << 30;
    }
    fn termsOnly(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
        out.* = .{ .kv_per_token = 368_640, .ssm_checkpoint = 1 << 20 };
    }
    fn priced(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
        out.* = .{ .kv_per_token = 368_640, .prefill_bytes = &prefill };
    }
    fn pricedBilled(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
        out.* = .{ .prefill_bytes = &prefill, .flags = .{ .decode_room = .billed } };
    }
    /// The unnamed value 2.
    fn unnamed2(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
        out.* = .{ .flags = .{ .decode_room = @fromBackingInt(@intCast(2)) } };
    }
    /// The unnamed value 3.
    fn unnamed(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
        out.* = .{ .flags = .{ .decode_room = @fromBackingInt(@intCast(3)) } };
    }
    fn olderTerms(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
        out.* = .{ .size = @offsetOf(abi.Bill, "flags") };
    }
    /// An older plugin leaves the bytes past its struct alone: a flag there is not its own.
    fn olderPriced(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
        out.* = .{ .size = @offsetOf(abi.Bill, "flags"), .prefill_bytes = &prefill, .flags = .{ .decode_room = .billed } };
    }
};

/// The tiny Ling fixture served through a test binding under any `model_type`; `deinit` gives back its own fields first.
const FlagCfg = struct {
    cfg: ModelConfig,
    own_plugin: @FieldType(ModelConfig, "plugin"),
    own_type: []const u8,

    fn init(binding: *plugin_config.Binding, model_type: []const u8) !FlagCfg {
        const cfg = try model.parseConfigFromJson(std.testing.allocator, @embedFile("../../../fixtures/model-configs/bailing_hybrid-ling-3.0-tiny-4bit.json"));
        var f: FlagCfg = .{ .cfg = cfg, .own_plugin = cfg.plugin, .own_type = cfg.model_type };
        f.cfg.plugin = binding;
        f.cfg.model_type = model_type;
        return f;
    }
    fn deinit(f: *FlagCfg) void {
        f.cfg.plugin = f.own_plugin;
        f.cfg.model_type = f.own_type;
        f.cfg.deinit(std.testing.allocator);
    }
};

fn decodeRoomOf(cfg: *const ModelConfig) u64 {
    const need = @import("../admission/glm5_bill.zig").glm5DecodeMemoryNeeded(cfg, abi.stream_room_cell, 1, 16, @import("../generate.zig").WIDE_PREFILL_CHUNK);
    return (64 << 30) - need - @import("../runtime/preflight.zig").mtpCoarseBytes(cfg, false) - (1 << 30);
}

fn streamedBinding(table: *abi.ModelTable, bill: @FieldType(abi.ModelTable, "bill")) plugin_config.Binding {
    table.bill = bill;
    return .{ .table = table, .parsed = .{ .caps = .{ .streamed_weights = true }, .spec = .{ .mtp_layout = .in_checkpoint } } };
}

test "driver: a streamed model outside GLM's and Ling's names whose bill sets decode_room billed gets its own decode room" {
    var table: abi.ModelTable = undefined;
    table.passes = null;
    var binding = streamedBinding(&table, &FlagProbe.pricedBilled);
    var toy = try FlagCfg.init(&binding, "toy_hybrid");
    defer toy.deinit();
    try std.testing.expect(decodeBilled(&toy.cfg));
    try std.testing.expectEqual(decodeRoomOf(&toy.cfg), streamRoomDecodeAt(&toy.cfg, 64 << 30, 1 << 30));
    // Only a streamed model is read.
    binding.parsed.caps.streamed_weights = false;
    try std.testing.expect(!decodeBilled(&toy.cfg));
}

test "driver: a streamed GLM that prices its own prompt and sets decode_room billed gets its own decode room" {
    var table: abi.ModelTable = undefined;
    table.passes = null;
    var binding = streamedBinding(&table, &FlagProbe.pricedBilled);
    var cfg = @import("../admission/bills_test.zig").glm5TestConfig();
    cfg.plugin = &binding;
    try std.testing.expect(decodeBilled(&cfg));
    try std.testing.expectEqual(decodeRoomOf(&cfg), streamRoomDecodeAt(&cfg, 64 << 30, 1 << 30));
}

test "driver: a streamed GLM whose decode_room holds the unnamed value 2 keeps the by-name decode rule" {
    var table: abi.ModelTable = undefined;
    table.passes = null;
    var binding = streamedBinding(&table, &FlagProbe.unnamed2);
    var cfg = @import("../admission/bills_test.zig").glm5TestConfig();
    cfg.plugin = &binding;
    try std.testing.expect(decodeBilled(&cfg));
    try std.testing.expectEqual(decodeRoomOf(&cfg), streamRoomDecodeAt(&cfg, 64 << 30, 1 << 30));
}

test "driver: a plugin's bill at the current size that leaves its flags alone keeps the by-name decode rule" {
    var table: abi.ModelTable = undefined;
    table.passes = null;
    var binding = streamedBinding(&table, &FlagProbe.termsOnly);
    // GLM's shape (no prompt bill of its own): decode-billed by name.
    var glm = @import("../admission/bills_test.zig").glm5TestConfig();
    glm.plugin = &binding;
    try std.testing.expect(decodeBilled(&glm));
    try std.testing.expectEqual(decodeRoomOf(&glm), streamRoomDecodeAt(&glm, 64 << 30, 1 << 30));
    // Ling's shape (its prompt priced): decode-billed by name; the same bill on another model is not.
    table.bill = &FlagProbe.priced;
    var ling = try FlagCfg.init(&binding, "bailing_hybrid");
    defer ling.deinit();
    try std.testing.expect(decodeBilled(&ling.cfg));
    try std.testing.expect(!decodeBilled(&glm));
    ling.cfg.model_type = "toy_hybrid";
    try std.testing.expect(!decodeBilled(&ling.cfg));
    // The unnamed value 3 reads as by_name.
    table.bill = &FlagProbe.unnamed;
    try std.testing.expect(decodeBilled(&glm) and !decodeBilled(&ling.cfg));
}

test "driver: an older plugin's bill, sized before its flags, keeps the by-name decode rule" {
    var table: abi.ModelTable = undefined;
    table.passes = null;
    var binding = streamedBinding(&table, &FlagProbe.olderTerms);
    var glm = @import("../admission/bills_test.zig").glm5TestConfig();
    glm.plugin = &binding;
    try std.testing.expect(decodeBilled(&glm));
    table.bill = &FlagProbe.olderPriced;
    try std.testing.expect(!decodeBilled(&glm));
    var ling = try FlagCfg.init(&binding, "bailing_hybrid");
    defer ling.deinit();
    try std.testing.expect(decodeBilled(&ling.cfg));
    ling.cfg.model_type = "toy_hybrid";
    try std.testing.expect(!decodeBilled(&ling.cfg));
}

test "driver: a module-owned streamed plugin receives the configured KV precision in its load settings" {
    var cfg = ModelConfig{};
    cfg.legacy.caps.owns_decode_state = true;
    cfg.legacy.caps.streamed_weights = true;
    cfg.kv_quant_override = @import("../../../sdk/blocks/attention/kv_quant.zig").KVQuantConfig.affine(8);
    var buf: [256]u8 = undefined;
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, loadSettings(&buf, &cfg), .{});
    defer parsed.deinit();
    const value = parsed.value.object.get("kv_quant") orelse return error.MissingKvPrecision;
    try std.testing.expectEqualStrings("8", value.string);
}

/// Loads the served pack at `model_dir` (`config.plugin` set) and returns the shell that forwards through it.
pub fn load(io: std.Io, a: std.mem.Allocator, config: *ModelConfig, model_dir: []const u8, s: mlx.mlx_stream) !Transformer {
    return loadWithDist(io, a, config, model_dir, s, null);
}

/// `load` with explicit tensor-parallel collective hooks (`dist_ops`) for a worker rank.
pub fn loadWithDist(io: std.Io, a: std.mem.Allocator, config: *ModelConfig, model_dir: []const u8, s: mlx.mlx_stream, dist_ops: ?*const abi.DistOps) !Transformer {
    if (config.plugin == null) return error.NotPluginServed;
    if (!distributed.serves(model_dir) and dist_ops == null and !keepsAny(io, a, config.plugin.?, model_dir))
        return loadTensors(io, a, config, model_dir, s, model.Weights.init(a), false, dist_ops);
    return loadTensors(io, a, config, model_dir, s, try loadSplit(io, a, model_dir, config, null), true, dist_ops);
}

/// `load`; with `tower`, the vision tower's tensors load too and move into it (the engine's encoder reads them, the
/// plugin never sees them).
pub fn loadWith(io: std.Io, a: std.mem.Allocator, config: *ModelConfig, model_dir: []const u8, s: mlx.mlx_stream, tower: ?*model.Weights) !Transformer {
    if (config.plugin == null) return error.NotPluginServed;
    // A table that keeps none of the pack's tensors reads its own (`LoadCtx.weights` null). A pack the cluster serves
    // still loads here: the load plans its split.
    if (tower == null and !distributed.serves(model_dir) and !keepsAny(io, a, config.plugin.?, model_dir))
        return loadTensors(io, a, config, model_dir, s, model.Weights.init(a), false, null);
    return loadTensors(io, a, config, model_dir, s, try loadSplit(io, a, model_dir, config, tower), true, null);
}

/// Whether `b`'s table keeps a tensor the pack's index names (`WeightHooks.keep_key`); no hook, no index or a stale
/// one (it names no shard on disk): it does.
fn keepsAny(io: std.Io, a: std.mem.Allocator, b: *const plugin_config.Binding, model_dir: []const u8) bool {
    const keep = plugin_config.tableKeepKey(b.table) orelse return true;
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return true;
    defer dir.close(io);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const owners = weights_load.indexOwners(io, arena.allocator(), dir) orelse return true;
    if (owners.count() == 0) return true;
    var it = owners.keyIterator();
    while (it.next()) |k| if (keep(&b.parsed, .of(k.*))) return true;
    return false;
}

/// `load` over a tensor map the caller prepared (renamed or converted from the pack's own), which it hands over.
pub fn loadMap(io: std.Io, a: std.mem.Allocator, config: *ModelConfig, model_dir: []const u8, s: mlx.mlx_stream, map: model.Weights) !Transformer {
    if (config.plugin == null) {
        var m = map;
        m.deinit();
        return error.NotPluginServed;
    }
    return loadTensors(io, a, config, model_dir, s, map, true, null);
}

/// `lend`: the plugin is handed `map` (`LoadCtx.weights`), else null.
fn loadTensors(io: std.Io, a: std.mem.Allocator, config: *ModelConfig, model_dir: []const u8, s: mlx.mlx_stream, map: model.Weights, lend: bool, worker_dist: ?*const abi.DistOps) !Transformer {
    const b = config.plugin.?;
    var res = Resident.adopt(map);
    // The model holds its own references: the map's go once the plugin has read it.
    defer res.deinit();
    try quantizeHead(&res.weights, b, config, s);
    const src = res.source();
    var fs = try FsPackDir.open(io, model_dir);
    defer fs.close();
    const dir = fs.packDir();
    var why: abi.Verdict = .{};
    // A placeholder only the tokenizer names (RADIO's `<image>`) comes from the engine config, which read it.
    if (b.parsed.caps.images and b.parsed.placeholder_ids.image == 0) b.parsed.placeholder_ids.image = config.image_token_id;
    var settings_buf: [256]u8 = undefined;
    const ceiling = @import("../../../host/registry/memory_ceiling.zig").staticGpuMemoryCeiling();
    // A streamed bank's calibration applies only under this server's key; a key that cannot be read is none.
    const fit_key: ?[]u8 = if (b.parsed.caps.streamed_weights) @import("fit_key.zig").hostKey(a, io, fs.root, config, &dir) catch null else null;
    defer if (fit_key) |k| a.free(k);
    const grow = streamGrowAt(config, @import("../admission/context.zig").getEffectiveContextLength(config), growthStart(&dir, ceiling, fit_key));
    const ask = servedAsk(config);
    var grant: abi.ContextGrant = .{};
    const abi_span: abi.LayerSpan = if (config.dist_span) |sp| .{ .first = sp.start, .count = sp.len() } else .{};
    const tp_peer: ?*distributed.Peer = if (worker_dist == null and config.dist_shard != null and
        distributed.lockstepTensor(config, config.dist_shard.?.size) and distributed.serves(model_dir))
        if (distributed.peer()) |p| (if (p.mode == .tensor) p else null) else null
    else
        null;
    config.dist_tensor_slots = if (tp_peer) |p| p.tensor_slots else null;
    var rank0_dist: abi.DistOps = if (tp_peer) |p| distributed.tensorOps(&p.link, p.prefill_overlap) else undefined;
    const load_dist: ?*const abi.DistOps = worker_dist orelse if (tp_peer != null) &rank0_dist else null;
    const m = b.table.load(&.{
        .model_dir = abi.Str.of(model_dir),
        .dir = &dir,
        .parsed = &b.parsed,
        .settings_json = abi.Str.of(loadSettings(&settings_buf, config)),
        .span = if (config.dist_span != null) &abi_span else null,
        .stream = .{ .ctx = s.ctx },
        .stream_kind = .of(mlx.streamIsGpu(s)),
        .host = @import("../../../sdk/host_process.zig").process() catch null,
        .weights = if (lend) &src else null,
        .stream_room = streamRoom(config),
        .stream_room_decode = streamRoomDecode(config),
        .stream_grow_prompt = grow.prompt,
        .stream_grow_decode = grow.decode,
        .bank_fit_key = if (fit_key) |k| abi.Str.of(k) else .{},
        .gpu_ceiling_bytes = ceiling,
        .wired_margin_bytes = @import("../../../host/http/server.zig").serverState().wired_limit_margin_bytes,
        .pair_remote = if (config.dist_dsv41) |p| .{ .first = @intCast(p.lo), .count = @intCast(p.hi - p.lo) } else .{},
        .tp_rank = if (config.dist_shard) |sh| sh.rank else 0,
        .tp_size = if (config.dist_shard) |sh| sh.size else 0,
        .served_context = ask.tokens,
        .served_ask = ask.ask,
        .grant = &grant,
        .dist = load_dist,
        .memory_bound = @import("../admission/context.zig").memoryBound(config),
    }, &why) orelse {
        if (why.code == .too_large) {
            log.warn("[plugin] {s}: load refused: {s}\n", .{ b.table.name.slice(), why.why.slice() });
            return error.InsufficientMemory;
        }
        log.err("[plugin] {s}: load failed: {s}\n", .{ b.table.name.slice(), why.why.slice() });
        return if (std.mem.eql(u8, why.why.slice(), "MissingWeight")) error.MissingWeight else error.PluginLoadFailed;
    };
    errdefer b.table.unload(m);
    if (config.served) |r| {
        // The context the load serves is the owner's to confirm, before anything is built on it.
        const c = confirmGrant(r.*, b.parsed.caps, grant);
        r.* = c.record;
        if (c.unreported) log.warn("[plugin] {s}: it streams its weights but does not report the context it serves: serving the {d} tokens it was asked for. Update the plugin to report its served context (`Caps.served_context`, `LoadCtx.reportGrant`)\n", .{ b.table.name.slice(), r.tokens });
        if (r.state == .unservable) {
            owner.logDecided(b.table.name.slice(), r);
            return error.ContextUnservable;
        }
    }
    config.kv_attn_auto_crossover = b.table.cache.kvAttnAutoCrossover(&b.parsed);
    var xfm = try moduleShell(a, config.*, s);
    errdefer xfm.deinit();
    xfm.cache.deinit();
    xfm.cache = try KVCache.init(a, config.num_hidden_layers);
    xfm.cache.split_prefix_enabled = config.indexer_budget > 0;
    // A drafter embedding through the trunk's table re-applies its scale (`Transformer.emb_scale`, freed by deinit).
    // bf16, as the legacy load builds it: an f32 scalar promotes every bf16 row it multiplies.
    if (b.parsed.spec.embed_scale > 0) xfm.emb_scale = bf16Scalar(b.parsed.spec.embed_scale, s);
    // The shell's own context's recurrent entries (a slot brings its own), freed by `Transformer.deinit`.
    if (config.needsSsmEntries()) {
        const entries = try a.alloc(SSMCacheEntry, config.num_hidden_layers);
        for (entries) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
        xfm.ssm_entries = entries;
    }
    const caps = b.parsed.caps;
    // Drafters, an MTP head and a masked text encoder (LTX's, `Transformer.embedding`) read the trunk's table and head.
    const has_head = if (b.table.spec) |sp| sp.head != null else false;
    const trunk = (caps.dflash_capture or caps.prefill_mask or has_head) and adoptTrunkWeights(&xfm, b.table, m);
    if (trunk) try adoptRotations(&xfm, b.table, m);
    intree.lendTrunk(&xfm);
    xfm.dense_attn_proj = @import("../load/init.zig").denseAttnProj(&xfm.config, xfm.config.num_experts > 0, &res.weights);
    // The measured MTP cost surfaces fingerprint the trunk's projections, read off the pack's tensors as loaded.
    if (trunk) {
        const f = mtp_nax_profile.trunkFlags(&xfm.config, xfm.lm_head_w, .{ .weights = .{ .w = &res.weights, .prefix = xfm.config.weight_prefix } });
        xfm.mtp_uniform_affine_trunk = f.uniform;
        xfm.mtp_oqe_affine_trunk = f.oqe;
    }
    // The engine's row-exact sampling reads coverage off the config, measured over the pack as the legacy load does.
    if (trunk and xfm.config.rowExactArch()) {
        const gather_only: Array = if (xfm.lm_head_w.ctx == xfm.emb_w.ctx) .{ .ctx = null } else xfm.emb_w;
        xfm.config.row_exact_covered = firstRowExactMiss(.of(&xfm.config), &res.weights, gather_only) == null;
    }
    // An adapted model's delta matmuls pick their kernel by row count, so a verify row no longer reproduces serial
    // decode bit for bit: no row-exact claim, and no lane tiling (`tileLaneWeights`) under projections that read the
    // MLX layout.
    if (b.parsed.caps.lora and lora_stack.launchFor(model_dir).any()) xfm.config.row_exact_covered = false;
    const dist_peer: ?*distributed.Peer = tp_peer orelse
        if (config.dist_span != null and plugin_config.tableDist(b.table) != null and distributed.serves(model_dir))
            if (distributed.peer()) |p| (if (p.mode == .pipeline) p else null) else null
        else
            null;
    // Settled inside the load: a worker with another version of the plugin is refused, and whether the group drafts is
    // known before the drafter's setup and the first request read it.
    if (tp_peer) |p| {
        p.plugin = @import("fit_key.zig").pluginWord(b.table);
        if ((p.plugin != 0 or distributed.draftsNatively(config)) and !p.ready) try p.awaitReady();
    }
    // A sidecar drafts on rank zero alone, so it is none of the drafters `tensor_drafts` speaks for.
    const on_ranks = tp_peer != null and caps.tensor_drafts;
    const bound = try a.create(Bound);
    errdefer a.destroy(bound);
    bound.* = .{ .table = b.table, .model = m, .drafters = caps.dflash_capture and trunk and !on_ranks, .trunk = trunk };
    bind(bound, &b.parsed);
    xfm.plugin = bound;
    errdefer xfm.plugin = null;
    if (dist_peer) |p| joinGroup(&xfm, p);
    if ((tp_peer != null or worker_dist != null) and hostPrefixServes(&xfm)) {
        bound.host_prefix = try a.create(HostPrefix);
        bound.host_prefix.?.* = .{ .allocator = a, .s = s, .folds = rankFolds(caps, config) };
    }
    errdefer dropHostPrefix(bound, a);
    if (tp_peer) |p| {
        p.mirror_prefix = false;
        if (tensorPrefixCapable(&xfm)) {
            if (!p.ready) try p.awaitReady();
            p.mirror_prefix = p.workersSupportPrefix();
        }
        // Unlike a module's own hooks, these have nothing to do for a group that keeps no prompts.
        if (!p.mirror_prefix) dropHostPrefix(bound, a);
    }
    log.info("[plugin] {s} serves {s} ({d} layers)\n", .{ b.table.name.slice(), config.model_type, config.num_hidden_layers });
    return xfm;
}

/// Whether this rank can take a prompt's state from inside a step. A sliding layer's ring drops the rows a cut back to
/// that state would need.
fn rankFolds(caps: abi.Caps, config: *const ModelConfig) bool {
    return caps.folds_prompt_tail and !config.has_sliding_window and transformer_mod.verifyQmmNaxAvailable();
}

/// Rank zero's load joins `p`'s workers, whose READY says what each drafts with.
pub fn joinGroup(xfm: *const Transformer, p: *distributed.Peer) void {
    const b = xfm.plugin.?;
    p.native_drafts = p.tensor_slots != 0 and p.draftsAlike(distributed.draftWord(xfm));
    b.dist_peer = p;
}

/// Pooled embedding rows through the plugin's projection head (`EmbedHooks.project`), f32; a new reference.
pub fn embedProject(b: *const Bound, pooled: Array) !Array {
    const project = (b.table.embed orelse return error.NoEmbedProjection).project orelse return error.NoEmbedProjection;
    var out: abi.Array = .{};
    const v = project(b.model, .{ .ctx = pooled.ctx }, &out);
    if (!v.isOk()) {
        log.err("[plugin] {s}: projection failed: {s}\n", .{ b.table.name.slice(), v.why.slice() });
        return error.PluginProjectionFailed;
    }
    return .{ .ctx = out.ctx };
}

/// The trunk's embedding table and head, borrowed into the shell's `emb_*` / `lm_head_*` fields as the legacy shell
/// borrows them from its weights map, where the drafters read them; false when the table has no `trunk_weight` or it
/// refuses one (the model then serves without them).
fn adoptTrunkWeights(xfm: *Transformer, table: *const abi.ModelTable, m: *anyopaque) bool {
    const sp = table.spec orelse return false;
    const get = sp.trunk_weight orelse return false;
    const Dst = struct { which: abi.TrunkWeight, w: *Array, s: *Array, b: *Array };
    for ([_]Dst{
        .{ .which = .embed, .w = &xfm.emb_w, .s = &xfm.emb_s, .b = &xfm.emb_b },
        .{ .which = .head, .w = &xfm.lm_head_w, .s = &xfm.lm_head_s, .b = &xfm.lm_head_b },
    }) |d| {
        var w: quant_abi.Weight = .{};
        const v = get(m, d.which, &w);
        if (!v.isOk()) {
            log.warn("[plugin] {s}: trunk {t} refused ({s}): served without drafters\n", .{ table.name.slice(), d.which, v.why.slice() });
            for ([_]*Array{ &xfm.emb_w, &xfm.emb_s, &xfm.emb_b, &xfm.lm_head_w, &xfm.lm_head_s, &xfm.lm_head_b }) |x| x.* = .{ .ctx = null };
            return false;
        }
        for ([_]*Array{ d.w, d.s, d.b }, [_]abi.Array{ w.w, w.scales, w.biases }) |dst, src| dst.* = .{ .ctx = src.ctx };
    }
    return true;
}

/// A Hadamard pack's rotated table and head (`Weight.side`): the shell's registry binds their sign vectors, as the
/// legacy load's binds them, so the engine's readouts of a draft (`qmatmul` on the head) and its embedding
/// (`unrotateEmbedding`) take the rotated arm.
fn adoptRotations(xfm: *Transformer, table: *const abi.ModelTable, m: *anyopaque) !void {
    const get = table.spec.?.trunk_weight.?;
    for ([_]abi.TrunkWeight{ .embed, .head }, [_]Array{ xfm.emb_w, xfm.lm_head_w }) |which, w| {
        var tw: quant_abi.Weight = .{};
        if (!get(m, which, &tw).isOk() or tw.side.ctx == null) continue;
        const reg = xfm.rht orelse blk: {
            const r = try xfm.allocator.create(rht.Registry);
            r.* = .init(xfm.allocator, tw.block);
            xfm.rht = r;
            break :blk r;
        };
        const signs: Array = .{ .ctx = tw.side.ctx };
        const f = try rht.signsF32(signs, xfm.s);
        defer _ = mlx.mlx_array_free(f);
        try mlx.check(mlx.mlx_array_eval(f));
        try reg.register(w, signs, f);
        reg.bias_is_neg_scale = tw.flags & hadamard.NEG_SCALE != 0;
    }
}

fn dropHostPrefix(b: *Bound, a: std.mem.Allocator) void {
    const h = b.host_prefix orelse return;
    h.deinit();
    a.destroy(h);
    b.host_prefix = null;
}

pub fn unbind(b: *Bound, a: std.mem.Allocator) void {
    dropHostPrefix(b, a);
    b.table.unload(b.model);
    for (&b.seqs) |*q| q.tokens.deinit(std.heap.c_allocator);
    a.destroy(b);
}

/// The first `ForwardCtx` field a served forward has no hook for; null when it serves them all.
fn unservedFeature(xfm: *const Transformer, ctx: *const ForwardCtx) ?[]const u8 {
    if (ctx.stream_in != null) return "a pipeline rank's stream input";
    if (ctx.ablation != null and !(if (xfm.config.plugin) |pb| pb.parsed.caps.ablation else false)) return "directional ablation";
    if (ctx.prefill_mask_add != null and !(if (xfm.config.plugin) |pb| pb.parsed.caps.prefill_mask else false)) return "an additive prefill mask";
    if (ctx.tree != null and !(if (xfm.config.plugin) |pb| pb.parsed.caps.spec_tree else false)) return "a draft tree";
    if (ctx.key_pad_mask != null and !xfm.embedding_mode) return "a key padding mask";
    if (ctx.capture_stream_all != null) return "the hyper-connection stream";
    if (ctx.head_place != null) return "an MTP head placement";
    if (ctx.batch_slots != null) return "a batched GDN tick";
    return null;
}

/// The slot's first position for a forward at `base`: an M-RoPE slot's carries its delta unless the chunk ropes from
/// the table's angles (`table`), which never reads it.
fn ropePosition(ctx: *const ForwardCtx, base: usize, table: bool) u32 {
    if (table) return @intCast(base);
    const delta: i64 = if (ctx.mrope_pos != null) ctx.mrope_delta else 0;
    return @intCast(@as(i64, @intCast(base)) + delta);
}

/// A prompt chunk's M-RoPE cos/sin off the slot's position table, stacked `[2, 1, 1, rows, rope_dims]` in the
/// activation dtype (`Forward.mrope`); empty past the table, where the 1-D position carries the delta.
fn mropeAngles(xfm: *const Transformer, ctx: *const ForwardCtx, base: usize, rows: u32) !Array {
    if (ctx.mrope_pos == null or rows <= 1 or base + rows > ctx.mrope_total) return .{ .ctx = null };
    const m = &xfm.config.plugin.?.parsed.mrope;
    const rd: usize = m.rope_dims;
    const inv = m.inv_freq.slice();
    if (rd == 0 or inv.len != rd / 2) return error.PluginForwardUnsupported;
    const a = xfm.allocator;
    const sel = try a.alloc(u8, inv.len);
    defer a.free(sel);
    mrope.interleavedSelector(sel, m.sections);
    const buf = try a.alloc(f32, 2 * rows * rd);
    defer a.free(buf);
    mrope.fillCosSin(buf[0 .. rows * rd], buf[rows * rd ..], mropeContext(ctx), base, 1, rows, inv, sel, rd, m.mscale);
    const f = mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ 2, 1, 1, @intCast(rows), @intCast(rd) }, 5, .float32);
    defer _ = mlx.mlx_array_free(f);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, f, xfm.actDtype(), xfm.s));
    return out;
}

/// The engine's eval cadence for a forward of `rows` over `total_kv` keys (the legacy dense forward's).
pub fn evalEvery(cfg: *const ModelConfig, positions: Positions, rows: u32, total_kv: u64, kv_dequant: bool) u32 {
    if (!eval_cadence.prefillEvalCadenceApplies(@intCast(rows))) return 0;
    // A recurrent model's linear layers each hold a chunk-wide stream until the next point, as the admission bill counts.
    if (positions != .kv_step) return eval_cadence.prefillEvalCadenceFor(eval_cadence.PREFILL_EVAL_CADENCE_DEFAULT, cfg, rows, total_kv, kv_dequant);
    return eval_cadence.prefillEvalCadence(eval_cadence.EVAL_EVERY_N_LAYERS, cfg.head_dim, cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads, rows, total_kv, kv_dequant);
}

fn slotFor(xfm: *const Transformer, ctx: *const ForwardCtx) cache_ops.Slot {
    return .{ .kv = ctx.cache, .ssm = ctx.ssm_entries orelse &.{}, .packed_reads = ctx.kv_attn_fused, .packed_verify = ctx.kv_attn_verify_fused, .batched_append = xfm.batched_kv_append_override orelse true, .checkpoints = ctx.cp_sink };
}

pub fn freeOut(out: *const abi.ForwardOut, captured: []const abi.Array) void {
    for ([_]abi.Array{ out.logits, out.hidden, out.draft_probs }) |x| if (x.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = x.ctx });
    };
    for (captured) |x| if (x.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = x.ctx });
    };
}

/// A draft round never runs a feature the served plugin lacks: its forwards skip `unservedFeature`.
fn roundServes(xfm: *const Transformer, b: *Bound, ctx: *const ForwardCtx) !void {
    if (unservedFeature(xfm, ctx)) |what| {
        log.err("[plugin] {s}: {s} is not served on the plugin path yet\n", .{ b.table.name.slice(), what });
        return error.PluginForwardUnsupported;
    }
}

/// What an ablated forward hands the plugin (`abi.Forward.ablation`): a direction row, strength, key, cache share
/// and sites per slot, a layered slot's rows and read rows in a `[slots, R, hidden]` table; a slot without one gets
/// zeros at strength 0.
const Ablated = struct {
    abl: abi.Ablation = .{},
    strengths: [MAX_BATCH_ROWS]f32 = undefined,
    keys: [MAX_BATCH_ROWS]u64 = undefined,
    shared: [MAX_BATCH_ROWS]u8 = undefined,
    rows: [MAX_BATCH_ROWS]u32 = undefined,
    sites: [MAX_BATCH_ROWS]u8 = undefined,

    /// Null when no slot of the forward is ablated; else the table, valid until `deinit`.
    fn init(self: *Ablated, ctxs: []const *const ForwardCtx) !?*const abi.Ablation {
        const first = for (ctxs) |c| {
            if (c.ablation) |a| break a;
        } else return null;
        const n = ctxs.len;
        const hidden = first.hidden();
        if (n > MAX_BATCH_ROWS or hidden == 0) return error.PluginForwardUnsupported;
        // The deepest layered slot sets the table's rows; 0 = the plain `[slots, hidden]` table.
        var depth: usize = 0;
        for (ctxs) |c| if (c.ablation) |a| {
            depth = @max(depth, a.rows);
        };
        const per = @max(depth, 1) * hidden;
        const a_ = std.heap.c_allocator;
        const w = try a_.alloc(f32, n * per);
        defer a_.free(w);
        const q = try a_.alloc(f32, if (depth > 0) n * per else 0);
        defer a_.free(q);
        @memset(w, 0);
        @memset(q, 0);
        for (ctxs, 0..) |c, i| {
            const a = c.ablation orelse {
                self.strengths[i] = 0;
                self.keys[i] = 0;
                self.shared[i] = 0;
                self.rows[i] = 0;
                self.sites[i] = 0;
                continue;
            };
            if (a.hidden() != hidden or (a.rows > 0 and a.read.len != a.direction.len)) return error.PluginForwardUnsupported;
            @memcpy(w[i * per ..][0..a.direction.len], a.direction);
            if (depth > 0) @memcpy(q[i * per ..][0..a.direction.len], if (a.rows > 0) a.read else a.direction);
            self.strengths[i] = a.strength;
            self.keys[i] = a.key;
            self.shared[i] = @intFromBool(a.prefix == .shared);
            self.rows[i] = a.rows;
            self.sites[i] = a.sites;
        }
        const shape3 = [_]c_int{ @intCast(n), @intCast(@max(depth, 1)), @intCast(hidden) };
        const shape = if (depth > 0) shape3[0..] else &[_]c_int{ @intCast(n), @intCast(hidden) };
        const dirs = mlx.mlx_array_new_data(w.ptr, shape.ptr, @intCast(shape.len), .float32);
        if (dirs.ctx == null) return error.OutOfMemory;
        self.abl = .{
            .directions = .{ .ctx = dirs.ctx },
            .strengths = .of(self.strengths[0..n]),
            .keys = .of(self.keys[0..n]),
            .shared = .of(self.shared[0..n]),
            .sites = .of(self.sites[0..n]),
        };
        if (depth > 0) {
            const reads = mlx.mlx_array_new_data(q.ptr, shape.ptr, @intCast(shape.len), .float32);
            if (reads.ctx == null) return error.OutOfMemory;
            self.abl.reads = .{ .ctx = reads.ctx };
            self.abl.rows = .of(self.rows[0..n]);
        }
        return &self.abl;
    }

    /// Idempotent: safe on a table that was never built and on a second call.
    fn deinit(self: *Ablated) void {
        if (self.abl.directions.ctx) |ctx| {
            _ = mlx.mlx_array_free(.{ .ctx = ctx });
            self.abl.directions = .{};
        }
        if (self.abl.reads.ctx) |ctx| {
            _ = mlx.mlx_array_free(.{ .ctx = ctx });
            self.abl.reads = .{};
        }
    }
};

/// Rank 0 pipeline forward through `dist.serve`:
///   Stage 1 (pre-hop): embed + local layers -> `[B, S, H]` hidden
///   Ring hop: `hopper.hop(hidden, offset)` -> final `[B, S, H]` hidden from rank N-1
///   Stage 3 (post-hop): final norm + head on returned hidden -> logits (and hidden if asked)
fn forwardDistPipeline(
    table: *const abi.ModelTable,
    m: *anyopaque,
    dist: *const abi.DistHooks,
    f: *const abi.Forward,
    offset: usize,
    hopper: anytype,
    out: *abi.ForwardOut,
    captured: []abi.Array,
) !void {
    var f_pre = f.*;
    f_pre.embeds = .{};
    f_pre.hidden_in = .{};
    f_pre.want_hidden = true;
    f_pre.logits = .none;
    var out_pre: abi.ForwardOut = .{ .captured = out.captured };
    const v_pre = dist.serve(m, &f_pre, &out_pre);
    if (!v_pre.isOk()) {
        freeOut(&out_pre, captured);
        log.err("[plugin] {s}: dist pre-hop forward failed: {s}\n", .{ table.name.slice(), v_pre.why.slice() });
        return if (v_pre.code == .too_large) error.PromptPastServedContext else error.PluginForwardFailed;
    }
    if (out_pre.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out_pre.logits.ctx });
    if (out_pre.draft_probs.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out_pre.draft_probs.ctx });
    const h_pre: Array = .{ .ctx = out_pre.hidden.ctx };
    const empty_out: abi.ForwardOut = .{};
    if (h_pre.ctx == null or mlx.getShape(h_pre).len != 3) {
        if (h_pre.ctx != null) _ = mlx.mlx_array_free(h_pre);
        freeOut(&empty_out, captured);
        log.err("[plugin] {s}: dist pre-hop forward returned no 3-D hidden rows\n", .{table.name.slice()});
        return error.PluginForwardFailed;
    }
    // Nothing reads this chunk's result: the workers fill their caches and rank 0 goes on to the next chunk.
    if (f.logits == .none and !f.want_hidden and f.mode == .prefill and f.capture_layers.len == 0) {
        defer _ = mlx.mlx_array_free(h_pre);
        hopper.feedOnly(h_pre, offset) catch |err| {
            freeOut(&empty_out, captured);
            return err;
        };
        out.owed = out_pre.owed;
        return;
    }
    const h_back = blk: {
        defer _ = mlx.mlx_array_free(h_pre);
        break :blk hopper.hop(h_pre, offset) catch |err| {
            freeOut(&empty_out, captured);
            return err;
        };
    };
    defer if (h_back.ctx != null) {
        _ = mlx.mlx_array_free(h_back);
    };
    if (h_back.ctx == null) {
        freeOut(&empty_out, captured);
        log.err("[plugin] {s}: dist hop returned no hidden rows\n", .{table.name.slice()});
        return error.PluginForwardFailed;
    }

    var f_post = f.*;
    f_post.embeds = .{};
    f_post.ids = .{};
    f_post.tokens = .{};
    f_post.hidden_in = .{ .ctx = h_back.ctx };
    f_post.capture_layers = .{};
    var out_post: abi.ForwardOut = .{};
    const v_post = dist.serve(m, &f_post, &out_post);
    if (!v_post.isOk()) {
        freeOut(&out_post, captured);
        log.err("[plugin] {s}: dist post-hop forward failed: {s}\n", .{ table.name.slice(), v_post.why.slice() });
        return if (v_post.code == .too_large) error.PromptPastServedContext else error.PluginForwardFailed;
    }
    if (f_post.logits != .none and out_post.logits.ctx == null) {
        freeOut(&out_post, captured);
        log.err("[plugin] {s}: dist post-hop forward returned no logits\n", .{table.name.slice()});
        return error.PluginForwardFailed;
    }
    out.logits = out_post.logits;
    out.hidden = out_post.hidden;
    out.draft_probs = out_post.draft_probs;
    out.owed = out_pre.owed;
}

/// Rank 0 tensor-parallel forward: broadcasts the step's tokens/position/mode to every worker rank, then runs
/// `table.forward` in lockstep over the group's JACCL collectives (capturing rank 0's `capture_layers` for DFlash/DSpark).
fn forwardDistTensor(
    a: std.mem.Allocator,
    config: *const ModelConfig,
    b: *Bound,
    f: *const abi.Forward,
    token_ids: Array,
    peer: *distributed.Peer,
    out: *abi.ForwardOut,
    captured: []abi.Array,
    s: mlx.mlx_stream,
) !void {
    const n: usize = @intCast(f.rows);
    var stack_toks: [256]u32 = undefined;
    const toks: []u32 = if (n <= stack_toks.len) stack_toks[0..n] else try a.alloc(u32, n);
    defer if (n > stack_toks.len) a.free(toks);

    var ids_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids_i32);
    if (mlx.mlx_array_dtype(token_ids) == .int32) {
        try mlx.check(mlx.mlx_array_set(&ids_i32, token_ids));
    } else {
        try mlx.check(mlx.mlx_astype(&ids_i32, token_ids, .int32, s));
    }
    try mlx.check(mlx.mlx_array_eval(ids_i32));
    const ptr = mlx.mlx_array_data_int32(ids_i32) orelse return error.PluginForwardFailed;
    for (0..n) |i| toks[i] = @intCast(ptr[i]);

    var f_tp = f.*;
    f_tp.tokens = .of(toks);
    f_tp.ids = .{};
    // The drain below evaluates the step at once: host work deferred past it would land after its reads.
    f_tp.defer_host = false;
    if (f_tp.logits == .none) f_tp.want_hidden = true;
    var media: Array = .{};
    defer if (media.ctx != null) {
        _ = mlx.mlx_array_free(media);
    };
    if (f.media.ctx != null) {
        if (!config.caps().tensor_media) return error.PluginForwardUnsupported;
        // A slot keeps its request's rows through decode, where no token takes one.
        if (f.prefill) media = try stepMediaRows(config, toks, .{ .ctx = f.media.ctx }, f.media_offset, s);
        f_tp.media = .{ .ctx = media.ctx };
        f_tp.media_offset = 0;
    }
    try callTensor(b, peer, &f_tp, out, captured);
}

/// The rows of the request's `[1, n, hidden]` media from `offset` on that this step's placeholders take, `[1, k, hidden]`
/// (the caller frees); null without a placeholder. Evaluated here: a tower that fails does so before a worker has the step.
fn stepMediaRows(config: *const ModelConfig, toks: []const u32, media: Array, offset: usize, s: mlx.mlx_stream) !Array {
    const k = @import("../generate.zig").countSpliceRows(@ptrCast(toks), config.image_token_id, config.audio_token_id, config.video_token_id);
    if (k == 0) return .{};
    const sh = mlx.getShape(media);
    if (sh.len != 3 or sh[0] != 1 or sh[2] != config.hidden_size or offset + k > sh[1]) return error.PluginForwardUnsupported;
    return @import("../../../sdk/bases/tp.zig").sliceAxisMaterialized(media, 1, @intCast(offset), @intCast(offset + k), s);
}

pub fn callTensor(b: *const Bound, peer: ?*distributed.Peer, f: *const abi.Forward, out: *abi.ForwardOut, captured: []abi.Array) !void {
    if (peer) |p| try distributed.broadcastPluginTpStep(p, f);
    if (b.host_prefix) |h| if (f.slots.len == 1) h.reach(f.slots.slice()[0], @ptrCast(@alignCast(f.caches.slice()[0].?)), f.positions.slice()[0]);
    // The workers are in this step now: a failure here can strand them in a collective.
    errdefer if (peer) |p| if (p.endsByBell()) p.breakTensorLink();
    var step = f.*;
    var past: HostPrefix.Fold = undefined;
    const folded = if (b.host_prefix) |h| h.folds and f.slots.len == 1 and h.fold(&step, &past) else false;
    const v = b.table.forward(b.model, &step, out);
    if (folded) b.host_prefix.?.keep(&past, v.isOk());
    if (!v.isOk()) {
        freeOut(out, captured);
        log.err("[plugin] {s}: dist tensor forward failed: {s}\n", .{ b.table.name.slice(), v.why.slice() });
        return if (v.code == .too_large) error.PromptPastServedContext else error.PluginForwardFailed;
    }
    errdefer freeOut(out, captured);
    // Always drain this step's collectives before returning so rank 0 never broadcasts the next OP_PLUGIN_TP
    // (or drops an unused warmup/prefill logits tensor) while workers are still inside this step's all_sum.
    {
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        if (out.logits.ctx != null) _ = mlx.mlx_vector_array_append_value(eval_vec, .{ .ctx = out.logits.ctx });
        if (out.hidden.ctx != null) _ = mlx.mlx_vector_array_append_value(eval_vec, .{ .ctx = out.hidden.ctx });
        for (captured) |c| if (c.ctx != null) {
            _ = mlx.mlx_vector_array_append_value(eval_vec, .{ .ctx = c.ctx });
        };
        if (mlx.mlx_vector_array_size(eval_vec) > 0) try mlx.check(mlx.mlx_eval(eval_vec));
    }
}

/// One row's built `Forward` plus the bookkeeping its settle needs. `forward` builds one;
/// `forwardPrefillGroup` builds one per row through the same code, so a group row is exactly the
/// solo forward for that slot — a field added here reaches both paths at once.
const RowBuild = struct {
    f: abi.Forward = .{ .mode = .decode, .rows = 0, .tokens = .{} },
    rows: u32 = 0,
    base: usize = 0,
    head: bool = false,
    drops: bool = false,
    module: bool = false,
    adopted: u32 = 0,
    angles: Array = .{},
    slot_ids: [1]u32 = undefined,
    positions: [1]u32 = undefined,
    handles: [1]abi.Handle = undefined,
    /// The cache slot itself: its handle is `@ptrCast(self)`, so it must live in the row
    /// (a buildRow local would dangle by the time the table reads it).
    slot: cache_ops.Slot = undefined,
    offload: ?abi.Offload = null,
    captured: [64]abi.Array = undefined,
    n_captured: usize = 0,
    /// This row's own ablation table (group rows each carry one slot, so each needs a one-row
    /// table — a shared multi-row table would misindex every member after the first).
    ablated: Ablated = .{},
};

/// The flag a forward may poll to stop early. None on a paired rank: leaving a forward mid-way strands the peer
/// in the next exchange.
fn cancelPtr(b: *const Bound, ctx: *const ForwardCtx) ?*const u8 {
    if (b.dist_peer != null) return null;
    return if (ctx.cancel_flag) |cf| @ptrCast(&cf.raw) else null;
}

/// Builds `row`'s `Forward` for `ctx` over `token_ids` (shape `[1, rows]`, checked by the caller),
/// exactly as `forward` builds its one row. `progress_allowed` is false on the group path: the
/// prompt-progress pointer is per-solo-forward accounting, and a group call has no single reader.
/// Does not clear `ctx.adopt_slot` (recorded in `row.adopted`); callers clear once every row built.
fn buildRow(xfm: *Transformer, b: *Bound, ctx: *ForwardCtx, token_ids: Array, ablation: ?*const abi.Ablation, progress_allowed: bool, row: *RowBuild) !void {
    if (unservedFeature(xfm, ctx)) |what| {
        log.err("[plugin] {s}: {s} is not served on the plugin path yet\n", .{ b.table.name.slice(), what });
        return error.PluginForwardUnsupported;
    }
    const sh = mlx.getShape(token_ids);
    const rows: u32 = @intCast(sh[1]);
    row.slot = slotFor(xfm, ctx);
    row.handles = .{row.slot.handle()};
    row.slot_ids = .{settle.slotId(b, ctx)};
    const base = positionOf(b, ctx);
    row.angles = try mropeAngles(xfm, ctx, base, rows);
    errdefer if (row.angles.ctx != null) {
        _ = mlx.mlx_array_free(row.angles);
    };
    row.positions = .{ropePosition(ctx, base, row.angles.ctx != null)};
    // A capturing forward leaves each recurrent row's state for the partial-accept rollback (`Ctx.capture_spec`).
    const capture = ctx.capture_ssm_seq and ctx.ssm_entries != null;
    const head = !(ctx.skip_lm_head or xfm.embedding_mode);
    // Module-owned state (`Caps.owns_decode_state`): the cache is never appended to, its step is the position, and
    // only a verify reads more than the last row's logits.
    const module = if (xfm.config.plugin) |pb| pb.parsed.caps.owns_decode_state else false;
    // A prompt forward read at most at its last row asks a `Caps.prompt_last_row` model for that row alone.
    const last_row = module or (ctx.last_row_logits and (if (xfm.config.plugin) |pb| pb.parsed.caps.prompt_last_row else false));
    const ids: []const u32 = if (ctx.capture_layers) |cl| cl.ids else &.{};
    if (ids.len > row.captured.len) return error.PluginForwardUnsupported;
    @memset(row.captured[0..ids.len], .{});
    row.n_captured = ids.len;
    const mode: abi.Mode = if (capture) .verify else if (rows == 1) .decode else if (ctx.spec_verify) .verify else .prefill;
    // The ANE prefill programs (`--ane-prefill`) serve prompt chunks only.
    row.offload = if (mode == .prefill and xfm.ane_prefill != null) xfm.aneOffload() else null;
    const want_hidden = !head or ctx.capture_hidden != null or ctx.capture_hidden_all != null;
    // A pipeline's cache-only chunk never reads its result, so it never waits for the ring's return (`forwardDistPipeline`).
    const pipelined = if (b.dist_peer) |p| p.mode == .pipeline else false;
    const drop_logits = head and ctx.no_logits and (module or pipelined) and !capture and !ctx.spec_verify and !want_hidden;
    row.*.rows = rows;
    row.base = base;
    row.head = head;
    row.drops = drop_logits;
    row.module = module;
    row.adopted = if (ctx.prefill) ctx.adopt_slot else 0;
    row.f = .{
        .mode = mode,
        .row_exact = xfm.config.dflash_bound,
        .logits = if (!head or drop_logits) .none else if (last_row and !capture and !ctx.spec_verify) .last_row else .all_rows,
        .want_hidden = want_hidden,
        .rows = rows,
        .tokens = .{},
        .ids = .{ .ctx = token_ids.ctx },
        .slots = .of(&row.slot_ids),
        .positions = .of(&row.positions),
        .caches = .of(&row.handles),
        .capture_layers = .of(ids),
        .defer_host = ctx.ple_defer,
        .media = .{ .ctx = if (ctx.vision_embeddings) |ve| ve.ctx else null },
        .media_offset = @intCast(ctx.vision_splice_offset),
        .mrope = .{ .ctx = row.angles.ctx },
        .cache_ops = &cache_ops.ops,
        .eval_every = evalEvery(&xfm.config, b.positions, rows, base + rows, ctx.cache.config.scheme != .off),
        .offload = if (row.offload) |*o| o else null,
        .tree = if (ctx.tree) |t| .{
            .table = .{ .ctx = t.parents.ctx },
            .depth = .{ .ctx = t.attn.depth.ctx },
            .path = .{ .ctx = t.attn.path.ctx },
            .max_depth = t.attn.max_depth,
        } else .{},
        .pipeline_every = ctx.pipeline_build,
        .mask_add = .{ .ctx = if (ctx.prefill_mask_add) |m| m.ctx else null },
        .embeds = .{ .ctx = if (ctx.step_embeds) |e| e.ctx else null },
        .progress = if (!progress_allowed or mode != .prefill) null else if (ctx.prefill_progress) |p| &p.raw else null,
        .ablation = ablation,
        .prompt_spans = if (mode == .prefill) .of(ctx.prompt_spans) else .{},
        .ssm_checkpoints = if (mode == .prefill) .of(ctx.ssm_cp_positions) else .{},
        .prefill = ctx.prefill,
        .adopt_slot = row.adopted,
        .adopt_len = if (ctx.prefill) ctx.adopt_len else 0,
        .adapter_id = ctx.adapter_id,
        .glp = ctx.glp,
        .cancel = if (!progress_allowed or mode != .prefill) null else cancelPtr(b, ctx),
    };
}

/// Settles one built row after a successful call wrote `out`: retained-slot release, step advance,
/// captures, and the logits reshape — what `forward` returns for that row, owned by the caller.
/// On error the row's own logits/hidden are freed here; rows not yet settled stay the caller's to free.
fn settleRow(xfm: *Transformer, b: *Bound, ctx: *ForwardCtx, row: *RowBuild, out: *abi.ForwardOut) !Array {
    if (row.adopted != 0) b.clearRetainedSlot(row.adopted);
    // A `.kv_step` slot advances it too, as the legacy layered forward did: MiMo's MTP rollback truncates from it.
    ctx.moe_seq_offset.* += row.rows;
    if (row.module) ctx.cache.step += row.rows;
    if (row.f.defer_host) ctx.plugin_owed = out.owed;
    const hidden: Array = .{ .ctx = out.hidden.ctx };
    defer if (hidden.ctx != null) {
        _ = mlx.mlx_array_free(hidden);
    };
    const logits: Array = .{ .ctx = out.logits.ctx };
    defer if (logits.ctx != null) {
        _ = mlx.mlx_array_free(logits);
    };
    if (ctx.capture_layers) |cl| for (cl.out, row.captured[0..row.n_captured]) |*dst, x| {
        _ = mlx.mlx_array_set(dst, .{ .ctx = x.ctx });
        _ = mlx.mlx_array_free(.{ .ctx = x.ctx });
    };
    if (ctx.capture_hidden) |target| {
        const hs = mlx.getShape(hidden);
        var last = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&last, hidden, &[_]c_int{ 0, hs[1] - 1, 0 }, 3, &[_]c_int{ hs[0], hs[1], hs[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, xfm.s));
        _ = mlx.mlx_array_set(target, last);
        _ = mlx.mlx_array_free(last);
    }
    if (ctx.capture_hidden_all) |target| _ = mlx.mlx_array_set(target, hidden);
    if (!row.head) {
        // An `.ok` that wrote no hidden rows is a plugin that serves none: fail here, not as an empty array downstream.
        if (hidden.ctx == null) {
            log.err("[plugin] {s}: forward returned no hidden rows\n", .{b.table.name.slice()});
            return error.PluginForwardUnsupported;
        }
        var h = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&h, hidden);
        return h;
    }
    if (row.drops) return mlx.mlx_array_new();
    var shaped = mlx.mlx_array_new();
    const out_rows: c_int = if (row.f.logits == .last_row) 1 else @intCast(row.rows);
    try mlx.check(mlx.mlx_reshape(&shaped, logits, &[_]c_int{ 1, out_rows, -1 }, 3, xfm.s));
    return shaped;
}

/// `forwardWith` for a served model: logits `[1, rows, vocab]` as the legacy forward returns them (the final-normed
/// hidden instead under `skip_lm_head`), with the capture targets `ctx` names filled.
pub fn forward(xfm: *Transformer, b: *Bound, ctx: *ForwardCtx, token_ids: Array) !Array {
    if (unservedFeature(xfm, ctx)) |what| {
        log.err("[plugin] {s}: {s} is not served on the plugin path yet\n", .{ b.table.name.slice(), what });
        return error.PluginForwardUnsupported;
    }
    const sh = mlx.getShape(token_ids);
    if (sh.len != 2) return error.PluginForwardUnsupported;
    if (xfm.embedding_mode and (sh[0] > 1 or ctx.key_pad_mask != null)) return forwardEncoderBatch(xfm, b, ctx, token_ids);
    if (sh[0] != 1) return error.PluginForwardUnsupported;
    var ablated: Ablated = .{};
    defer ablated.deinit();
    const ablation = try ablated.init(&.{ctx});
    var row: RowBuild = .{};
    try buildRow(xfm, b, ctx, token_ids, ablation, true, &row);
    defer if (row.angles.ctx != null) {
        _ = mlx.mlx_array_free(row.angles);
    };
    if (ctx.prefill) ctx.adopt_slot = 0;
    var out: abi.ForwardOut = .{ .captured = &row.captured };
    if (b.dist_peer) |peer| {
        intree.enter(ctx);
        defer intree.leave();
        if (peer.mode == .tensor) {
            try forwardDistTensor(xfm.allocator, &xfm.config, b, &row.f, token_ids, peer, &out, row.captured[0..row.n_captured], xfm.s);
        } else if (plugin_config.tableDist(b.table)) |dist| {
            try forwardDistPipeline(b.table, b.model, dist, &row.f, row.base, peer, &out, row.captured[0..row.n_captured]);
        } else {
            return error.DistArchUnsupported;
        }
    } else {
        intree.enter(ctx);
        const v = b.table.forward(b.model, &row.f, &out);
        intree.leave();
        if (!v.isOk()) {
            freeOut(&out, row.captured[0..row.n_captured]);
            if (std.mem.eql(u8, v.why.slice(), "Cancelled")) return error.Cancelled;
            log.err("[plugin] {s}: forward failed: {s}\n", .{ b.table.name.slice(), v.why.slice() });
            // A prompt past what the model serves is the request's to fix: the host answers it as the overflow 400.
            return if (v.code == .too_large) error.PromptPastServedContext else error.PluginForwardFailed;
        }
    }
    return settleRow(xfm, b, ctx, &row, &out);
}

/// The slots one plugin prefill group carries: the engine's widest batch (`MAX_BATCH_ROWS`).
pub const max_prefill_group = MAX_BATCH_ROWS;

/// Several slots' prompt spans as one plugin call (`Caps.batches_prefill`): each ctx's span is
/// carried exactly as `forward` would carry it alone (the shared `buildRow`/`settleRow`), and
/// `ModelTable.forward_group` runs them together. `logits_out[k]` receives what `forward` returns
/// for row k (the caller owns it); the ctx captures are filled in place.
pub fn forwardPrefillGroup(xfm: *Transformer, ctxs: []const *ForwardCtx, token_ids: []const Array, logits_out: []Array) !void {
    const b = xfm.plugin orelse return error.PluginForwardUnsupported;
    const forward_group = b.table.forwardGroupOf() orelse return error.PluginForwardUnsupported;
    const n = ctxs.len;
    if (n == 0 or n > max_prefill_group or token_ids.len != n or logits_out.len != n) return error.PluginForwardUnsupported;
    if (b.dist_peer != null) return error.PluginForwardUnsupported;
    var builds: [max_prefill_group]RowBuild = @splat(.{});
    var fs: [max_prefill_group]abi.Forward = undefined;
    var outs: [max_prefill_group]abi.ForwardOut = @splat(.{});
    var built: usize = 0;
    // Angles are freed here for built rows; every row's ablation table is freed by the defer
    // below, on success and on every error path (a per-iteration errdefer covers only its own
    // iteration, so earlier rows would leak on a later row's failure).
    errdefer for (builds[0..built]) |*row| {
        if (row.angles.ctx != null) _ = mlx.mlx_array_free(row.angles);
    };
    defer for (builds[0..n]) |*row| row.ablated.deinit();
    for (ctxs, token_ids, 0..) |ctx, ids, k| {
        const sh = mlx.getShape(ids);
        if (sh.len != 2 or sh[0] != 1 or sh[1] <= 0) return error.PluginForwardUnsupported;
        // What a group row cannot carry (the solo path serves these itself): refuse before any work.
        if (ctx.capture_layers != null or ctx.mrope_pos != null or ctx.prefill_mask_add != null) return error.PluginForwardUnsupported;
        if (ctx.step_embeds != null or ctx.vision_embeddings != null or ctx.tree != null) return error.PluginForwardUnsupported;
        if (ctx.spec_verify or ctx.ple_defer or xfm.embedding_mode) return error.PluginForwardUnsupported;
        const row_ablation = try builds[k].ablated.init(&.{ctx});
        try buildRow(xfm, b, ctx, ids, row_ablation, false, &builds[k]);
        fs[k] = builds[k].f;
        built = k + 1;
    }
    for (ctxs) |ctx| {
        if (ctx.prefill) ctx.adopt_slot = 0;
    }
    intree.enterBatch(ctxs);
    const v = forward_group(b.model, &fs, &outs, @intCast(n));
    intree.leaveBatch();
    for (builds[0..n]) |*row| {
        if (row.angles.ctx != null) {
            _ = mlx.mlx_array_free(row.angles);
            row.angles = .{};
        }
    }
    if (!v.isOk()) {
        for (outs[0..n]) |*o| freeOut(o, &.{});
        log.err("[plugin] {s}: group forward failed: {s}\n", .{ b.table.name.slice(), v.why.slice() });
        return if (v.code == .too_large) error.PromptPastServedContext else error.PluginForwardFailed;
    }
    // Settle into a scratch array first: a settle failure frees the rows already settled and the
    // rows not yet reached, and hands the caller nothing.
    var results: [max_prefill_group]Array = @splat(.{});
    for (ctxs, 0..) |ctx, k| {
        results[k] = settleRow(xfm, b, ctx, &builds[k], &outs[k]) catch |e| {
            for (results[0..k]) |r| {
                if (r.ctx != null) _ = mlx.mlx_array_free(r);
            }
            for (outs[k + 1 .. n]) |*o| freeOut(o, &.{});
            return e;
        };
    }
    for (results[0..n], 0..) |r, k| logits_out[k] = r;
}

/// The served model's own block drafter (`SpecHooks.native_drafter`), null without one, or where a rank of its tensor
/// group does not draft alike.
pub fn nativeDrafter(xfm: *const Transformer) ?*const abi.NativeDrafter {
    const b = xfm.plugin orelse return null;
    if (boundPeer(b)) |p| if (!p.native_drafts) return null;
    const spec = b.table.spec orelse return null;
    if (spec.size < @offsetOf(abi.SpecHooks, "native_drafter") + @sizeOf(?*const abi.NativeDrafter)) return null;
    return spec.native_drafter;
}

/// Tells the served model its load is ready (`ModelTable.ready`): after the load's own requests, before it serves.
pub fn ready(xfm: *const Transformer) void {
    const b = xfm.plugin orelse return;
    if (b.table.readyOf()) |f| f(b.model);
}

/// The bytes the served model holds fewer than its pack's shards (`ModelTable.shed_bytes`); 0 for one that sheds none.
pub fn shedBytes(xfm: *const Transformer) u64 {
    const b = xfm.plugin orelse return 0;
    const f = b.table.shedOf() orelse return 0;
    return f(b.model);
}

/// The draft stages of the served model's native drafter (`SpecFacts.native_stages`); 0 without one.
pub fn nativeStages(xfm: *const Transformer) u32 {
    const nd = nativeDrafter(xfm) orelse return 0;
    if (nd.size >= @offsetOf(abi.NativeDrafter, "active") + @sizeOf(?*const fn (*anyopaque) callconv(.c) bool))
        if (nd.active) |f| if (!f(xfm.plugin.?.model)) return 0;
    return xfm.config.plugin.?.parsed.spec.native_stages;
}

/// What a native round is asked: the drafts it may keep at most (`cap`), the request's stop ids, drafts to verify in
/// place of the drafter's (`copy`, `Forward.draft_ids`; empty = the drafter drafts), the law a sampled round draws its
/// drafts from, the round's ms by the drafts it verifies (`Forward.round_ms`; empty = not timed), and the request's sampling
/// filter for `step_group`.
pub const RoundAsk = struct {
    cap: u32,
    stops: []const u32 = &.{},
    copy: []const u32 = &.{},
    law: ?DraftLaw = null,
    round_ms: []const f32 = &.{},
    top_k: u32 = 0,
    top_p: f32 = 1.0,
    min_p: f32 = 0.0,
};

/// Whether the served model's native drafter drafts every round (`NativeDrafter.every_round`): no round policy.
pub fn nativeEveryRound(xfm: *const Transformer) bool {
    const nd = nativeDrafter(xfm) orelse return false;
    return nd.size >= @offsetOf(abi.NativeDrafter, "every_round") + @sizeOf(bool) and nd.every_round;
}

/// One native drafter round from the committed token `t1` (`NativeDrafter.step`); the model's state,
/// `ctx.cache.step` and `ctx.moe_seq_offset` move to the round's position.
pub fn nativeRound(xfm: *Transformer, ctx: *ForwardCtx, t1: u32, ask: RoundAsk) !abi.Round {
    const b = xfm.plugin.?;
    const peer = boundPeer(b);
    if (ctx.ablation != null) try roundServes(xfm, b, ctx);
    const nd = nativeDrafter(xfm).?;
    const tokens = [_]u32{t1};
    const slot_ids = [_]u32{settle.slotId(b, ctx)};
    const pos = [_]u32{@intCast(positionOf(b, ctx))};
    var ablated: Ablated = .{};
    defer ablated.deinit();
    // A drafter on the engine's caches (not module-owned state) verifies and commits through them.
    var slot = slotFor(xfm, ctx);
    const handles = [_]abi.Handle{slot.handle()};
    const f: abi.Forward = .{
        .mode = .decode,
        .rows = 1,
        .tokens = .of(&tokens),
        .slots = .of(&slot_ids),
        .positions = .of(&pos),
        .caches = .of(&handles),
        .cache_ops = &cache_ops.ops,
        .accept_cap = ask.cap,
        .suppress_mask = .{ .ctx = if (xfm.suppress_mask) |m| m.ctx else null },
        .ablation = try ablated.init(&.{ctx}),
        .adapter_id = ctx.adapter_id,
        .glp = ctx.glp,
        .stop_ids = .of(ask.stops),
        .draft_ids = .of(ask.copy),
        .round_ms = .of(ask.round_ms),
        .settles_round = true,
    };
    var out: abi.ForwardOut = .{};
    if (peer) |p| try distributed.broadcastPluginTpDraft(p, .step, &.{f});
    errdefer if (peer) |p| p.breakTensorLink();
    intree.enter(ctx);
    const v = nd.step(b.model, &f, &out);
    intree.leave();
    if (!v.isOk()) {
        log.err("[plugin] {s}: draft round failed: {s}\n", .{ b.table.name.slice(), v.why.slice() });
        return error.PluginForwardFailed;
    }
    if (out.round.n == 0 or out.round.n > abi.max_round_tokens) return error.PluginForwardFailed;
    try settleNativeRound(xfm, ctx, pos[0], out.round.n, out.round.position);
    if (peer) |p| try distributed.broadcastPluginTpCommit(p, &.{out.round});
    return out.round;
}

/// A finished slot's sequence (its prompt, then what it generated), kept for a native drafter: the next request that
/// repeats it can continue the drafter's state (`adoptFor`). The oldest record goes first.
pub fn noteSequence(xfm: *Transformer, slot: u32, prompt: []const u32, generated: []const u32) void {
    noteSequenceWith(xfm, slot, prompt, generated, true);
}

/// `noteSequence` with explicit `retain_slot` control: when false (deterministic requests whose drafter GPU state is
/// never adopted), the token sequence is still kept for copy-drafting while `settle.release` frees the slot's GPU state.
pub fn noteSequenceWith(xfm: *Transformer, slot: u32, prompt: []const u32, generated: []const u32, retain_slot: bool) void {
    if (slot == 0 or nativeDrafter(xfm) == null) return;
    const b = xfm.plugin.?;
    var to: usize = 0;
    for (b.seqs, 0..) |q, i| {
        if (q.slot == slot) {
            to = i;
            break;
        }
        if (q.at < b.seqs[to].at) to = i;
    }
    const q = &b.seqs[to];
    if (q.retained and q.slot != 0 and q.slot != slot) {
        if (b.table.release_slot) |f| f(b.model, q.slot);
    }
    q.tokens.clearRetainingCapacity();
    q.slot = 0;
    q.retained = false;
    q.tokens.appendSlice(std.heap.c_allocator, prompt) catch return;
    q.tokens.appendSlice(std.heap.c_allocator, generated) catch return;
    b.clock += 1;
    q.slot = slot;
    q.at = b.clock;
    // The workers free the generation with its request, so rank zero keeps no state to adopt.
    q.retained = retain_slot and boundPeer(b) == null;
}

/// A recorded slot and the positions its sequence shares with a prompt. `tail`: the record past them (a repeated
/// prompt's earlier answer), borrowed until the next record is noted.
pub const Adopt = struct { slot: u32, len: u64, tail: []const u32 = &.{} };

/// The recorded slot whose sequence agrees longest with `prompt`, the newest on a tie: an older one's drafter state
/// went to the request that repeated it. Null unless they agree over half of `prompt`: one that shares a template's
/// first ids with a record would take its state and leave the conversation that owns it none.
pub fn adoptFor(xfm: *const Transformer, prompt: []const u32) ?Adopt {
    return adoptSearch(xfm, prompt, false);
}

/// Like `adoptFor`, restricted to slots whose GPU drafter state is still retained (skips released greedy or already-adopted slots).
pub fn adoptRetainedFor(xfm: *const Transformer, prompt: []const u32) ?Adopt {
    return adoptSearch(xfm, prompt, true);
}

fn adoptSearch(xfm: *const Transformer, prompt: []const u32, retained_only: bool) ?Adopt {
    if (nativeDrafter(xfm) == null) return null;
    var best: ?Adopt = null;
    var newest: u64 = 0;
    for (xfm.plugin.?.seqs) |q| if (q.slot != 0 and (!retained_only or q.retained)) {
        const n = std.mem.indexOfDiff(u32, q.tokens.items, prompt) orelse @min(q.tokens.items.len, prompt.len);
        if (n == 0 or n * 2 < prompt.len) continue;
        if (best == null or n > best.?.len or (n == best.?.len and q.at > newest)) {
            best = .{ .slot = q.slot, .len = n, .tail = q.tokens.items[n..] };
            newest = q.at;
        }
    };
    return best;
}

/// The one owner of a slot's caches and position after a native round (`NativeDrafter`'s rows rule), one slot's or a
/// group's (`nativeRound`, `nativeFinish`, `nativeStepGroup`, `nativeFinishGroup`): the round started at `p0` and
/// committed `committed` tokens, so the model stands at `p0 + committed`. Every layer that holds at least `p0` rows
/// (the layers the round could append to; one that reads another layer's KV, or was never written, holds fewer) must
/// hold at least that many; the rows past it, a verify's rejected drafts, leave the cache. Then `cache.step` and
/// `moe_seq_offset` (a recurrent model's next forward is positioned from it) move to it. A round that breaks the rule
/// fails the request: a cache that disagrees with its position reads the wrong history.
fn settleNativeRound(xfm: *Transformer, ctx: *ForwardCtx, p0: u64, committed: u64, position: u64) !void {
    const name = xfm.plugin.?.table.name.slice();
    if (position != p0 + committed) {
        log.err("[plugin] {s}: draft round reported position {d}, not {d} + {d} committed\n", .{ name, position, p0, committed });
        return error.PluginForwardFailed;
    }
    var over = false;
    for (ctx.cache.entries) |*e| {
        if (!e.initialized or e.offset < p0) continue;
        if (e.offset < position) {
            log.err("[plugin] {s}: draft round left a layer at {d} rows, short of position {d}\n", .{ name, e.offset, position });
            return error.PluginForwardFailed;
        }
        if (e.offset > position) over = true;
    }
    // A failure inside the truncate fails the request, whose commit then files nothing.
    if (over) try ctx.cache.truncate(@intCast(position), xfm.s);
    ctx.cache.step = @intCast(position);
    ctx.moe_seq_offset.* = @intCast(position);
}

/// Whether the served drafter lets the engine accept a block itself (`NativeDrafter.verify` and `finish`): a sampled request.
pub fn nativeSplit(xfm: *const Transformer) bool {
    const nd = nativeDrafter(xfm) orelse return false;
    return nd.size >= @offsetOf(abi.NativeDrafter, "finish") + @sizeOf(@TypeOf(nd.finish)) and nd.verify != null and nd.finish != null;
}

/// `law`: the drafts' law `[drafts, vocab]` f32 when the drafter drew them (`ForwardOut.draft_probs`), else unset.
pub const Verified = struct {
    round: abi.Round,
    logits: Array,
    law: Array = .{},

    pub fn free(v: Verified) void {
        _ = mlx.mlx_array_free(v.logits);
        if (v.law.ctx != null) _ = mlx.mlx_array_free(v.law);
    }
};

/// Runs the open verifies `vs` as one evaluation on a tensor rank and notes their rounds for the commit: the accept can
/// give up before it reads them, and a finish must meet no open collective.
pub fn evalVerified(vs: []const Verified, rounds_out: []abi.Round) !void {
    var xs: [2 * max_native_group]Array = undefined;
    var n: usize = 0;
    for (vs, rounds_out) |v, *r| {
        r.* = v.round;
        for ([_]Array{ v.logits, v.law }) |x| if (x.ctx != null) {
            xs[n] = x;
            n += 1;
        };
    }
    try evalMany(xs[0..n]);
}

/// A sampled round's drafter law: drafts drawn at `temperature`, keyed by `seed` (`Forward.draft_temperature`).
pub const DraftLaw = struct { temperature: f32, seed: u64 };

/// The first half of a native round (`NativeDrafter.verify`): the verified rows' ids and logits `[rows, vocab]`, the
/// verify left open until `nativeFinish`. The caller frees `logits` and `law`.
pub fn nativeVerify(xfm: *Transformer, ctx: *ForwardCtx, t1: u32, ask: RoundAsk) !Verified {
    const b = xfm.plugin.?;
    const peer = boundPeer(b);
    if (ctx.ablation != null) try roundServes(xfm, b, ctx);
    const nd = nativeDrafter(xfm).?;
    const tokens = [_]u32{t1};
    const slot_ids = [_]u32{settle.slotId(b, ctx)};
    const pos = [_]u32{@intCast(positionOf(b, ctx))};
    var ablated: Ablated = .{};
    defer ablated.deinit();
    // A drafter on the engine's caches commits through them at the finish: the slot outlives this call.
    ctx.native_slot = slotFor(xfm, ctx);
    ctx.native_p0 = pos[0];
    const handles = [_]abi.Handle{ctx.native_slot.handle()};
    const f: abi.Forward = .{
        .mode = .verify,
        .rows = 1,
        .tokens = .of(&tokens),
        .slots = .of(&slot_ids),
        .positions = .of(&pos),
        .caches = .of(&handles),
        .cache_ops = &cache_ops.ops,
        .accept_cap = ask.cap,
        .suppress_mask = .{ .ctx = if (xfm.suppress_mask) |m| m.ctx else null },
        .ablation = try ablated.init(&.{ctx}),
        .adapter_id = ctx.adapter_id,
        .glp = ctx.glp,
        .stop_ids = .of(ask.stops),
        .draft_ids = .of(ask.copy),
        .draft_temperature = if (ask.law) |l| l.temperature else 0,
        .draft_seed = if (ask.law) |l| l.seed else 0,
        .round_ms = .of(ask.round_ms),
        .settles_round = true,
    };
    var out: abi.ForwardOut = .{};
    if (peer) |p| try distributed.broadcastPluginTpDraft(p, .verify, &.{f});
    errdefer if (peer) |p| p.breakTensorLink();
    intree.enter(ctx);
    const v = nd.verify.?(b.model, &f, &out);
    intree.leave();
    if (!v.isOk() or out.logits.ctx == null) {
        freeOut(&out, &.{});
        log.err("[plugin] {s}: draft verify failed: {s}\n", .{ b.table.name.slice(), v.why.slice() });
        return error.PluginForwardFailed;
    }
    if (out.round.n == 0 or out.round.n > abi.max_round_tokens) {
        freeOut(&out, &.{});
        return error.PluginForwardFailed;
    }
    const verified: Verified = .{ .round = out.round, .logits = .{ .ctx = out.logits.ctx }, .law = .{ .ctx = out.draft_probs.ctx } };
    if (peer) |p| {
        errdefer verified.free();
        try evalVerified(&.{verified}, p.open_rounds[0..1]);
    }
    return verified;
}

/// The second half (`NativeDrafter.finish`): keeps `accepted` drafts; the caches settle from the verify's start.
pub fn nativeFinish(xfm: *Transformer, ctx: *ForwardCtx, accepted: u32) !u64 {
    const b = xfm.plugin.?;
    const nd = nativeDrafter(xfm).?;
    var out: abi.ForwardOut = .{};
    const peer = boundPeer(b);
    errdefer if (peer) |p| p.breakTensorLink();
    if (peer) |p| try distributed.broadcastPluginTpFinish(p, &.{accepted});
    const v = nd.finish.?(b.model, accepted, &out);
    if (!v.isOk()) {
        log.err("[plugin] {s}: draft finish failed: {s}\n", .{ b.table.name.slice(), v.why.slice() });
        return error.PluginForwardFailed;
    }
    try settleNativeRound(xfm, ctx, ctx.native_p0, 1 + @as(u64, accepted), out.round.position);
    return out.round.position;
}

/// The typical pair the served drafter's sampled rounds take when nothing else set the request's acceptance
/// (`NativeDrafter.default_typical`, a lossy setting of the plugin's own); null = the exact rule.
pub fn nativeDefaultTypical(xfm: *const Transformer) ?@import("../../../sdk/spec/mtp_acceptance.zig").Typical {
    const nd = nativeDrafter(xfm) orelse return null;
    if (nd.size < @offsetOf(abi.NativeDrafter, "default_typical") + @sizeOf(@FieldType(abi.NativeDrafter, "default_typical"))) return null;
    const f = nd.default_typical orelse return null;
    var delta: f32 = 0;
    var eps: f32 = 1;
    if (!f(xfm.plugin.?.model, &delta, &eps)) return null;
    // A pair the rule cannot read is the exact rule's, as `--mtp-typical` refuses it at launch.
    if (!std.math.isFinite(delta) or !(delta > 0) or !(eps > 0 and eps <= 1)) return null;
    return .{ .delta = delta, .eps = eps };
}

/// Whether the served drafter supports fused single-call draft+verify+accept+commit (`NativeDrafter.step_group`).
pub fn nativeStepGroupAvail(xfm: *const Transformer) bool {
    const nd = nativeDrafter(xfm) orelse return false;
    return nd.size >= @offsetOf(abi.NativeDrafter, "step_group") + @sizeOf(@FieldType(abi.NativeDrafter, "step_group")) and nd.step_group != null;
}

/// Fused single-call round for `n` slots (`NativeDrafter.step_group`): greedy or sampled, each slot with its own
/// sampling parameters, writing each slot's committed block into `out[k]`; each slot's caches settle from its start
/// (`settleNativeRound`). Returns `error.PluginStepGroupUnsupported` when the plugin declines (caller falls back to
/// split verify/finish).
pub fn nativeStepGroup(xfm: *Transformer, ctxs: []const *ForwardCtx, t1s: []const u32, asks: []const RoundAsk, out: []abi.Round) !void {
    const b = xfm.plugin.?;
    const nd = nativeDrafter(xfm).?;
    const step_group = nd.step_group orelse return error.PluginStepGroupUnsupported;
    const n = ctxs.len;
    if (n == 0 or n > max_native_group) return error.PluginForwardUnsupported;
    var tokens: [max_native_group][1]u32 = undefined;
    var slot_ids: [max_native_group][1]u32 = undefined;
    var pos: [max_native_group][1]u32 = undefined;
    var handles: [max_native_group][1]abi.Handle = undefined;
    var fs: [max_native_group]abi.Forward = undefined;
    var outs: [max_native_group]abi.ForwardOut = @splat(.{});
    var ablated: Ablated = .{};
    defer ablated.deinit();
    for (ctxs, t1s, asks, 0..) |ctx, t1, ask, k| {
        if (n > 1 and ctx.ablation != null) return error.PluginForwardUnsupported;
        if (n > 1 or ctx.ablation != null) try roundServes(xfm, b, ctx);
        tokens[k] = .{t1};
        slot_ids[k] = .{settle.slotId(b, ctx)};
        pos[k] = .{@intCast(positionOf(b, ctx))};
        ctx.native_slot = slotFor(xfm, ctx);
        handles[k] = .{ctx.native_slot.handle()};
        fs[k] = .{
            .mode = .verify,
            .rows = 1,
            .tokens = .of(&tokens[k]),
            .slots = .of(&slot_ids[k]),
            .positions = .of(&pos[k]),
            .caches = .of(&handles[k]),
            .cache_ops = &cache_ops.ops,
            .accept_cap = ask.cap,
            .suppress_mask = .{ .ctx = if (xfm.suppress_mask) |m| m.ctx else null },
            .ablation = if (n == 1) try ablated.init(&.{ctx}) else null,
            .stop_ids = .of(ask.stops),
            .draft_ids = .of(ask.copy),
            .draft_temperature = if (ask.law) |l| l.temperature else 0,
            .draft_seed = if (ask.law) |l| l.seed else 0,
            .round_ms = .of(ask.round_ms),
            .top_k = ask.top_k,
            .top_p = ask.top_p,
            .min_p = ask.min_p,
            .settles_round = true,
        };
    }
    const peer = boundPeer(b);
    if (peer) |p| try distributed.broadcastPluginTpDraft(p, .group, fs[0..n]);
    if (n == 1) intree.enter(ctxs[0]);
    const v = step_group(b.model, &fs, &outs, @intCast(n));
    if (n == 1) intree.leave();
    // Every rank of a tensor group refuses alike, before any collective: the ranks stay in step.
    if (v.code == .unsupported) return error.PluginStepGroupUnsupported;
    errdefer if (peer) |p| p.breakTensorLink();
    var ok = v.isOk();
    for (outs[0..n]) |o| ok = ok and o.round.n > 0 and o.round.n <= abi.max_round_tokens;
    if (!ok) {
        log.err("[plugin] {s}: step_group failed: {s}\n", .{ b.table.name.slice(), v.why.slice() });
        return error.PluginForwardFailed;
    }
    for (ctxs, pos[0..n], outs[0..n], out[0..n]) |ctx, p, o, *r| {
        try settleNativeRound(xfm, ctx, p[0], o.round.n, o.round.position);
        r.* = o.round;
    }
    if (peer) |p| try distributed.broadcastPluginTpCommit(p, out[0..n]);
}

/// The most slots one group round carries (the plugin's `max_open`; matches `MAX_BATCH_ROWS = 64`).
pub const max_native_group = 64;

/// Whether the served drafter opens the verifies of several slots as one forward (`NativeDrafter.verify_group`), on this
/// load: a drafter whose group carries one slot (`group_width` 1: a load whose module batches no verify) runs solo rounds.
pub fn nativeGroups(xfm: *const Transformer) bool {
    const nd = nativeDrafter(xfm) orelse return false;
    return nd.verify_group != null and nd.finish_group != null and nativeGroupWidth(xfm) > 1;
}

/// The most slots a group round carries to the benefit of each (`NativeDrafter.group_width`).
pub fn nativeGroupWidth(xfm: *const Transformer) u32 {
    const nd = nativeDrafter(xfm) orelse return 1;
    const width = if (nd.group_width) |call| call(xfm.plugin.?.model) else max_native_group;
    return @min(width, max_native_group);
}

/// `nativeVerify` for several slots of one model at once (`NativeDrafter.verify_group`): `ctxs[k]` asks `asks[k]` after
/// `t1s[k]`; the blocks are read as one forward and stay open together until `nativeFinishGroup`, each slot's start
/// kept in its context for the settle. The caller frees every `out[k].logits` and `out[k].law`.
pub fn nativeVerifyGroup(xfm: *Transformer, ctxs: []const *ForwardCtx, t1s: []const u32, asks: []const RoundAsk, out: []Verified) !void {
    const b = xfm.plugin.?;
    const nd = nativeDrafter(xfm).?;
    const n = ctxs.len;
    var tokens: [max_native_group][1]u32 = undefined;
    var slot_ids: [max_native_group][1]u32 = undefined;
    var pos: [max_native_group][1]u32 = undefined;
    var handles: [max_native_group][1]abi.Handle = undefined;
    var fs: [max_native_group]abi.Forward = undefined;
    var outs: [max_native_group]abi.ForwardOut = @splat(.{});
    for (ctxs, t1s, asks, 0..) |ctx, t1, ask, k| {
        if (ctx.ablation != null) return error.PluginForwardUnsupported;
        try roundServes(xfm, b, ctx);
        tokens[k] = .{t1};
        slot_ids[k] = .{settle.slotId(b, ctx)};
        pos[k] = .{@intCast(positionOf(b, ctx))};
        ctx.native_slot = slotFor(xfm, ctx);
        ctx.native_p0 = pos[k][0];
        handles[k] = .{ctx.native_slot.handle()};
        fs[k] = .{
            .mode = .verify,
            .rows = 1,
            .tokens = .of(&tokens[k]),
            .slots = .of(&slot_ids[k]),
            .positions = .of(&pos[k]),
            .caches = .of(&handles[k]),
            .cache_ops = &cache_ops.ops,
            .accept_cap = ask.cap,
            .suppress_mask = .{ .ctx = if (xfm.suppress_mask) |m| m.ctx else null },
            .stop_ids = .of(ask.stops),
            .draft_ids = .of(ask.copy),
            .draft_temperature = if (ask.law) |l| l.temperature else 0,
            .draft_seed = if (ask.law) |l| l.seed else 0,
            .round_ms = .of(ask.round_ms),
            .settles_round = true,
        };
    }
    const peer = boundPeer(b);
    if (peer) |p| try distributed.broadcastPluginTpDraft(p, .verify, fs[0..n]);
    errdefer if (peer) |p| p.breakTensorLink();
    const v = nd.verify_group.?(b.model, &fs, &outs, @intCast(n));
    var ok = v.isOk();
    for (outs[0..n]) |o| ok = ok and o.logits.ctx != null and o.round.n > 0 and o.round.n <= abi.max_round_tokens;
    if (!ok) {
        for (outs[0..n]) |*o| freeOut(o, &.{});
        log.err("[plugin] {s}: group verify failed: {s}\n", .{ b.table.name.slice(), v.why.slice() });
        return error.PluginForwardFailed;
    }
    for (outs[0..n], out[0..n]) |o, *r| r.* = .{ .round = o.round, .logits = .{ .ctx = o.logits.ctx }, .law = .{ .ctx = o.draft_probs.ctx } };
    if (peer) |p| {
        errdefer for (out[0..n]) |x| x.free();
        try evalVerified(out[0..n], p.open_rounds[0..n]);
    }
}

/// `nativeFinish` for the group `nativeVerifyGroup` left open: `accepted[k]` drafts kept of `ctxs[k]`'s round, in the
/// order it was verified; each slot's caches settle from the start its verify kept.
pub fn nativeFinishGroup(xfm: *Transformer, ctxs: []const *ForwardCtx, accepted: []const u32) !void {
    const b = xfm.plugin.?;
    const nd = nativeDrafter(xfm).?;
    const n = ctxs.len;
    var slot_ids: [max_native_group]u32 = undefined;
    var outs: [max_native_group]abi.ForwardOut = @splat(.{});
    for (ctxs, slot_ids[0..n]) |ctx, *s| s.* = settle.slotId(b, ctx);
    const peer = boundPeer(b);
    errdefer if (peer) |p| p.breakTensorLink();
    if (peer) |p| try distributed.broadcastPluginTpFinish(p, accepted[0..n]);
    const v = nd.finish_group.?(b.model, &slot_ids, accepted.ptr, &outs, @intCast(n));
    if (!v.isOk()) {
        log.err("[plugin] {s}: group finish failed: {s}\n", .{ b.table.name.slice(), v.why.slice() });
        return error.PluginForwardFailed;
    }
    for (ctxs, accepted, outs[0..n]) |ctx, a, o| {
        try settleNativeRound(xfm, ctx, ctx.native_p0, 1 + @as(u64, a), o.round.position);
    }
}

/// Whether an embedding batch may reach the forward padded: the legacy forward and an encoder always, a decoder only
/// where its plugin runs one (`served.decoder_embedders`); any other served decoder embeds one sequence per forward.
pub fn batchesEmbeddings(config: *const model.ModelConfig) bool {
    const pb = config.plugin orelse return true;
    return pb.parsed.caps.embed or served.servesDecoderEmbedding(config.model_type);
}

/// A padded embedding batch `[B, T]` under its key mask: one encoder forward, no cache, the hidden rows `[B, T, H]`.
fn forwardEncoderBatch(xfm: *Transformer, b: *Bound, ctx: *ForwardCtx, token_ids: Array) !Array {
    const sh = mlx.getShape(token_ids);
    const n: usize = @intCast(sh[0]);
    const rows: u32 = @intCast(sh[1]);
    // An embedding sub-batch is up to EMBED_MAX_BATCH rows, wider than a decode batch.
    if (n > EMBED_MAX_BATCH) return error.PluginForwardUnsupported;
    const zeros: [EMBED_MAX_BATCH]u32 = @splat(0);
    var mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask);
    if (ctx.key_pad_mask) |m| try mlx.check(mlx.mlx_reshape(&mask, m, &[_]c_int{ sh[0], sh[1] }, 2, xfm.s));
    const f: abi.Forward = .{
        .mode = .prefill,
        .logits = .none,
        .want_hidden = true,
        .rows = rows,
        .tokens = .{},
        .ids = .{ .ctx = token_ids.ctx },
        .positions = .of(zeros[0..n]),
        .key_mask = .{ .ctx = if (ctx.key_pad_mask != null) mask.ctx else null },
        .media = .{ .ctx = if (ctx.vision_embeddings) |ve| ve.ctx else null },
        .eval_every = evalEvery(&xfm.config, b.positions, rows, rows, false),
    };
    var out: abi.ForwardOut = .{};
    const v = b.table.forward(b.model, &f, &out);
    if (!v.isOk()) {
        freeOut(&out, &.{});
        log.err("[plugin] {s}: embedding batch failed: {s}\n", .{ b.table.name.slice(), v.why.slice() });
        return error.PluginForwardFailed;
    }
    if (out.logits.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
    return .{ .ctx = out.hidden.ctx };
}

/// The prompt tokens a served model's own conversation state already holds (`CacheHooks.resume_prompt`), at most all
/// but the last (a resumed prefill still forwards a token); null when the model keeps no such state. That state names
/// no cache variant and only this call arms it for a later prompt, so a request under one never resumes or leaves rows.
pub fn resumePrompt(xfm: *const Transformer, ctx: *ForwardCtx, variant: u64, prompt: []const u32, media: ?Array) ?u64 {
    if (variant != 0) return null;
    const b = xfm.plugin orelse return null;
    // A worker starts each generation at zero, even if rank zero could resume locally.
    if (b.dist_peer) |p| if (p.tensor_slots != 0) return null;
    const f = b.table.cache.resume_prompt orelse return null;
    if (tensorAux(xfm)) return null;
    const n = f(b.model, settle.slotId(b, ctx), .of(prompt), .{ .ctx = if (media) |m| m.ctx else null });
    return @min(n, prompt.len -| 1);
}

/// Bytes a served model's own conversation state holds now (`CacheHooks.state_bytes`); 0 without one.
pub fn stateBytes(xfm: *const Transformer) u64 {
    const b = xfm.plugin orelse return 0;
    const f = b.table.cache.state_bytes orelse return 0;
    return f(b.model);
}

/// Borrowed from one loaded model; snapshots must be freed before that model unloads.
pub const AuxBinding = struct {
    model: *anyopaque,
    hooks: *const abi.AuxHooks,
};

/// The complete auxiliary interface for this model. A shorter table cannot supply the required tail.
pub fn auxBinding(xfm: *const Transformer) ?AuxBinding {
    const b = xfm.plugin orelse return null;
    if (b.host_prefix) |h| return .{ .model = h, .hooks = &HostPrefix.hooks };
    const cache = b.table.cache;
    if (cache.size < @sizeOf(abi.CacheHooks)) return null;
    const hooks = cache.aux orelse return null;
    if (hooks.size < abi.AuxHooks.min_size) return null;
    return .{ .model = b.model, .hooks = hooks };
}

pub fn tensorPeer(xfm: *const Transformer) ?*distributed.Peer {
    return boundPeer(xfm.plugin orelse return null);
}

pub fn boundPeer(b: *const Bound) ?*distributed.Peer {
    const peer = b.dist_peer orelse return null;
    return if (peer.mode == .tensor) peer else null;
}

// Even if a worker declined mirroring, rank zero cannot resume from its own state alone.
fn tensorAux(xfm: *const Transformer) bool {
    const peer = tensorPeer(xfm) orelse return false;
    if (peer.mirror_prefix) return true;
    const b = auxBinding(xfm) orelse return false;
    return b.hooks.enabled(b.model);
}

fn hostPrefixServes(xfm: *const Transformer) bool {
    return plugin_config.hostKeepsPrompts(xfm.config.plugin orelse return false);
}

/// Names the caches of `ctx`'s slot to the host's prompt states; nothing for a module that keeps its own.
pub fn bindHostPrefix(xfm: *const Transformer, ctx: *const ForwardCtx) !void {
    const h = (xfm.plugin orelse return).host_prefix orelse return;
    try h.bind(ctx.plugin_slot, slotFor(xfm, ctx));
}

/// Whether a prompt leaves one state, which `HostPrefix.reach` takes before its end: the prefix cache then never sees the
/// checkpoints a generation files on its way there.
pub fn keepsOnePromptState(xfm: *const Transformer) bool {
    return (xfm.plugin orelse return false).host_prefix != null;
}

pub fn tensorPrefixCapable(xfm: *const Transformer) bool {
    if (xfm.plugin) |b| if (b.host_prefix != null) return true;
    const b = auxBinding(xfm) orelse return false;
    const plugin = xfm.config.plugin orelse return false;
    const caps = plugin.parsed.caps;
    return caps.owns_decode_state and caps.prefix_cache and plugin.table.release_slot != null and
        plugin_config.tableDist(plugin.table) != null and b.hooks.enabled(b.model);
}

pub fn auxEnabled(xfm: *const Transformer) bool {
    const b = auxBinding(xfm) orelse return false;
    // With batched slots rank zero keeps its prompt hook where a worker declined, without a cache (`shouldUseInstance`).
    if (tensorPeer(xfm)) |p| if (p.tensor_slots == 0) return p.mirror_prefix;
    return b.hooks.enabled(b.model);
}

/// Transfers a completed capture to the caller; absence or failure leaves no usable checkpoint.
pub fn auxSnapshot(xfm: *const Transformer, slot: u32) abi.Handle {
    const b = auxBinding(xfm) orelse return null;
    var snap: abi.Handle = null;
    const v = b.hooks.snapshot(b.model, slot, &snap);
    if (!v.isOk()) {
        if (snap != null) b.hooks.free(b.model, snap);
        return null;
    }
    return snap;
}

pub fn auxDescribe(xfm: *const Transformer, snap: abi.Handle, out: *abi.AuxSnapshotInfo) abi.Verdict {
    const b = auxBinding(xfm) orelse return abi.Verdict.refuse(.unsupported, "model auxiliary hooks are unavailable or too short");
    if (snap == null) return abi.Verdict.refuse(.unsupported, "no auxiliary snapshot to describe");
    return b.hooks.describe(b.model, snap, out);
}

pub fn auxPrefixKey(xfm: *const Transformer, ids: []const u32, media: ?Array, out: *u64) abi.Verdict {
    const b = auxBinding(xfm) orelse return abi.Verdict.refuse(.unsupported, "model auxiliary hooks are unavailable or too short");
    return b.hooks.prefix_key(b.model, .of(ids), .{ .ctx = if (media) |m| m.ctx else null }, out);
}

pub fn auxBeginPrompt(xfm: *const Transformer, slot: u32, prompt: []const u32, media: ?Array, restored_at: u64, capture: bool) abi.Verdict {
    const b = auxBinding(xfm) orelse return abi.Verdict.refuse(.unsupported, "model auxiliary hooks are unavailable or too short");
    return b.hooks.begin_prompt(b.model, slot, .of(prompt), .{ .ctx = if (media) |m| m.ctx else null }, restored_at, capture);
}

pub fn auxImportPlan(xfm: *const Transformer, header: []const u8, out_peak_bytes: *u64) abi.Verdict {
    out_peak_bytes.* = 0;
    const b = auxBinding(xfm) orelse return abi.Verdict.refuse(.unsupported, "model auxiliary hooks are unavailable or too short");
    return b.hooks.import_plan(b.model, .of(header), out_peak_bytes);
}

pub fn auxImportPlanDetails(xfm: *const Transformer, header: []const u8, out: *abi.AuxImportPlan) abi.Verdict {
    out.* = .{};
    const b = auxBinding(xfm) orelse return abi.Verdict.refuse(.unsupported, "model auxiliary hooks are unavailable or too short");
    const details_end = @offsetOf(abi.AuxHooks, "import_plan_details") + @sizeOf(@FieldType(abi.AuxHooks, "import_plan_details"));
    if (b.hooks.size >= details_end) {
        if (b.hooks.import_plan_details) |f| return f(b.model, .of(header), out);
    }
    return b.hooks.import_plan(b.model, .of(header), &out.peak);
}

/// The plugin's contribution to the peer settings key (`AuxHooks.settings_key`); null when it makes none.
pub fn auxSettingsKey(xfm: *const Transformer) ?u64 {
    const b = auxBinding(xfm) orelse return null;
    const end = @offsetOf(abi.AuxHooks, "settings_key") + @sizeOf(@FieldType(abi.AuxHooks, "settings_key"));
    if (b.hooks.size < end) return null;
    const f = b.hooks.settings_key orelse return null;
    return f(b.model);
}

pub fn auxExportArrays(xfm: *const Transformer, snap: abi.Handle, out: *abi.AuxExport) abi.Verdict {
    const b = auxBinding(xfm) orelse return abi.Verdict.refuse(.unsupported, "model auxiliary hooks are unavailable or too short");
    if (out.size < @sizeOf(abi.AuxExport)) return abi.Verdict.refuse(.unsupported, "auxiliary export storage is too short");
    out.tensor_len = 0;
    out.names_len = 0;
    out.header_len = 0;
    if (snap == null) return abi.Verdict.refuse(.unsupported, "no auxiliary snapshot to export");
    return b.hooks.export_arrays(b.model, snap, out);
}

pub fn auxImportArrays(xfm: *const Transformer, ids: []const u32, header: []const u8, arrays: []const abi.AuxTensor, out: *abi.Handle) abi.Verdict {
    out.* = null;
    const b = auxBinding(xfm) orelse return abi.Verdict.refuse(.unsupported, "model auxiliary hooks are unavailable or too short");
    for (arrays) |*a| {
        if (a.size != @sizeOf(abi.AuxTensor)) return abi.Verdict.refuse(.unsupported, "auxiliary tensor descriptor size differs from this host's");
    }
    return b.hooks.import_arrays(b.model, .of(ids), .of(header), .of(arrays), out);
}

/// Exact-position restore borrows the snapshot; success and failure both leave it for the caller to free.
pub fn auxRestoreAt(xfm: *const Transformer, slot: u32, snap: abi.Handle, pos: u64) abi.Verdict {
    const b = auxBinding(xfm) orelse return abi.Verdict.refuse(.unsupported, "model auxiliary hooks are unavailable or too short");
    var info: abi.AuxSnapshotInfo = .{};
    const v = auxDescribe(xfm, snap, &info);
    if (!v.isOk()) return v;
    // The host's own snapshot says itself where else it can stand.
    if (pos != info.n and xfm.plugin.?.host_prefix == null) return abi.Verdict.refuse(.unsupported, "auxiliary restore requires the snapshot's exact position");
    return b.hooks.restore_at(b.model, slot, snap, pos);
}

/// A snapshot of the longest prefix of at most `len` tokens the plugin restores `snap` at; null when it holds none.
/// The caller frees it.
pub fn auxSlice(xfm: *const Transformer, snap: abi.Handle, len: u64) abi.Handle {
    const b = auxBinding(xfm) orelse return null;
    if (snap == null) return null;
    var out: abi.Handle = null;
    if (!b.hooks.slice(b.model, snap, len, &out).isOk()) return null;
    return out;
}

pub fn auxBytes(xfm: *const Transformer, snap: abi.Handle) u64 {
    const b = auxBinding(xfm) orelse return 0;
    if (snap == null) return 0;
    return b.hooks.bytes(b.model, snap);
}

pub fn auxFree(xfm: *const Transformer, snap: abi.Handle) void {
    const b = auxBinding(xfm) orelse return;
    if (snap == null) return;
    b.hooks.free(b.model, snap);
}

/// `forwardBatchedDecode` / `forwardMoeBatchedDecode` for a served model: one row per slot at its own position, each
/// slot's logits `[1, 1, vocab]` and, when `hidden_rows` is asked, its final-normed hidden `[1, 1, hidden]` (caller
/// owns the slices and every array). The tick advances the slots' positions.
/// A batched group serves ONE adapter: `batchVerdict` serializes any slot carrying one, so every row
/// agrees and the first stands for the group. The assert is what makes that a contract, not a hope.
fn batchAdapter(ctxs: []const *const ForwardCtx) u64 {
    const a = ctxs[0].adapter_id;
    for (ctxs) |c| std.debug.assert(c.adapter_id == a);
    return a;
}

pub fn forwardBatched(xfm: *Transformer, b: *Bound, next_tokens: []const u32, ctxs: []const *ForwardCtx, rope_offsets: []const u32, hidden_rows: ?*?[]Array) ![]Array {
    return forwardBatchedEmbeds(xfm, b, next_tokens, ctxs, rope_offsets, hidden_rows, .{ .ctx = null });
}

pub fn forwardBatchedEmbeds(xfm: *Transformer, b: *Bound, next_tokens: []const u32, ctxs: []const *ForwardCtx, rope_offsets: []const u32, hidden_rows: ?*?[]Array, embeds: Array) ![]Array {
    const n = next_tokens.len;
    if (n > MAX_BATCH_ROWS) return error.PluginForwardUnsupported;
    var slots: [MAX_BATCH_ROWS]cache_ops.Slot = undefined;
    var handles: [MAX_BATCH_ROWS]abi.Handle = undefined;
    var positions: [MAX_BATCH_ROWS]u32 = undefined;
    var slot_ids: [MAX_BATCH_ROWS]u32 = undefined;
    for (ctxs, 0..) |c, i| {
        if (unservedFeature(xfm, c)) |what| {
            log.err("[plugin] {s}: {s} is not served on the plugin path yet\n", .{ b.table.name.slice(), what });
            return error.PluginForwardUnsupported;
        }
        slots[i] = slotFor(xfm, c);
        handles[i] = slots[i].handle();
        positions[i] = ropePosition(c, rope_offsets[i], false);
        slot_ids[i] = settle.slotId(b, c);
    }
    const mg = try bindMerged(xfm, ctxs);
    defer if (mg) |m| m.deinit(xfm);
    var ablated: Ablated = .{};
    defer ablated.deinit();
    if (mg) |m| for (slots[0..n]) |*sl| {
        sl.merged = m.merged;
    };
    const f: abi.Forward = .{
        .mode = .batched_rows,
        .want_hidden = hidden_rows != null,
        .row_exact = xfm.config.dflash_bound,
        .rows = 1,
        .tokens = .of(next_tokens),
        .embeds = .{ .ctx = embeds.ctx },
        .slots = .of(slot_ids[0..n]),
        .positions = .of(positions[0..n]),
        .defer_host = b.dist_peer == null and settle.defersHost(xfm),
        .caches = .of(handles[0..n]),
        .cache_ops = &cache_ops.ops,
        .ablation = try ablated.init(ctxs),
        .adapter_id = batchAdapter(ctxs),
    };
    var out: abi.ForwardOut = .{};
    {
        intree.enterBatch(ctxs);
        defer intree.leaveBatch();
        if (b.dist_peer) |peer| {
            if (peer.mode != .tensor or peer.tensor_slots <= 1) return error.PluginForwardUnsupported;
            try callTensor(b, peer, &f, &out, &.{});
        } else {
            const v = b.table.forward(b.model, &f, &out);
            if (!v.isOk()) {
                freeOut(&out, &.{});
                log.err("[plugin] {s}: batched forward failed: {s}\n", .{ b.table.name.slice(), v.why.slice() });
                return error.PluginForwardFailed;
            }
        }
    }
    // Module-owned state: no cache is appended to, so each slot's step moves here, as `forward`'s does.
    if (xfm.config.plugin.?.parsed.caps.owns_decode_state) for (ctxs) |c| {
        c.cache.step += 1;
    };
    if (mg) |m| try m.finish(xfm, ctxs, false);
    settleTick(xfm, ctxs, f.defer_host, out.owed) catch |e| {
        freeOut(&out, &.{});
        return e;
    };
    const hidden: Array = .{ .ctx = out.hidden.ctx };
    defer if (hidden.ctx != null) {
        _ = mlx.mlx_array_free(hidden);
    };
    const logits: Array = .{ .ctx = out.logits.ctx };
    defer _ = mlx.mlx_array_free(logits);
    const result = try perSlot(xfm, logits, n);
    errdefer {
        for (result) |r| _ = mlx.mlx_array_free(r);
        xfm.allocator.free(result);
    }
    if (hidden_rows) |dst| dst.* = try perSlot(xfm, hidden, n);
    return result;
}

/// `forwardMoeBatchedVerify` for a served model: every slot's `[t1, drafts…]` row of `token_arr` `[N, S]` at its own
/// position, each recurrent row's state captured for the slot's own rollback; logits `[N, S, vocab]`, the final-normed
/// hidden at every row (`hidden_all` `[N, S, hidden]`) and at the last (`hidden_last` `[N, 1, hidden]`).
pub fn forwardBatchedVerify(xfm: *Transformer, b: *Bound, token_arr: Array, ctxs: []const *ForwardCtx, rope_offsets: []const u32, hidden_last: *Array, hidden_all: *Array) !Array {
    const n = ctxs.len;
    const width: c_int = mlx.getShape(token_arr)[1];
    if (n > MAX_BATCH_ROWS) return error.PluginForwardUnsupported;
    var slots: [MAX_BATCH_ROWS]cache_ops.Slot = undefined;
    var handles: [MAX_BATCH_ROWS]abi.Handle = undefined;
    var positions: [MAX_BATCH_ROWS]u32 = undefined;
    var slot_ids: [MAX_BATCH_ROWS]u32 = undefined;
    for (ctxs, 0..) |c, i| {
        if (unservedFeature(xfm, c)) |what| {
            log.err("[plugin] {s}: {s} is not served on the plugin path yet\n", .{ b.table.name.slice(), what });
            return error.PluginForwardUnsupported;
        }
        slots[i] = slotFor(xfm, c);
        handles[i] = slots[i].handle();
        positions[i] = ropePosition(c, rope_offsets[i], false);
        slot_ids[i] = settle.slotId(b, c);
    }
    const mg = try bindMerged(xfm, ctxs);
    defer if (mg) |m| m.deinit(xfm);
    var ablated: Ablated = .{};
    defer ablated.deinit();
    if (mg) |m| for (slots[0..n]) |*sl| {
        sl.merged = m.merged;
    };
    const f: abi.Forward = .{
        .mode = .batched_rows,
        .logits = .all_rows,
        .want_hidden = true,
        .row_exact = xfm.config.dflash_bound,
        .rows = @intCast(width),
        .tokens = .{},
        .ids = .{ .ctx = token_arr.ctx },
        .slots = .of(slot_ids[0..n]),
        .positions = .of(positions[0..n]),
        .defer_host = settle.defersHost(xfm),
        .caches = .of(handles[0..n]),
        .cache_ops = &cache_ops.ops,
        .ablation = try ablated.init(ctxs),
        .adapter_id = batchAdapter(ctxs),
    };
    var out: abi.ForwardOut = .{};
    intree.enterBatch(ctxs);
    const v = b.table.forward(b.model, &f, &out);
    intree.leaveBatch();
    if (!v.isOk()) {
        freeOut(&out, &.{});
        log.err("[plugin] {s}: batched verify failed: {s}\n", .{ b.table.name.slice(), v.why.slice() });
        return error.PluginForwardFailed;
    }
    if (mg) |m| try m.finish(xfm, ctxs, true);
    settleTick(xfm, ctxs, f.defer_host, out.owed) catch |e| {
        freeOut(&out, &.{});
        return e;
    };
    const hidden: Array = .{ .ctx = out.hidden.ctx };
    defer _ = mlx.mlx_array_free(hidden);
    const logits: Array = .{ .ctx = out.logits.ctx };
    defer _ = mlx.mlx_array_free(logits);
    const nc: c_int = @intCast(n);
    try mlx.check(mlx.mlx_reshape(hidden_all, hidden, &[_]c_int{ nc, width, -1 }, 3, xfm.s));
    const h = mlx.getShape(hidden_all.*)[2];
    try mlx.check(mlx.mlx_slice(hidden_last, hidden_all.*, &[_]c_int{ 0, width - 1, 0 }, 3, &[_]c_int{ nc, width, h }, 3, &[_]c_int{ 1, 1, 1 }, 3, xfm.s));
    var shaped = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&shaped, logits, &[_]c_int{ nc, width, -1 }, 3, xfm.s));
    return shaped;
}

/// A batched tick on a GDN-cadence trunk keeps its slots' recurrent state merged across ticks (`PersistentSsmGroup`,
/// as the legacy batched rows did): concatenating and splitting every layer's state each tick cost Qwen3.5-0.8B a
/// quarter of its 4-way throughput. qwen4_exp keeps its own group; one slot reads its own entries.
const Merged = struct {
    merged: []SSMCacheEntry,
    kinds: []group.SsmMergeKind,
    owned: bool,
    stable: bool,
    persist: bool,

    /// After the tick: a verify's captures go to each slot (its rollback reads them), then the group's rows are bound
    /// to the slots, or (not persisting) split back.
    fn finish(m: Merged, xfm: *Transformer, ctxs: []const *ForwardCtx, captured: bool) !void {
        if (!m.persist) return group.ssmSplitAll(xfm.s, m.merged, ctxs, m.kinds);
        if (captured) for (m.merged, 0..) |*e, li| {
            if (!m.kinds[li].linear) continue;
            for (ctxs, 0..) |c, i| try entry_mod.splitSpecCaptures(xfm.s, e, &c.ssm_entries.?[li], i);
        };
        if (!m.stable) group.ssmBindSlotRefs(&xfm.ssm_group, ctxs);
    }

    fn deinit(m: Merged, xfm: *Transformer) void {
        for (m.merged) |*e| entry_mod.ssmFreeSpecCapture(e);
        if (m.owned) {
            for (m.merged) |*e| group.ssmFreeMergedLayer(e);
            xfm.allocator.free(m.merged);
        }
        xfm.allocator.free(m.kinds);
    }
};

fn bindMerged(xfm: *Transformer, ctxs: []const *ForwardCtx) !?Merged {
    const cfg = &xfm.config;
    const merges = if (xfm.config.plugin) |pb| pb.parsed.caps.merged_state else false;
    if (!merges or cfg.full_attention_interval == 0) return null;
    // One slot reads its own entries: a row the group still holds goes back first.
    if (ctxs.len < 2) {
        for (ctxs) |c| try xfm.ssmGroupRelease(c);
        return null;
    }
    for (ctxs) |c| {
        const e = c.ssm_entries orelse return null;
        if (e.len != cfg.num_hidden_layers) return null;
    }
    const persist = xfm.persistent_group_state_override orelse true;
    xfm.ssm_group.allocator = xfm.allocator;
    const stable = persist and xfm.ssm_group.live and xfm.ssm_group.matches(ctxs);
    const kinds = try xfm.allocator.alloc(group.SsmMergeKind, cfg.num_hidden_layers);
    errdefer xfm.allocator.free(kinds);
    for (kinds, 0..) |*k, l| k.* = .{ .linear = cfg.isLinearLayer(@intCast(l)) };
    const bound = try group.ssmBindTickState(xfm.allocator, xfm.s, &xfm.ssm_group, ctxs, kinds, persist);
    return .{ .merged = bound.merged, .kinds = kinds, .owned = bound.owned, .stable = stable, .persist = persist };
}

/// A batched tick settles what its slots were left owed before it returns, in one call (the legacy tick's one sync).
fn settleTick(xfm: *Transformer, ctxs: []const *ForwardCtx, deferred: bool, owed: abi.Owed) !void {
    if (!deferred) return;
    for (ctxs) |c| c.plugin_owed = owed;
    settle.flushGroup(xfm, ctxs) catch |e| {
        for (ctxs) |c| settle.discard(xfm, c);
        return e;
    };
}

/// Row `i` of `[n, ..., width]` as an owned `[1, 1, width]` array, for every row.
fn perSlot(xfm: *Transformer, x: Array, n: usize) ![]Array {
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, x, &[_]c_int{ @intCast(n), -1 }, 2, xfm.s));
    const width = mlx.getShape(flat)[1];
    const rows = try xfm.allocator.alloc(Array, n);
    var made: usize = 0;
    errdefer {
        for (rows[0..made]) |r| _ = mlx.mlx_array_free(r);
        xfm.allocator.free(rows);
    }
    for (rows, 0..) |*r, i| {
        var row = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&row, flat, &[_]c_int{ @intCast(i), 0 }, 2, &[_]c_int{ @intCast(i + 1), width }, 2, &[_]c_int{ 1, 1 }, 2, xfm.s));
        defer _ = mlx.mlx_array_free(row);
        r.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(r, row, &[_]c_int{ 1, 1, -1 }, 3, xfm.s));
        made += 1;
    }
    return rows;
}

test "driver: the load settings JSON carries the head and stream_experts settings a model states" {
    var buf: [96]u8 = undefined;
    var config: ModelConfig = .{ .lm_head_mxfp8_override = false };
    try std.testing.expectEqualStrings("{\"lm_head_mxfp8\":false}", loadSettings(&buf, &config));
    config.stream_experts_override = .on;
    try std.testing.expectEqualStrings("{\"lm_head_mxfp8\":false,\"stream_experts\":true}", loadSettings(&buf, &config));
    config.stream_experts_override = .{ .rows = 64 };
    try std.testing.expectEqualStrings("{\"lm_head_mxfp8\":false,\"stream_experts\":64}", loadSettings(&buf, &config));
}

test "plugin driver: the load settings carry the model's lm_head_mxfp8 and mtp" {
    var buf: [128]u8 = undefined;
    var c: ModelConfig = .{};
    try std.testing.expectEqualStrings("{}", loadSettings(&buf, &c));
    c.mtp_override = false;
    try std.testing.expectEqualStrings("{\"mtp\":false}", loadSettings(&buf, &c));
    c.lm_head_mxfp8_override = false;
    try std.testing.expectEqualStrings("{\"lm_head_mxfp8\":false,\"mtp\":false}", loadSettings(&buf, &c));
    // A plugin that sizes memory for a request reads the context the model is set to.
    c.ctx_override = 262144;
    try std.testing.expectEqualStrings("{\"lm_head_mxfp8\":false,\"mtp\":false,\"ctx_size\":262144}", loadSettings(&buf, &c));
    const scheduler_mod = @import("../scheduler.zig");
    const saved = scheduler_mod.globals().no_vision;
    defer scheduler_mod.globals().no_vision = saved;
    scheduler_mod.globals().no_vision = false;
    c = .{ .has_vision = true };
    try std.testing.expectEqualStrings("{}", loadSettings(&buf, &c));
    scheduler_mod.globals().no_vision = true;
    try std.testing.expectEqualStrings("{\"vision\":false}", loadSettings(&buf, &c));
    c.has_vision = false;
    try std.testing.expectEqualStrings("{}", loadSettings(&buf, &c));
}

test "plugin driver: the load settings decline a plugin's accelerators only where the load declined them" {
    var buf: [256]u8 = undefined;
    var c: ModelConfig = .{};
    try std.testing.expectEqualStrings("{}", loadSettings(&buf, &c));
    c.accel_declined = true;
    try std.testing.expectEqualStrings("{\"accel\":false}", loadSettings(&buf, &c));
    // Every setting at once fits the buffers the load and the preflight hand it.
    c = .{ .lm_head_mxfp8_override = false, .mtp_override = false, .int8_prefill_override = false, .stream_experts_override = .{ .rows = std.math.maxInt(u32) }, .ctx_override = std.math.maxInt(u32), .accel_declined = true };
    try std.testing.expect(std.mem.indexOf(u8, loadSettings(&buf, &c), "\"accel\":false") != null);
}

test "driver: a DeepSeek-V4.1 pack's vision, aligner and image rows move to the tower; its trunk stays" {
    var c: ModelConfig = .{ .model_type = "deepseek_v41" };
    for ([_][]const u8{ "vision.patch_embed.proj.weight", "aligner.w1.weight", "image_newline" }) |k| try std.testing.expect(towerKey(&c, k));
    try std.testing.expect(!towerKey(&c, "layers.0.attn.wq_a.weight"));
    c.model_type = "qwen3_5";
    try std.testing.expect(!towerKey(&c, "vision.patch_embed.proj.weight"));
}

// ── tests ──

const AuxFake = struct {
    on: bool = true,
    disk: bool = false,
    captured: bool = true,
    fail_snapshot: bool = false,
    fail_restore: bool = false,
    /// Prompt setup fails at a restored position.
    fail_warm: bool = false,
    fail_step: bool = false,
    /// Where each slot stands.
    at: [16]u64 = @splat(0),
    calls: usize = 0,
    restores: usize = 0,
    frees: usize = 0,
    slot: u32 = 0,
    restored_at: u64 = 0,
    capture: bool = false,
    media: ?*anyopaque = null,
    ids: [3]u32 = .{ 4, 8, 15 },
    key: u64 = 71,
    resident: u64 = 4096,

    fn get(m: *anyopaque) *AuxFake {
        return @ptrCast(@alignCast(m));
    }
    fn enabled(m: *anyopaque) callconv(.c) bool {
        const f = get(m);
        f.calls += 1;
        return f.on;
    }
    fn snapshot(m: *anyopaque, slot: u32, out: *abi.Handle) callconv(.c) abi.Verdict {
        const f = get(m);
        f.calls += 1;
        f.slot = slot;
        if (f.fail_snapshot) return abi.Verdict.refuse(.failed, "fake snapshot failed");
        out.* = if (f.captured) m else null;
        f.captured = false;
        return .ok;
    }
    fn describe(m: *anyopaque, snap: abi.Handle, out: *abi.AuxSnapshotInfo) callconv(.c) abi.Verdict {
        const f = get(m);
        f.calls += 1;
        if (snap != m) return abi.Verdict.refuse(.failed, "foreign snapshot");
        out.* = .{ .n = f.ids.len, .ids = .of(&f.ids), .prefix_key = f.key };
        return .ok;
    }
    fn prefixKey(m: *anyopaque, ids: abi.Span(u32), media: abi.Array, out: *u64) callconv(.c) abi.Verdict {
        const f = get(m);
        f.calls += 1;
        f.media = media.ctx;
        if (!std.mem.eql(u32, ids.slice(), &f.ids)) return abi.Verdict.refuse(.failed, "unexpected prefix");
        out.* = f.key;
        return .ok;
    }
    fn beginPrompt(m: *anyopaque, slot: u32, prompt: abi.Span(u32), media: abi.Array, restored_at: u64, capture: bool) callconv(.c) abi.Verdict {
        const f = get(m);
        f.calls += 1;
        f.slot = slot;
        f.media = media.ctx;
        f.restored_at = restored_at;
        f.capture = capture;
        // A warm start stands where its restore put it.
        if (restored_at == 0) f.at[slot % f.at.len] = 0;
        if (f.fail_warm and restored_at != 0) return abi.Verdict.refuse(.failed, "fake setup failed");
        if (prompt.len != 4 or prompt.slice()[3] != 16) return abi.Verdict.refuse(.failed, "unexpected prompt");
        return .ok;
    }
    fn restoreAt(m: *anyopaque, slot: u32, snap: abi.Handle, pos: u64) callconv(.c) abi.Verdict {
        const f = get(m);
        f.calls += 1;
        f.restores += 1;
        f.slot = slot;
        if (f.fail_restore) return abi.Verdict.refuse(.failed, "fake restore failed");
        if (snap != m or pos != f.ids.len) return abi.Verdict.refuse(.failed, "invalid restore");
        f.at[slot % f.at.len] = pos;
        return .ok;
    }
    fn releaseSlot(m: *anyopaque, slot: u32) callconv(.c) void {
        const f = get(m);
        f.at[slot % f.at.len] = 0;
    }
    fn forward(m: *anyopaque, step: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
        const f = get(m);
        if (f.fail_step) return .refuse(.failed, "fake step failed");
        for (step.slots.slice(), step.positions.slice()) |slot, pos| {
            const at = &f.at[slot % f.at.len];
            if (at.* != pos) return .refuse(.failed, "the slot stands elsewhere");
            at.* += step.rows;
        }
        return .ok;
    }
    fn bytes(m: *anyopaque, snap: abi.Handle) callconv(.c) u64 {
        const f = get(m);
        std.debug.assert(snap == m);
        f.calls += 1;
        return f.resident;
    }
    fn free(m: *anyopaque, snap: abi.Handle) callconv(.c) void {
        const f = get(m);
        std.debug.assert(snap == m);
        f.calls += 1;
        f.frees += 1;
    }
    fn importPlan(m: *anyopaque, header: abi.Str, out: *u64) callconv(.c) abi.Verdict {
        const f = get(m);
        f.calls += 1;
        out.* = 0;
        if (!f.disk) return abi.Verdict.refuse(.unsupported, "fake disk planning unavailable");
        if (!std.mem.eql(u8, header.slice(), "codec")) return abi.Verdict.refuse(.failed, "unexpected header");
        out.* = 6144;
        return .ok;
    }
    fn exportArrays(m: *anyopaque, snap: abi.Handle, out: *abi.AuxExport) callconv(.c) abi.Verdict {
        const f = get(m);
        f.calls += 1;
        if (!f.disk) return abi.Verdict.refuse(.unsupported, "fake disk export unavailable");
        if (snap != m) return abi.Verdict.refuse(.failed, "foreign snapshot");
        if (out.tensor_cap < 1 or out.names_cap < 4 or out.header_cap < 5)
            return abi.Verdict.refuse(.too_large, "fake export storage too small");
        @memcpy(out.names.?[0..4], "rows");
        @memcpy(out.header.?[0..5], "codec");
        out.tensors.?[0] = .{ .name = .of(out.names.?[0..4]), .array = .{ .ctx = m } };
        out.tensor_len = 1;
        out.names_len = 4;
        out.header_len = 5;
        return .ok;
    }
    fn importArrays(m: *anyopaque, ids: abi.Span(u32), header: abi.Str, arrays: abi.Span(abi.AuxTensor), out: *abi.Handle) callconv(.c) abi.Verdict {
        const f = get(m);
        f.calls += 1;
        out.* = null;
        if (!f.disk) return abi.Verdict.refuse(.unsupported, "fake disk import unavailable");
        if (!std.mem.eql(u32, ids.slice(), &f.ids) or !std.mem.eql(u8, header.slice(), "codec"))
            return abi.Verdict.refuse(.failed, "unexpected import identity");
        if (arrays.len != 1) return abi.Verdict.refuse(.failed, "unexpected tensor count");
        const tensor = arrays.slice()[0];
        if (!std.mem.eql(u8, tensor.name.slice(), "rows") or tensor.array.ctx != m)
            return abi.Verdict.refuse(.failed, "unexpected tensor");
        out.* = m;
        return .ok;
    }
    fn importPlanDetails(_: *anyopaque, _: abi.Str, out: *abi.AuxImportPlan) callconv(.c) abi.Verdict {
        out.* = .{ .peak = 7, .loaded = 11, .destination = 22 };
        return .ok;
    }
    const hooks: abi.AuxHooks = .{
        .reserve = undefined,
        .commit = undefined,
        .snapshot = &snapshot,
        .restore_at = &restoreAt,
        .slice = undefined,
        .handoff = undefined,
        .free = &free,
        .bytes = &bytes,
        .enabled = &enabled,
        .describe = &describe,
        .prefix_key = &prefixKey,
        .begin_prompt = &beginPrompt,
        .import_plan = &importPlan,
        .export_arrays = &exportArrays,
        .import_arrays = &importArrays,
    };
    const weights: abi.WeightHooks = .{};

    fn table(cache: *const abi.CacheHooks) abi.ModelTable {
        return .{ .name = .of("aux_fixture"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = cache, .weights = &weights };
    }
};

test "tensor prefix requires worker agreement before binding" {
    const cache = @import("../cache/prefix_cache.zig");
    const Local = struct {
        fn resumeLocal(_: *anyopaque, _: u32, _: abi.Span(u32), _: abi.Array) callconv(.c) u64 {
            return 2;
        }
        const drafter: abi.NativeDrafter = undefined;
    };
    var fake: AuxFake = .{};
    var table = AuxFake.table(&.{ .aux = &AuxFake.hooks, .resume_prompt = &Local.resumeLocal });
    table.spec = &.{ .native_drafter = &Local.drafter };
    table.dist = &.{ .plan = undefined, .serve = undefined };
    table.release_slot = &AuxFake.releaseSlot;
    var plugin: plugin_config.Binding = .{ .table = &table, .parsed = .{ .caps = .{ .owns_decode_state = true } } };
    var peer: distributed.Peer = .{ .link = .{ .group = undefined, .rank = 0, .size = 3 }, .mode = .tensor, .model = "", .split = null, .ready = true };
    var bound: Bound = .{ .table = &table, .model = &fake, .dist_peer = &peer };
    var x: Transformer = undefined;
    x.plugin = &bound;
    x.config = .{ .plugin = &plugin };
    try std.testing.expect(tensorPrefixCapable(&x));
    peer.remotes[1].prefix_capable = true;
    peer.mirror_prefix = peer.workersSupportPrefix();
    try std.testing.expect(cache.ModuleBinding.init(&x) == null);
    try std.testing.expect(!cache.HotPrefixCache.shouldUseInstance(&x.config, false, &x));
    var ctx: ForwardCtx = undefined;
    ctx.plugin_slot = 1;
    try std.testing.expect(resumePrompt(&x, &ctx, 0, &fake.ids, null) == null);
    try std.testing.expect(nativeDrafter(&x) == null);
    peer.remotes[2].prefix_capable = true;
    peer.mirror_prefix = peer.workersSupportPrefix();
    try std.testing.expect(cache.HotPrefixCache.shouldUseInstance(&x.config, false, &x));
    try std.testing.expect(cache.ModuleBinding.init(&x).?.peer == &peer);
    peer.tensor_slots = 2;
    peer.mirror_prefix = peer.workersSupportPrefix();
    try std.testing.expect(cache.ModuleBinding.init(&x).?.peer == &peer);
    peer.remotes[1].prefix_capable = false;
    peer.mirror_prefix = peer.workersSupportPrefix();
    try std.testing.expect(cache.ModuleBinding.init(&x).?.peer == null);
    try std.testing.expect(!cache.HotPrefixCache.shouldUseInstance(&x.config, false, &x));
    bound.dist_peer = null;
    try std.testing.expectEqual(2, resumePrompt(&x, &ctx, 0, &fake.ids, null).?);
    try std.testing.expect(nativeDrafter(&x) != null);
    fake.on = false;
    try std.testing.expect(!tensorPrefixCapable(&x));
    fake.on = true;
    plugin.parsed.caps.prefix_cache = false;
    try std.testing.expect(!tensorPrefixCapable(&x));
}

/// Rank zero and two workers in one process: the workers' bookkeeping is the served one, every rank's plugin a fake.
const PrefixRanks = struct {
    const prefix = @import("../cluster/tensor_prefix.zig");
    const prefix_cache = @import("../cache/prefix_cache.zig");
    const prefill = @import("../prefill.zig");
    const wire = @import("../../../sdk/util/wire.zig");
    const Slot = @import("../slot.zig").Slot;
    const ids = [_]u32{ 4, 8, 15, 16 };

    table: abi.ModelTable,
    models: [3]AuxFake = @splat(.{}),
    bounds: [3]Bound = undefined,
    xs: [3]Transformer = undefined,
    loaded: @import("../../../host/registry/registry.zig").LoadedModel = undefined,
    peer: distributed.Peer = undefined,
    kv: KVCache,
    held: [2]prefix.Worker = undefined,
    live: [2]distributed.TensorWorker = undefined,
    room: [2]u64 = @splat(std.math.maxInt(u64)),
    sent: wire.Msg = undefined,
    ack: ?wire.Msg = null,
    corrupt: bool = false,
    prompt: []const u32 = &ids,
    /// What the request that ends generated, all of it read by the model.
    answer: []const u32 = &.{},
    /// Tokens the model read past them.
    ahead: usize = 0,

    fn init(r: *PrefixRanks, slots: u32) !void {
        const a = std.testing.allocator;
        r.* = .{ .table = AuxFake.table(&.{ .aux = &AuxFake.hooks }), .kv = try KVCache.init(a, 1) };
        r.table.release_slot = &AuxFake.releaseSlot;
        r.table.forward = &AuxFake.forward;
        for (&r.bounds, &r.xs, &r.models) |*b, *x, *m| {
            b.* = .{ .table = &r.table, .model = m };
            x.plugin = b;
            x.config = .{};
        }
        r.loaded.transformer = &r.xs[0];
        r.bounds[0].dist_peer = &r.peer;
        r.peer = .{ .link = .{ .group = undefined, .rank = 0, .size = 3 }, .mode = .tensor, .model = "", .split = null, .ready = true, .mirror_prefix = true, .tensor_slots = slots, .split_link = .{ .ctx = r, .rank = 0, .size = 3, .vt = &.{ .send_op = send, .send_now = sendBody, .recv_op = recv, .recv_now = undefined } } };
        for (&r.held, &r.live, 1..) |*h, *w, i| {
            h.* = .{ .xfm = &r.xs[i], .allocator = a };
            w.* = .{ .allocator = a, .config = &.{}, .bound = &r.bounds[i], .s = .{ .ctx = null }, .base = .{ .kv = &r.kv }, .limit = slots, .prefix = h };
        }
    }
    fn deinit(r: *PrefixRanks) void {
        for (&r.held, &r.live) |*h, *w| {
            w.deinit();
            h.deinit();
        }
        r.kv.deinit();
    }

    fn get(ctx: *const anyopaque) *PrefixRanks {
        return @ptrCast(@alignCast(@constCast(ctx)));
    }
    fn deliver(r: *PrefixRanks, rank: u32, body: []const i32) !void {
        const w = &r.live[rank - 1];
        if (r.sent[0] != distributed.OP_PLUGIN_PREFIX) return w.handle(r.sent, body);
        r.ack = try r.held[rank - 1].accept(w, r.sent, body, r.room[rank - 1]);
    }
    fn send(ctx: *const anyopaque, m: wire.Msg, rank: u32) !void {
        const r = get(ctx);
        try std.testing.expect(r.ack == null);
        r.sent = m;
        const ids_follow = m[0] == distributed.OP_PLUGIN_PREFIX and prefix.Op.carriesIds(m[1]);
        if (!ids_follow and try r.live[rank - 1].payloadLen(m) == 0) try r.deliver(rank, &.{});
    }
    fn sendBody(ctx: *const anyopaque, a: mlx.mlx_array, rank: u32) !void {
        try get(ctx).deliver(rank, mlx.mlx_array_data_int32(a).?[0..mlx.mlx_array_size(a)]);
    }
    fn recv(ctx: *const anyopaque, _: u32) !wire.Msg {
        const r = get(ctx);
        defer r.ack = null;
        var m = r.ack.?;
        if (r.corrupt) m[4] += 1;
        return m;
    }

    fn request(r: *PrefixRanks, slot: *Slot, hc: *prefix_cache.HotPrefixCache) !usize {
        slot.model = &r.loaded;
        slot.prefix_cache = hc;
        slot.ctx.plugin_slot = 0;
        slot.full_prompt = @constCast(r.prompt);
        slot.skip_prefix_cache = false;
        slot.module_boundary = null;
        slot.module_start = null;
        slot.cache_variant = 0;
        slot.media = &.{};
        slot.mrope_pos = null;
        slot.vision_embeddings = null;
        slot.has_tools = false;
        slot.cache.config = .dense;
        return prefill.restoreModulePrompt(undefined, slot, prefix_cache.ModuleBinding.init(&r.xs[0]).?);
    }
    /// Ends `slot` up to its release. True when its prompt was kept, which every rank then holds.
    fn commit(r: *PrefixRanks, slot: *Slot) !bool {
        return r.keep(slot, @import("../commit.zig").commitSlotIfApplicable);
    }
    fn keep(r: *PrefixRanks, slot: *Slot, how: fn (*@import("../scheduler.zig").Scheduler, *Slot) void) !bool {
        for (&r.models) |*m| m.captured = true;
        var sch = @import("../commit.zig").cacheScheduler(std.testing.allocator);
        var gen: @import("../generate.zig").Generator = undefined;
        gen.ctx.plugin_slot = slot.ctx.plugin_slot;
        gen.generated_ids = .empty;
        defer gen.generated_ids.deinit(std.testing.allocator);
        gen.unforwarded_tail = 0;
        gen.forwarded_stop_len = 0;
        if (r.answer.len > 0) {
            try gen.generated_ids.appendSlice(std.testing.allocator, r.answer);
            gen.ctx = slot.ctx;
            slot.cache.step = slot.full_prompt.len + r.answer.len + r.ahead;
            slot.moe_seq_offset = slot.cache.step;
        }
        slot.legacy_gen = gen;
        slot.error_code = null;
        slot.was_pad_only = false;
        slot.cancelled = .init(false);
        slot.cache_key = 0;
        slot.session = 0;
        const before = slot.prefix_cache.?.entries.items.len;
        how(&sch, slot);
        const after = slot.prefix_cache.?.entries.items.len;
        for (&r.held) |*h| try std.testing.expectEqual(after, h.held.count());
        return after > before;
    }
    /// One step of the generations in `gens`, each at its position, through rank zero's own driver.
    fn step(r: *PrefixRanks, gens: []const u32, at: []const u32, tokens: []const u32) !void {
        var out: abi.ForwardOut = .{};
        try callTensor(&r.bounds[0], &r.peer, &.{ .mode = if (gens.len > 1) .batched_rows else if (tokens.len > 1) .prefill else .decode, .rows = @intCast(tokens.len / gens.len), .tokens = .of(tokens), .slots = .of(gens), .positions = .of(at) }, &out, &.{});
    }
    /// Every rank's plugin and both workers' own counts have `gen` at `pos`.
    fn expectAt(r: *PrefixRanks, gen: u32, pos: usize) !void {
        for (&r.models) |*m| try std.testing.expectEqual(pos, m.at[gen % m.at.len]);
        for (&r.live) |*w| try std.testing.expectEqual(pos, w.states.get(gen).?.pos);
    }
};

/// `PrefixRanks` over a model that keeps nothing itself: its answer reads every row of the host's KV cache, or the last
/// `window` of a ring, and, in `recurrent`, a state no cut brings back.
const HostRanks = struct {
    const ring = 64;
    const Model = struct {
        scale: f32,
        window: u32 = 0,
        answer: f32 = 0,
        /// What the last step was asked for: its spans' ends and where it filed its state.
        spans: [2]u64 = @splat(0),
        filed: u64 = 0,

        fn forward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            const self: *Model = @ptrCast(@alignCast(m));
            self.run(f) catch return .refuse(.failed, "fake step failed");
            if (f.want_hidden) out.hidden = answerRows(f.rows);
            if (f.logits != .none) out.logits = answerRows(if (f.logits == .last_row) 1 else f.rows);
            return .ok;
        }
        fn answerRows(rows: u32) abi.Array {
            const none: [2048]f32 = @splat(0);
            return .{ .ctx = mlx.mlx_array_new_data(&none, &.{ 1, @intCast(rows), 1 }, 3, .float32).ctx };
        }
        fn run(self: *Model, f: *const abi.Forward) !void {
            const s = mlx.gpuStream();
            const at = f.caches.slice()[0];
            self.spans = if (f.prompt_spans.len == 2) f.prompt_spans.slice()[0..2].* else @splat(0);
            self.filed = 0;
            var rows: [2048]f32 = undefined;
            for (f.tokens.slice(), rows[0..f.rows]) |token, *row| row.* = self.scale * @as(f32, @floatFromInt(token));
            const k = mlx.mlx_array_new_data(&rows, &.{ 1, 1, @intCast(f.rows), 1 }, 4, .float32);
            defer _ = mlx.mlx_array_free(k);
            var view: abi.KvView = .{};
            const row: abi.Array = .{ .ctx = k.ctx };
            const appended = if (self.window > 0) cache_ops.ops.append_ring(at, 0, row, row, self.window, self.window, ring, .{ .ctx = s.ctx }, &view) else cache_ops.ops.append(at, 0, row, row, 0, .{ .ctx = s.ctx }, &view);
            if (!appended.isOk()) return error.Append;
            defer cache_ops.ops.release(&view);
            var flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(flat);
            try mlx.check(mlx.mlx_contiguous(&flat, .{ .ctx = view.k.ctx }, false, s));
            try mlx.check(mlx.mlx_array_eval(flat));
            const held = mlx.mlx_array_data_float32(flat).?[0..mlx.mlx_array_size(flat)];
            const n = f.positions.slice()[0] + f.rows;
            if (held.len != if (self.window > 0) @min(n, self.window) else n) return error.WrongRows;
            self.answer = 0;
            for (held, n - held.len + 1..) |v, i| self.answer += v * @as(f32, @floatFromInt(i % 7));
            const slot: *cache_ops.Slot = @ptrCast(@alignCast(at.?));
            if (slot.ssm.len == 0) return;
            const old: mlx.mlx_array = .{ .ctx = cache_ops.ops.state(at, 0, .ssm).ctx };
            if (old.ctx != null) try mlx.check(mlx.mlx_array_eval(old));
            var state: f32 = if (old.ctx == null) 0 else mlx.mlx_array_data_float32(old).?[0];
            for (rows[0..f.rows], f.positions.slice()[0]..) |*v, pos| {
                for (f.ssm_checkpoints.slice()) |want| if (want == pos) {
                    const now = mlx.mlx_array_new_data(&state, &.{1}, 1, .float32);
                    defer _ = mlx.mlx_array_free(now);
                    if (!cache_ops.ops.checkpointOp().?(at, pos, .of(&.{.{ .layer = 0, .ssm = .{ .ctx = now.ctx } }})).isOk()) return error.Checkpoint;
                    self.filed = pos;
                };
                state += v.*;
                v.* = state;
            }
            if (f.mode == .verify) {
                const seq = mlx.mlx_array_new_data(&rows, &.{ @intCast(f.rows), 1, 1, 1, 1 }, 5, .float32);
                defer _ = mlx.mlx_array_free(seq);
                if (!cache_ops.ops.set_state(at, 0, .state_seq, .{ .ctx = seq.ctx }).isOk()) return error.State;
                const window = mlx.mlx_array_new_data(&rows, &.{ 1, @intCast(f.rows + 1), 1 }, 3, .float32);
                defer _ = mlx.mlx_array_free(window);
                if (!cache_ops.ops.set_state(at, 0, .conv_input, .{ .ctx = window.ctx }).isOk()) return error.State;
            }
            const next = mlx.mlx_array_new_data(&state, &.{1}, 1, .float32);
            defer _ = mlx.mlx_array_free(next);
            if (!cache_ops.ops.set_state(at, 0, .ssm, .{ .ctx = next.ctx }).isOk()) return error.State;
            self.answer += 1000 * state;
        }
    };

    r: PrefixRanks = undefined,
    models: [3]Model = .{ .{ .scale = 1 }, .{ .scale = 2 }, .{ .scale = 3 } },
    hosts: [3]HostPrefix = undefined,
    ssm: [3]SSMCacheEntry = undefined,
    kv: KVCache = undefined,
    slot: PrefixRanks.Slot = undefined,
    recurrent: bool,
    /// Tokens a prompt's step reads where the layer has a window.
    wide: usize = ring,

    fn init(h: *HostRanks, slots: u32) !void {
        const a = std.testing.allocator;
        try h.r.init(slots);
        h.r.table.cache = &.{};
        h.r.table.release_slot = null;
        h.r.table.forward = &Model.forward;
        h.kv = try KVCache.init(a, 1);
        for (&h.ssm) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
        for (&h.r.bounds, &h.models, &h.hosts) |*b, *m, *p| {
            p.* = .{ .allocator = a, .s = mlx.gpuStream() };
            b.model = m;
            b.host_prefix = p;
        }
        h.r.xs[0].batched_kv_append_override = null;
        for (&h.r.live, h.ssm[1..]) |*w, *e| {
            w.s = mlx.gpuStream();
            if (h.recurrent) w.base.ssm = e[0..1];
        }
    }
    fn deinit(h: *HostRanks) void {
        for (&h.hosts) |*p| p.deinit();
        h.r.deinit();
        h.kv.deinit();
        for (&h.ssm) |*e| {
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
        }
    }
    /// Reads `prompt` in the generator's steps: up to its last token, or to the checkpoint of a recurrent model.
    fn read(h: *HostRanks, prompt: []const u32, hc: *PrefixRanks.prefix_cache.HotPrefixCache) !usize {
        const restored = try h.open(prompt, hc);
        try h.rest(restored);
        return restored;
    }
    fn open(h: *HostRanks, prompt: []const u32, hc: *PrefixRanks.prefix_cache.HotPrefixCache) !usize {
        h.r.prompt = prompt;
        h.slot.ctx = .{ .cache = &h.slot.cache, .moe_seq_offset = &h.slot.moe_seq_offset, .ssm_entries = if (h.recurrent) h.ssm[0..1] else null, .capture_hidden = null, .vision_embeddings = null };
        h.slot.cache = h.kv;
        return h.r.request(&h.slot, hc);
    }
    fn rest(h: *HostRanks, restored: usize) !void {
        defer h.kv = h.slot.cache;
        const prompt = h.r.prompt;
        const last = @max(restored, prompt.len - @min(prompt.len, @as(usize, if (h.recurrent) 31 else 1)));
        var pos = restored;
        while (pos < last) {
            const end = @min(last, pos + if (h.models[0].window > 0) h.wide else 2048);
            try h.step(pos, prompt[pos..end]);
            pos = end;
        }
        try h.step(last, prompt[last..]);
    }
    fn step(h: *HostRanks, pos: usize, tokens: []const u32) !void {
        const id = h.slot.ctx.plugin_slot;
        const reads = pos < h.r.prompt.len;
        var at = slotFor(&h.r.xs[0], &h.slot.ctx);
        var out: abi.ForwardOut = .{};
        defer _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
        try callTensor(&h.r.bounds[0], &h.r.peer, &.{ .mode = if (tokens.len == 1) .decode else if (reads) .prefill else .verify, .prefill = tokens.len > 1 and reads, .logits = .last_row, .rows = @intCast(tokens.len), .tokens = .of(tokens), .slots = .of(&.{id}), .positions = .of(&.{@as(u32, @intCast(pos))}), .caches = .of(&.{at.handle()}), .cache_ops = &cache_ops.ops }, &out, &.{});
    }
    /// The token at `pos`, or with it two drafts that both miss. The workers go back at their next step.
    fn reply(h: *HostRanks, pos: usize, token: u32, drafts: bool) !void {
        if (!drafts) return h.step(pos, &.{token});
        const s = mlx.gpuStream();
        try h.step(pos, &.{ token, 40, 41 });
        try h.slot.cache.truncate(pos + 1, s);
        h.kv = h.slot.cache;
        if (!h.recurrent) return;
        try entry_mod.ssmRollbackFromCapture(&h.ssm[0], 0, 3, s);
        entry_mod.ssmFreeSpecCapture(&h.ssm[0]);
    }
    fn answers(h: *const HostRanks) [3]f32 {
        return .{ h.models[0].answer, h.models[1].answer, h.models[2].answer };
    }
};

test "tensor prefix keeps a host model's prompt on every rank, and its next turn answers as a cold one" {
    const t = std.testing;
    var first: [50]u32 = undefined;
    for (&first, 0..) |*id, i| id.* = @intCast(3 + i * 5 % 97);
    // The next turn leaves the first prompt within its last tokens.
    var second: [60]u32 = undefined;
    for (&second, 0..) |*id, i| id.* = if (i < 40) first[i] else @intCast(200 + i);
    const scheduler = @import("../scheduler.zig");
    const Fits = struct {
        var beside: bool = true;
        fn call(_: *const ModelConfig, _: usize, _: u32, _: @import("../cache/kv_quant.zig").KVQuantConfig, _: u64, _: u64, _: bool, _: bool) bool {
            return beside;
        }
    };
    const old_fits = scheduler.prefill_admission_fits;
    defer scheduler.prefill_admission_fits = old_fits;
    scheduler.prefill_admission_fits = &Fits.call;
    var config: ModelConfig = .{};
    for ([_]bool{ false, true }) |recurrent| for ([_]u32{ 0, 2 }) |slots| {
        var cold: [3]f32 = undefined;
        for ([_]?bool{ null, true, false }) |beside| {
            const warm = beside != null;
            var h: HostRanks = .{ .recurrent = recurrent };
            try h.init(slots);
            defer h.deinit();
            var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 4);
            defer hc.deinit();
            if (beside) |room| {
                h.r.loaded.config = &config;
                h.slot.max_tokens = 1;
                h.slot.enable_mtp = false;
                Fits.beside = room;
                try t.expectEqual(0, try h.read(&first, &hc));
                // Without room for a second KV the prompt waits for the end of its answer.
                try t.expectEqual(room, try h.r.keep(&h.slot, @import("../commit.zig").commitPromptBoundary));
                try h.step(first.len, &.{77});
                try t.expectEqual(!room, try h.r.commit(&h.slot));
                settle.release(&h.r.xs[0], &h.slot.ctx);
            }
            const restored = try h.read(&second, &hc);
            try t.expectEqual(if (warm) first.len - 31 else 0, restored);
            if (warm) try t.expectEqual(cold, h.answers()) else cold = h.answers();
            settle.release(&h.r.xs[0], &h.slot.ctx);
        }
    };
}

// Bar: a step past the prompt's target leaves every rank the state at one position, which the next turn goes on from;
// a restored rest within the backoff is read as one span on every rank.
test "tensor prefix keeps the state a host model files inside a step, on every rank" {
    const t = std.testing;
    var ids: [90]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(3 + i * 5 % 97);
    // One conversation: a cold short prompt, one whose rest is within the backoff, a longer one, the same again.
    const turns = [_]struct { len: usize, restored: usize, at: usize, folded: bool = true }{
        .{ .len = 13, .restored = 0, .at = 12 },
        .{ .len = 25, .restored = 12, .at = 0, .folded = false },
        .{ .len = 80, .restored = 12, .at = 49 },
        .{ .len = 80, .restored = 49, .at = 49, .folded = false },
    };
    for ([_]bool{ false, true }) |recurrent| for ([_]u32{ 0, 2 }) |slots| {
        var h: HostRanks = .{ .recurrent = recurrent };
        try h.init(slots);
        defer h.deinit();
        for (&h.hosts) |*p| p.folds = true;
        var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 4);
        defer hc.deinit();
        for (turns) |turn| {
            const prompt = ids[0..turn.len];
            try t.expectEqual(turn.restored, try h.open(prompt, &hc));
            try h.step(turn.restored, prompt[turn.restored..]);
            h.kv = h.slot.cache;
            const warm = h.answers();
            const spans: [2]u64 = if (turn.folded) .{ turn.at, turn.len } else @splat(0);
            for (&h.models, &h.hosts) |*m, *p| {
                try t.expectEqual(spans, m.spans);
                try t.expectEqual(if (turn.folded and recurrent) turn.at else 0, m.filed);
                try t.expectEqual(turn.at, p.live.get(h.slot.ctx.plugin_slot).?.n);
            }
            try t.expectEqual(turn.folded, try h.r.commit(&h.slot));
            settle.release(&h.r.xs[0], &h.slot.ctx);

            var cold: HostRanks = .{ .recurrent = recurrent };
            try cold.init(slots);
            defer cold.deinit();
            var none = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 1);
            defer none.deinit();
            try t.expectEqual(0, try cold.read(prompt, &none));
            try t.expectEqual(cold.answers(), warm);
            settle.release(&cold.r.xs[0], &cold.slot.ctx);
        }
    };
}

// Bar: a group whose engine does not fold ends its loop one token before the prompt's end, and then no rank's model is
// handed spans. A step that failed keeps no prompt.
test "tensor prefix asks for a state inside a step only where rank zero folds, and drops it when the step fails" {
    const t = std.testing;
    const Refuse = struct {
        fn forward(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
            return .refuse(.failed, "fake step failed");
        }
    };
    var ids: [80]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(3 + i * 5 % 97);
    var h: HostRanks = .{ .recurrent = false };
    try h.init(2);
    defer h.deinit();
    for (&h.hosts) |*p| p.folds = true;
    var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 4);
    defer hc.deinit();
    _ = try h.open(&ids, &hc);
    try h.step(0, ids[0..79]);
    for (&h.models) |*m| try t.expectEqual(@as([2]u64, @splat(0)), m.spans);
    try h.step(79, ids[79..]);
    h.kv = h.slot.cache;
    settle.release(&h.r.xs[0], &h.slot.ctx);

    _ = try h.open(&ids, &hc);
    defer h.kv = h.slot.cache;
    defer settle.release(&h.r.xs[0], &h.slot.ctx);
    h.r.table.forward = &Refuse.forward;
    var at = slotFor(&h.r.xs[0], &h.slot.ctx);
    var out: abi.ForwardOut = .{};
    try t.expectError(error.PluginForwardFailed, callTensor(&h.r.bounds[0], null, &.{ .mode = .prefill, .prefill = true, .rows = 80, .tokens = .of(&ids), .slots = .of(&.{h.slot.ctx.plugin_slot}), .positions = .of(&.{0}), .caches = .of(&.{at.handle()}), .cache_ops = &cache_ops.ops }, &out, &.{}));
    try t.expectEqual(0, h.hosts[0].live.get(h.slot.ctx.plugin_slot).?.n);
}

test "tensor prefix cuts a host model's saved prompt to what another one shares, on every rank" {
    const t = std.testing;
    var first: [50]u32 = undefined;
    for (&first, 0..) |*id, i| id.* = @intCast(3 + i * 5 % 97);
    var other: [45]u32 = undefined;
    for (&other, 0..) |*id, i| id.* = if (i < 12) first[i] else @intCast(300 + i);
    for ([_]bool{ false, true }) |recurrent| for ([_]u32{ 0, 2 }) |slots| {
        var answers: [2][3]f32 = undefined;
        var after: [2][3]f32 = undefined;
        for (&answers, &after, [_]bool{ false, true }) |*answer, *again, warm| {
            var h: HostRanks = .{ .recurrent = recurrent };
            try h.init(slots);
            defer h.deinit();
            var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 4);
            defer hc.deinit();
            if (warm) {
                _ = try h.read(&first, &hc);
                try t.expect(try h.r.commit(&h.slot));
                settle.release(&h.r.xs[0], &h.slot.ctx);
            }
            // A recurrent state stands only where it was taken.
            try t.expectEqual(@as(usize, if (warm and !recurrent) 12 else 0), try h.read(&other, &hc));
            answer.* = h.answers();
            settle.release(&h.r.xs[0], &h.slot.ctx);
            // The cut left the saved prompt whole.
            try t.expectEqual(if (warm) first.len - 31 else 0, try h.read(&first, &hc));
            again.* = h.answers();
            settle.release(&h.r.xs[0], &h.slot.ctx);
            if (!warm or recurrent) continue;
            // The last rank lost its part: every rank reads the prompt cold, and the entry goes.
            const lost = &h.r.held[1];
            var it = lost.held.iterator();
            const part = it.next().?;
            auxFree(lost.xfm, part.value_ptr.*);
            lost.held.removeByPtr(part.key_ptr);
            try t.expectEqual(0, try h.read(&other, &hc));
            try t.expectEqual(answer.*, h.answers());
            try t.expectEqual(0, hc.entryCount());
            settle.release(&h.r.xs[0], &h.slot.ctx);
        }
        try t.expectEqual(answers[0], answers[1]);
        try t.expectEqual(after[0], after[1]);
    };
}

test "tensor prefix saves the start two prompts share for a recurrent host model, on every rank" {
    try expectSharedStart(false);
}

// Bar: the engine folds a group's prompt tail (`dispatch.foldsPromptTail`), and the saved start stands where it did.
test "tensor prefix saves the start two prompts share from a folded prompt tail" {
    const nax = @import("../../../sdk/blocks/linear/verify_qmm_nax.zig");
    const probed = nax.vqmm_nax_probe_override;
    nax.vqmm_nax_probe_override = true;
    defer nax.vqmm_nax_probe_override = probed;
    try expectSharedStart(true);
}

fn expectSharedStart(folds: bool) !void {
    const t = std.testing;
    const shell = @import("../modules/shell.zig");
    const Generator = @import("../generate.zig").Generator;
    var prompts: [3][4500]u32 = undefined;
    for (&prompts, 0..) |*p, k| for (p, 0..) |*id, i| {
        id.* = @intCast(1 + (if (i < 4400) i else i + k) % 5);
    };
    const Turns = struct {
        fn count(n: *anyopaque) void {
            @as(*u32, @ptrCast(@alignCast(n))).* += 1;
        }
        fn bill(_: *const abi.Parsed, _: *const abi.Shape, _: *abi.Bill) callconv(.c) void {}
    };
    var cold: [3][3]f32 = undefined;
    for (&cold, &prompts) |*answer, *prompt| {
        var h: HostRanks = .{ .recurrent = true };
        try h.init(0);
        defer h.deinit();
        var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 2);
        defer hc.deinit();
        _ = try h.read(prompt, &hc);
        answer.* = h.answers();
        settle.release(&h.r.xs[0], &h.slot.ctx);
    }
    var h: HostRanks = .{ .recurrent = true };
    try h.init(4);
    defer h.deinit();
    var parsed: plugin_config.Binding = .{ .table = &h.r.table, .parsed = .{ .caps = .{ .folds_prompt_tail = folds } } };
    h.r.table.bill = &Turns.bill;
    h.r.xs[0] = try shell.moduleShell(t.allocator, .{ .plugin = &parsed, .num_hidden_layers = 1, .vocab_size = 1, .has_sliding_window = false }, mlx.mlx_default_cpu_stream_new());
    h.r.xs[0].plugin = &h.r.bounds[0];
    defer {
        h.r.xs[0].plugin = null;
        h.r.xs[0].deinit();
    }
    // One rank without the NAX kernels keeps the engine from folding. `null`: every rank has them.
    const nax = @import("../../../sdk/blocks/linear/verify_qmm_nax.zig");
    const probed = nax.vqmm_nax_probe_override;
    for ([_]?usize{ 0, 1, 2, null }) |without| {
        defer nax.vqmm_nax_probe_override = probed;
        for (&h.hosts, h.r.xs[0..], 0..) |*p, *x, rank| {
            nax.vqmm_nax_probe_override = rank != without;
            p.folds = rankFolds(parsed.parsed.caps, &h.r.xs[0].config);
            if (rank > 0) h.r.peer.remotes[rank].takeReady(distributed.readyMsg(0, distributed.prefixWord(x), 0, 0));
        }
        nax.vqmm_nax_probe_override = without != 0;
        try t.expectEqual(folds and without == null, h.r.xs[0].foldsPromptTail());
    }
    var tok: @import("../../../sdk/tokenizer/tokenizer.zig").Tokenizer = undefined;
    h.r.loaded.tokenizer = &tok;
    h.r.loaded.config = null;
    h.slot.allocator = t.allocator;
    var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 8);
    defer hc.deinit();
    var sch = @import("../commit.zig").cacheScheduler(t.allocator);
    sch.queue_mu = .init;
    sch.pending = .empty;
    sch.prefilling_from = 0;
    sch.n_prefilling = 0;
    {
        // KV rows alone are cut from the saved prompt instead.
        var kv: HostRanks = .{ .recurrent = false };
        try kv.init(4);
        defer kv.deinit();
        var saved = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 2);
        defer saved.deinit();
        _ = try kv.read(&prompts[0], &saved);
        try t.expect(try kv.r.commit(&kv.slot));
        settle.release(&kv.r.xs[0], &kv.slot.ctx);
        try t.expectEqual(4400, try kv.read(&prompts[1], &saved));
        const binding = PrefixRanks.prefix_cache.ModuleBinding.init(&kv.r.xs[0]).?;
        try t.expectEqual(null, PrefixRanks.prefill.sharedCut(&sch, &kv.slot, binding, 0));
        settle.release(&kv.r.xs[0], &kv.slot.ctx);
    }
    // The first prompt finds nothing, the second saves the start, the third goes on from it.
    for (&prompts, cold, [_]usize{ 0, 0, 4322 }, [_]?usize{ null, 4352, null }, [_]usize{ 1, 3, 4 }) |*prompt, answer, took, want, held| {
        const binding = PrefixRanks.prefix_cache.ModuleBinding.init(&h.r.xs[0]).?;
        defer h.kv = h.slot.cache;
        var at = try h.open(prompt, &hc);
        try t.expectEqual(took, at);
        const cut = PrefixRanks.prefill.sharedCut(&sch, &h.slot, binding, at);
        try t.expectEqual(want, cut);
        if (cut) |c| {
            var turns: u32 = 0;
            // Rank zero's own list stays empty, and it must not warn of that.
            var tmp = t.tmpDir(.{});
            defer tmp.cleanup();
            var dir: [512]u8 = undefined;
            var path: [600]u8 = undefined;
            try log.openFile(try std.fmt.bufPrint(&path, "{s}/log", .{dir[0..try tmp.dir.realPath(t.io, &dir)]}), 0);
            defer log.closeFile();
            const sinks = log.sinks_shared.get();
            const level = sinks.current_level;
            sinks.current_level = .warn;
            defer sinks.current_level = level;
            const chunks: Generator.InitOptions = .{ .ctx = h.slot.ctx, .skip_lazy_preforward = true, .ssm_checkpoint_stride = 8192, .ssm_checkpoint_max = 2, .pinned_prefill_chunk = 1024, .interleave_hook = .{ .ctx = &turns, .call = &Turns.count } };
            at = try PrefixRanks.prefill.readSharedStart(&sch, &h.slot, binding, at, c, chunks);
            try t.expectEqual(c - 30, at);
            try t.expectEqual(3, turns);
            for (&h.models) |*m| try t.expectEqual(if (folds) at else 0, m.filed);
            try t.expectEqual(0, sinks.sink_bytes);
        }
        try h.rest(at);
        try t.expectEqual(answer, h.answers());
        try t.expectEqual(1, h.r.bounds[0].tensor_live);
        try t.expect(try h.r.commit(&h.slot));
        try t.expectEqual(held, hc.entryCount());
        settle.release(&h.r.xs[0], &h.slot.ctx);
        try t.expectEqual(0, h.r.bounds[0].tensor_live);
    }
    // Waiting prompts that part within their last tokens go on from the boundary the first one saves at its end.
    var none = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 2);
    defer none.deinit();
    defer h.kv = h.slot.cache;
    try t.expectEqual(0, try h.open(&prompts[2], &none));
    defer settle.release(&h.r.xs[0], &h.slot.ctx);
    var late = prompts[2];
    late[4490] = late[4490] % 5 + 1;
    var waits = h.slot;
    var queue = [_]*@TypeOf(waits){&waits};
    sch.pending.items = &queue;
    const binding = PrefixRanks.prefix_cache.ModuleBinding.init(&h.r.xs[0]).?;
    for ([_][]u32{ &prompts[1], &late }, [_]?usize{ 4352, null }) |prompt, want| {
        waits.full_prompt = prompt;
        try t.expectEqual(want, PrefixRanks.prefill.sharedCut(&sch, &h.slot, binding, 0));
    }
}

test "tensor prefix: a turn is not cut at the checkpoint grid, and the next turn finds the same state" {
    const t = std.testing;
    const generate = @import("../generate.zig");
    const Generator = generate.Generator;
    const width = generate.prefillCli().override;
    generate.prefillCli().override = 1024;
    defer generate.prefillCli().override = width;
    var ids: [3600]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(1 + (i * 5 + i / 97) % 5);
    // The grid of 1,024 lies inside the second and the third turn; the fourth parts from the third within its last tokens.
    var parts = ids;
    parts[2390] = parts[2390] % 5 + 1;
    const turns = [_][]const u32{ ids[0..900], ids[0..1500], ids[0..2400], parts[0..2400] };
    const Steps = struct {
        var rows: [16]u32 = undefined;
        var n: usize = 0;
        var first: *HostRanks.Model = undefined;
        fn forward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            if (m == @as(*anyopaque, @ptrCast(first))) {
                rows[n] = f.rows;
                n += 1;
            }
            return HostRanks.Model.forward(m, f, out);
        }
        fn bill(_: *const abi.Parsed, _: *const abi.Shape, _: *abi.Bill) callconv(.c) void {}
    };
    var cold: [turns.len][3]f32 = undefined;
    for (&cold, turns) |*answer, prompt| {
        var h: HostRanks = .{ .recurrent = true };
        try h.init(0);
        defer h.deinit();
        var none = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 2);
        defer none.deinit();
        _ = try h.read(prompt, &none);
        answer.* = h.answers();
        settle.release(&h.r.xs[0], &h.slot.ctx);
    }
    var tok: @import("../../../sdk/tokenizer/tokenizer.zig").Tokenizer = undefined;
    var h: HostRanks = .{ .recurrent = true };
    try h.init(4);
    defer h.deinit();
    var parsed: plugin_config.Binding = .{ .table = &h.r.table, .parsed = .{} };
    h.r.table.bill = &Steps.bill;
    h.r.table.forward = &Steps.forward;
    h.r.xs[0] = try @import("../modules/shell.zig").moduleShell(t.allocator, .{ .plugin = &parsed, .num_hidden_layers = 1, .vocab_size = 1 }, mlx.mlx_default_cpu_stream_new());
    h.r.xs[0].plugin = &h.r.bounds[0];
    defer {
        h.r.xs[0].plugin = null;
        h.r.xs[0].deinit();
    }
    h.r.loaded.tokenizer = &tok;
    h.r.loaded.config = null;
    h.slot.allocator = t.allocator;
    Steps.first = &h.models[0];
    var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 8);
    defer hc.deinit();
    const saved = [_]usize{ 0, 869, 1469, 2369 };
    // One pass up to the 31 tokens before the end, whatever lies between.
    const passes = [_][]const u32{ &.{ 869, 31 }, &.{ 600, 31 }, &.{ 900, 31 }, &.{31} };
    for (turns, cold, saved, passes) |prompt, answer, at, want| {
        defer h.kv = h.slot.cache;
        try t.expectEqual(at, try h.open(prompt, &hc));
        Steps.n = 0;
        const options: Generator.InitOptions = .{ .ctx = h.slot.ctx, .skip_lazy_preforward = true, .ssm_checkpoint_stride = 256, .ssm_checkpoint_max = 8, .ssm_checkpoint_pos_offset = at, .pinned_prefill_chunk = 1024 };
        var read = try Generator.initWithOptions(std.testing.io, t.allocator, &h.r.xs[0], &tok, prompt[at..], 1, .{ .temperature = 0 }, &.{}, options);
        read.ctx.plugin_slot = 0;
        read.deinit(t.allocator);
        try t.expectEqualSlices(u32, want, Steps.rows[0..Steps.n]);
        try t.expectEqual(answer, h.answers());
        // The last turn's state is the one it went on from.
        try t.expectEqual(at != 2369, try h.r.commit(&h.slot));
        settle.release(&h.r.xs[0], &h.slot.ctx);
    }
}

test "tensor prefix cuts a host model's saved prompt as far as its ring still holds the window, on every rank" {
    const t = std.testing;
    const window = 8;
    var first: [300]u32 = undefined;
    for (&first, 0..) |*id, i| id.* = @intCast(3 + i * 5 % 97);
    // The ring dropped its first 192 rows.
    for ([_]usize{ 192 + window, 192 + window - 1 }, [_]usize{ 192 + window, 0 }) |shared, kept| {
        var other: [310]u32 = undefined;
        for (&other, 0..) |*id, i| id.* = if (i < shared) first[i] else @intCast(300 + i);
        var answers: [2][3]f32 = undefined;
        for (&answers, [_]bool{ false, true }) |*answer, warm| {
            var h: HostRanks = .{ .recurrent = false };
            for (&h.models) |*m| m.window = window;
            try h.init(0);
            defer h.deinit();
            var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 4);
            defer hc.deinit();
            if (warm) {
                _ = try h.read(&first, &hc);
                try t.expect(try h.r.commit(&h.slot));
                settle.release(&h.r.xs[0], &h.slot.ctx);
            }
            const restored = try h.read(&other, &hc);
            answer.* = h.answers();
            settle.release(&h.r.xs[0], &h.slot.ctx);
            try t.expectEqual(if (warm) kept else 0, restored);
            if (!warm) continue;
            // Cut or not, the saved prompt still serves its own next turn.
            const again = try h.read(&first, &hc);
            settle.release(&h.r.xs[0], &h.slot.ctx);
            try t.expectEqual(first.len - 1, again);
        }
        try t.expectEqual(answers[0], answers[1]);
    }
}

/// Rows of a full layer and a ring that say which token they are of, and what a cache holds of them.
const Rows = struct {
    const t = std.testing;
    const window = 8;
    const ring = 64;

    fn append(kv: *KVCache, from: usize, n: usize) !void {
        return appendAs(kv, from, n, 0);
    }
    /// Another text's rows, `other` more than its own.
    fn appendAs(kv: *KVCache, from: usize, n: usize, other: usize) !void {
        var v: [512]f32 = undefined;
        for (v[0..n], from + other..) |*x, i| x.* = @floatFromInt(i);
        const k = mlx.mlx_array_new_data(&v, &.{ 1, 1, @intCast(n), 1 }, 4, .float32);
        defer _ = mlx.mlx_array_free(k);
        _ = try kv.update(0, k, k, mlx.gpuStream(), 0);
        _ = try kv.updateSliding(1, k, k, mlx.gpuStream(), window, window, ring);
        kv.step = from + n;
        for (kv.entries) |e| for ([_]mlx.mlx_array{ e.keys, e.values }) |x| try mlx.check(mlx.mlx_array_eval(x));
    }
    fn at(kv: *const KVCache, layer: usize) !usize {
        return @intFromPtr(mlx.mlx_array_data_float32(kv.entries[layer].keys) orelse return error.NoData);
    }
    /// The last `n` rows `layer` holds before `end`.
    fn expect(kv: *const KVCache, layer: usize, end: usize, n: usize) !void {
        const e = kv.entries[layer];
        try t.expectEqual(end, e.offset);
        const held = mlx.mlx_array_data_float32(e.keys).?;
        for (end - n..end) |i| try t.expectEqual(@as(f32, @floatFromInt(i)), held[i - e.base]);
    }
};

// Bar: a prompt whose ring is held for the next turn leaves the full layer's rows to the live request alone, so its
// answer is written in place, and the saved prompt gives back both as they stood at the prompt's end.
test "tensor prefix holds a prompt's rings alone while its answer is written" {
    const t = std.testing;
    const a = t.allocator;
    const s = mlx.gpuStream();
    const window = 8;
    const ring = 64;
    var kv = try KVCache.init(a, 2);
    defer kv.deinit();
    var h: HostPrefix = .{ .allocator = a, .s = s };
    defer h.deinit();
    try h.bind(0, .{ .kv = &kv });
    var prompt: [300]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast(i);
    try t.expect(HostPrefix.hooks.begin_prompt(&h, 0, .of(&prompt), .{}, 0, true).isOk());
    var pos: usize = 0;
    while (pos < 299) : (pos = kv.step) try Rows.append(&kv, pos, @min(ring, 299 - pos));
    const slot: cache_ops.Slot = .{ .kv = &kv };
    h.reach(0, &slot, 299);
    const before = try Rows.at(&kv, 0);
    for (299..400) |i| try Rows.append(&kv, i, 1);
    try t.expectEqual(before, try Rows.at(&kv, 0));
    // An answer long enough that a buffer sized for the prompt would be smaller than the rows it left.
    for (400..1100) |i| try Rows.append(&kv, i, 1);
    try t.expect(1100 > KVCache.nextCapacity(299, 300));

    var snap: abi.Handle = null;
    try t.expect(HostPrefix.hooks.snapshot(&h, 0, &snap).isOk());
    try t.expect(snap != null);
    var info: abi.AuxSnapshotInfo = .{};
    try t.expect(HostPrefix.hooks.describe(&h, snap, &info).isOk());
    try t.expectEqual(299, info.n);
    try t.expectEqual(KVCache.bufferCapacity(kv.entries[0].keys), info.capacity);

    // The next turn: the snapshot goes once its rows are bound, so the request that took it over writes in place too.
    var next = try KVCache.init(a, 2);
    defer next.deinit();
    try h.bind(1, .{ .kv = &next });
    try t.expect(HostPrefix.hooks.restore_at(&h, 1, snap, 299).isOk());
    try Rows.expect(&next, 0, 299, 299);
    try Rows.expect(&next, 1, 299, window);
    HostPrefix.hooks.free(&h, snap);
    h.release(0);
    try kv.reinit(2, kv.config);
    const taken = try Rows.at(&next, 0);
    try Rows.append(&next, 299, 20);
    try t.expectEqual(taken, try Rows.at(&next, 0));
    try Rows.expect(&next, 0, 319, 319);
    try Rows.expect(&next, 1, 319, window);

    // Saved with its answer: a turn that goes on from it reads neither again, and one that leaves the answer further
    // back than the ring reaches still finds the prompt.
    try h.bind(0, .{ .kv = &kv });
    try t.expect(HostPrefix.hooks.begin_prompt(&h, 0, .of(&prompt), .{}, 0, true).isOk());
    pos = 0;
    while (pos < 299) : (pos = kv.step) try Rows.append(&kv, pos, @min(ring, 299 - pos));
    h.reach(0, &slot, 299);
    var held: [1100]u32 = undefined;
    for (&held, 0..) |*id, i| id.* = @intCast(i);
    for (299..1099) |i| try Rows.append(&kv, i, 1);
    try t.expect(!h.extend(0, &held));
    // Two rows more than the answer: a stop token and a lookahead.
    for (1099..1102) |i| try Rows.append(&kv, i, 1);
    try t.expect(h.extend(0, &held));
    var both: abi.Handle = null;
    try t.expect(HostPrefix.hooks.snapshot(&h, 0, &both).isOk());
    defer HostPrefix.hooks.free(&h, both);
    try t.expect(HostPrefix.hooks.describe(&h, both, &info).isOk());
    try t.expectEqual(1100, info.n);
    for ([_][2]usize{ .{ 1100, 1100 }, .{ 1090, 1090 }, .{ 700, 299 }, .{ 299, 299 }, .{ 290, 290 }, .{ 100, 0 } }) |c| {
        try t.expectEqual(c[1], HostPrefix.reaches(both, c[0]));
        if (c[1] == 0) continue;
        try h.bind(1, .{ .kv = &next });
        try t.expect(HostPrefix.hooks.restore_at(&h, 1, both, c[1]).isOk());
        try Rows.expect(&next, 0, c[1], c[1]);
        try Rows.expect(&next, 1, c[1], window);
    }
    try t.expect(!HostPrefix.hooks.restore_at(&h, 1, both, 700).isOk());
}

// Bar: a prompt is cut back to a mark, to the slack before one, and no further than the next one below; the rows are those
// of a prompt read up to there. The prompt it was cut from keeps its own, and what goes on from the cut takes the marks up
// to it along.
test "tensor prefix cuts a host model's saved prompt at the marks along it" {
    const t = std.testing;
    const a = t.allocator;
    const window = Rows.window;
    var kvs: [3]KVCache = undefined;
    for (&kvs) |*kv| kv.* = try KVCache.init(a, 2);
    defer for (&kvs) |*kv| kv.deinit();
    var h: HostPrefix = .{ .allocator = a, .s = mlx.gpuStream(), .spacing = 100, .move_bytes = 1 };
    defer h.deinit();
    var ids: [1500]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i);
    const Turn = struct {
        fn read(host: *HostPrefix, slot: u32, kv: *KVCache, prompt: []const u32, from: usize, branch: usize, other: usize) !void {
            try t.expect(HostPrefix.hooks.begin_prompt(host, slot, .of(prompt), .{}, from, true).isOk());
            host.plan(slot, branch, HostPrefix.max_marks);
            const at: cache_ops.Slot = .{ .kv = kv };
            var pos = from;
            while (pos < prompt.len) : (pos = kv.step) {
                host.reach(slot, &at, pos);
                try Rows.appendAs(kv, pos, @min(Rows.ring, if (pos + 1 == prompt.len) 1 else prompt.len - 1 - pos), other);
            }
        }
        fn marks(host: *HostPrefix, slot: u32, want: []const usize) !void {
            const held = host.live.get(slot).?.marks.items;
            try t.expectEqual(want.len, held.len);
            for (held, want) |m, n| {
                try t.expectEqual(n, m.n);
                try t.expect(!m.end);
            }
        }
        fn save(host: *HostPrefix, slot: u32) !abi.Handle {
            var snap: abi.Handle = null;
            try t.expect(HostPrefix.hooks.snapshot(host, slot, &snap).isOk());
            try t.expect(snap != null);
            return snap;
        }
    };
    try h.bind(0, .{ .kv = &kvs[0] });
    try Turn.read(&h, 0, &kvs[0], ids[0..1000], 0, 0, 0);
    // An eighth of the prompt apart once that is more than the spacing.
    try Turn.marks(&h, 0, &.{ 100, 200, 300, 400, 500, 600, 700, 800, 900 });
    for (1000..1500) |i| try Rows.append(&kvs[0], i, 1);
    try t.expect(h.extend(0, &ids));
    const first = try Turn.save(&h, 0);
    defer HostPrefix.hooks.free(&h, first);
    h.release(0);
    // At a mark, within its slack, below that, and past the prompt's end.
    for ([_][2]usize{ .{ 1500, 1500 }, .{ 1100, 999 }, .{ 700, 700 }, .{ 690, 690 }, .{ 640, 600 }, .{ 100, 100 }, .{ 60, 60 } }) |c| {
        try t.expectEqual(c[1], HostPrefix.reaches(first, c[0]));
        try h.bind(1, .{ .kv = &kvs[1] });
        if (c[0] != c[1]) try t.expect(!HostPrefix.hooks.restore_at(&h, 1, first, c[0]).isOk());
        try t.expect(HostPrefix.hooks.restore_at(&h, 1, first, c[1]).isOk());
        try Rows.expect(&kvs[1], 0, c[1], c[1]);
        try Rows.expect(&kvs[1], 1, c[1], window);
    }
    try t.expectEqual(0, HostPrefix.reaches(first, 30));
    // Every mark's rows are in the bill, each a copy no larger than a tail.
    {
        var held: u64 = 0;
        const snap: *const HostPrefix.Snapshot = @ptrCast(@alignCast(first.?));
        for (snap.marks) |m| {
            if (!m.end) try t.expect(m.kv.bytes() <= @import("../../../sdk/config/sliding_ring.zig").tailRows(window) * 2 * 4);
            held += m.kv.bytes();
        }
        try t.expectEqual(held + snap.kv.bytes(), HostPrefix.hooks.bytes(&h, first));
        try t.expectEqual(10, snap.marks.len);
    }

    // Another conversation parts from it at 640: it starts at 600, copies what it keeps into a buffer of that size, and
    // leaves a mark where they part.
    try t.expect(HostPrefix.splits(first, 600) and HostPrefix.splits(first, 960));
    // Its own next turn parts at the prompt's end, a little before it where the template writes that anew, or later.
    for ([_]usize{ 985, 999, 1100 }) |at| try t.expect(!HostPrefix.splits(first, at));
    try h.bind(1, .{ .kv = &kvs[1] });
    try t.expect(HostPrefix.hooks.restore_at(&h, 1, first, 600).isOk());
    const shared = try Rows.at(&kvs[1], 0);
    try Turn.read(&h, 1, &kvs[1], ids[0..1200], 600, 640, 5000);
    try Turn.marks(&h, 1, &.{ 100, 200, 300, 400, 500, 600, 640, 740, 840, 945, 1063 });
    try t.expect(shared != try Rows.at(&kvs[1], 0));
    try t.expect(KVCache.bufferCapacity(kvs[1].entries[0].keys) < 1500);
    const second = try Turn.save(&h, 1);
    defer HostPrefix.hooks.free(&h, second);
    try t.expectEqual(1176, HostPrefix.reaches(second, 1300));
    try t.expectEqual(640, HostPrefix.reaches(second, 660));
    // The first one is as it was.
    try h.bind(2, .{ .kv = &kvs[2] });
    try t.expect(HostPrefix.hooks.restore_at(&h, 2, first, 1500).isOk());
    try Rows.expect(&kvs[2], 0, 1500, 1500);
    try Rows.expect(&kvs[2], 1, 1500, window);
    // One that parts from it late copies no more of its buffer than it keeps.
    const late = HostPrefix.reaches(first, 960);
    try t.expect(late >= 900 and HostPrefix.splits(first, late));
    try t.expect(HostPrefix.hooks.restore_at(&h, 2, first, late).isOk());
    try Rows.appendAs(&kvs[2], late, 1, 5000);
    try t.expect(KVCache.bufferCapacity(kvs[2].entries[0].keys) < 1500);
    // A restore in the slack of a mark leaves the window and less, too little for a mark that is due there: it comes 32
    // tokens later, and the one where the prompt parts from another is not lost.
    h.spacing = 40;
    try t.expect(HostPrefix.hooks.restore_at(&h, 2, first, 270).isOk());
    try Turn.read(&h, 2, &kvs[2], ids[0..380], 270, 330, 0);
    try Turn.marks(&h, 2, &.{ 100, 200, 302, 330, 371 });
    h.spacing = 100;
    try t.expect(HostPrefix.hooks.restore_at(&h, 2, first, 1500).isOk());
    try Rows.expect(&kvs[2], 0, 1500, 1500);
    // Its next turn has the marks, without the larger one at the prompt's end.
    try Turn.marks(&h, 2, &.{ 100, 200, 300, 400, 500, 600, 700, 800, 900 });
    // A prompt whose ring still holds all its rows is left to its own conversation too.
    try h.bind(1, .{ .kv = &kvs[1] });
    try Turn.read(&h, 1, &kvs[1], ids[0..60], 0, 0, 0);
    const short = try Turn.save(&h, 1);
    defer HostPrefix.hooks.free(&h, short);
    try t.expect(HostPrefix.splits(short, 10));
    // A model without rings has its long prompts moved, wherever a request parts from one.
    var full = try KVCache.init(a, 1);
    defer full.deinit();
    const ones: [1500]f32 = @splat(1);
    const row = mlx.mlx_array_new_data(&ones, &.{ 1, 1, 1500, 1 }, 4, .float32);
    defer _ = mlx.mlx_array_free(row);
    try h.bind(3, .{ .kv = &full });
    try t.expect(HostPrefix.hooks.begin_prompt(&h, 3, .of(&ids), .{}, 0, true).isOk());
    _ = try full.update(0, row, row, mlx.gpuStream(), 0);
    full.step = 1500;
    h.reach(3, &.{ .kv = &full }, 1499);
    const flat = try Turn.save(&h, 3);
    defer HostPrefix.hooks.free(&h, flat);
    try t.expect(!HostPrefix.splits(flat, 600));
    // A prompt that starts over has none.
    try t.expect(HostPrefix.hooks.begin_prompt(&h, 2, .of(&ids), .{}, 0, true).isOk());
    try Turn.marks(&h, 2, &.{});
}

// Bar: an answered prompt stands in for the prompt alone only where it restores to every place that one does, not to its two
// ends.
test "tensor prefix keeps a prompt beside its answer where marks alone reach back to it" {
    const t = std.testing;
    var h: HostPrefix = .{ .allocator = t.allocator, .s = mlx.gpuStream(), .spacing = 10_000 };
    defer h.deinit();
    var ids: [900]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i);
    const prompt = ids[0..400];
    var floor: usize = 0;
    var end: usize = 0;
    for ([_]bool{ false, true, true }, [_]bool{ true, true, false }) |marked, early| {
        var kv = try KVCache.init(t.allocator, 2);
        defer kv.deinit();
        try h.bind(0, .{ .kv = &kv });
        defer h.release(0);
        h.spacing = if (marked) end - floor else 10_000;
        try t.expect(HostPrefix.hooks.begin_prompt(&h, 0, .of(prompt), .{}, 0, true).isOk());
        h.plan(0, floor, HostPrefix.max_marks);
        var pos: usize = 0;
        while (pos < prompt.len) : (pos = kv.step) {
            h.reach(0, &.{ .kv = &kv }, pos);
            try Rows.append(&kv, pos, @min(Rows.ring, if (pos == 399) 1 else 399 - pos));
        }
        var alone: abi.Handle = null;
        defer if (alone != null) HostPrefix.hooks.free(&h, alone);
        if (early) {
            try t.expect(HostPrefix.hooks.snapshot(&h, 0, &alone).isOk());
            const snap: *const HostPrefix.Snapshot = @ptrCast(@alignCast(alone.?));
            floor = snap.kv.ringFloor();
            end = snap.ids.len;
            try t.expect(floor > 0 and floor < end);
        }
        while (kv.step < ids.len) try Rows.append(&kv, kv.step, @min(50, ids.len - kv.step));
        try t.expect(h.extend(0, &ids));
        var whole: abi.Handle = null;
        try t.expect(HostPrefix.hooks.snapshot(&h, 0, &whole).isOk());
        defer HostPrefix.hooks.free(&h, whole);
        if (marked) for ([_]usize{ floor, end }) |at| try t.expectEqual(at, HostPrefix.reaches(whole, at));
        if (early) try t.expect(!HostPrefix.covers(whole, alone));
        // With the rings of the prompt's end in it, it reaches all of them.
        if (!early) for (floor..end + 1) |at| try t.expectEqual(at, HostPrefix.reaches(whole, at));
    }
}

// Bar: the ranks of a group leave the same marks. A second conversation starts at the last one before it parts from the
// first, a third exactly where they part, and each answers as a cold read does; the first is still there for its own.
test "tensor prefix starts another conversation at a mark of the first one's prompt, on every rank" {
    const t = std.testing;
    var talks: [3][2500]u32 = undefined;
    for (&talks, 0..) |*talk, k| for (talk, 0..) |*id, i| {
        id.* = @intCast(3 + i * 5 % 97 + if (i < 1500) 0 else 100 * k);
    };
    // Steps shorter than the ring, and one that leaves several marks at once.
    for ([_]u32{ 0, 2 }) |slots| for ([_]usize{ HostRanks.ring, 1900 }) |wide| {
        // The third ends three tokens after they part: its answer is read off the rows of the mark.
        const texts = [_][]const u32{ &talks[0], &talks[1], talks[2][0..1503] };
        var cold: [3][3]f32 = undefined;
        for ([_]bool{ false, true }) |warm| {
            var h: HostRanks = .{ .recurrent = false, .wide = wide };
            for (&h.models) |*m| m.window = 8;
            try h.init(slots);
            defer h.deinit();
            for (&h.hosts) |*p| p.spacing = 600;
            var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 8);
            defer hc.deinit();
            const binding = PrefixRanks.prefix_cache.ModuleBinding.init(&h.r.xs[0]).?;
            for (texts, &cold, [_]usize{ 0, 1200, 1500 }, [_][]const usize{ &.{ 600, 1200, 1800, 2400 }, &.{ 600, 1200, 1500, 2100 }, &.{ 600, 1200, 1500 } }) |talk, *answer, at, marks| {
                try t.expectEqual(if (warm) at else 0, try h.open(talk, &hc));
                try t.expectEqual(warm and at != 0, hc.restoredModuleSplits(binding, at));
                try h.rest(if (warm) at else 0);
                if (warm) try t.expectEqual(answer.*, h.answers()) else answer.* = h.answers();
                if (warm) for (&h.hosts) |*p| {
                    const held = p.live.get(h.slot.ctx.plugin_slot).?.marks.items;
                    try t.expectEqual(marks.len, held.len);
                    for (held, marks) |m, n| try t.expectEqual(n, m.n);
                };
                if (warm) try t.expect(try h.r.commit(&h.slot));
                settle.release(&h.r.xs[0], &h.slot.ctx);
            }
            if (!warm) continue;
            try t.expectEqual(3, hc.entries.items.len);
            // Up to its last token, which has a step of its own.
            const again = try h.read(&talks[0], &hc);
            try t.expect(again >= 2464 and again < 2500);
            try t.expectEqual(cold[0], h.answers());
            settle.release(&h.r.xs[0], &h.slot.ctx);
        }
    };
}

// Bar: the turn after an answer starts behind it on every rank, one that leaves the answer starts where it does or at
// the prompt's end, and each answers as a cold read does. One entry serves both.
test "tensor prefix saves a host model's answer with its prompt, on every rank" {
    const t = std.testing;
    const window = 8;
    var ids: [630]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(3 + i * 5 % 97);
    const asked = 200;
    const answered = 600;
    // Where the next prompt leaves the first one's answer, and where it starts. The ring dropped the answer's first rows,
    // and was held at the first prompt's last step but one.
    for ([_][2]usize{ .{ 630, answered }, .{ 590, 590 }, .{ 250, 192 } }) |c| for ([_]u32{ 0, window }) |w| for ([_]u32{ 0, 2 }) |slots| for ([_]bool{ false, true }) |drafts| {
        if (drafts and slots != 0) continue;
        var next = ids;
        for (next[c[0]..]) |*id| id.* += 200;
        var answers: [2][3]f32 = undefined;
        for (&answers, [_]bool{ false, true }) |*answer, warm| {
            var h: HostRanks = .{ .recurrent = false };
            for (&h.models) |*m| m.window = w;
            try h.init(slots);
            defer h.deinit();
            var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 4);
            defer hc.deinit();
            if (warm) {
                _ = try h.read(ids[0..asked], &hc);
                for (ids[asked..answered], asked..) |id, pos| try h.reply(pos, id, drafts);
                h.r.answer = ids[asked..answered];
                try t.expect(try h.r.commit(&h.slot));
                h.r.answer = &.{};
                try t.expectEqual(1, hc.entries.items.len);
                try t.expectEqual(answered, hc.entries.items[0].tokens.len);
                settle.release(&h.r.xs[0], &h.slot.ctx);
            }
            const restored = try h.read(&next, &hc);
            answer.* = h.answers();
            settle.release(&h.r.xs[0], &h.slot.ctx);
            try t.expectEqual(if (!warm) 0 else if (w == 0) @min(c[0], answered) else c[1], restored);
        }
        try t.expectEqual(answers[0], answers[1]);
    };
}

// Bar: the answer is saved from a request that read a token ahead of it, or filled its buffer; where one rank does not
// take the answer, every rank still has the prompt.
test "tensor prefix keeps the prompt where a rank refuses its answer, and an answer read past its end" {
    const t = std.testing;
    var ids: [300]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(3 + i * 5 % 97);
    const asked = 200;
    // Rows that slide out of a window, and rows that all stay, in a buffer of a known size.
    for ([_]u32{ 8, 0 }) |window| {
        var cold: [3]f32 = undefined;
        for ([_]enum { cold, ahead, full, refused }{ .cold, .ahead, .full, .refused }) |case| {
            var h: HostRanks = .{ .recurrent = false };
            for (&h.models) |*m| m.window = window;
            try h.init(2);
            defer h.deinit();
            var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 4);
            defer hc.deinit();
            if (case != .cold) {
                _ = try h.read(ids[0..asked], &hc);
                const room = KVCache.bufferCapacity(h.slot.cache.entries[0].keys);
                const end = if (case == .full) room else asked + 20;
                for (ids[asked..end], asked..) |id, pos| try h.reply(pos, id, false);
                if (case == .ahead) try h.reply(end, 77, false);
                h.r.ahead = @intFromBool(case == .ahead);
                h.r.answer = ids[asked..end];
                if (case == .refused) h.r.live[1].states.getPtr(h.slot.ctx.plugin_slot).?.pos = end - 1;
                try t.expect(try h.r.commit(&h.slot));
                h.r.answer = &.{};
                settle.release(&h.r.xs[0], &h.slot.ctx);
                try t.expectEqual(1, hc.entries.items.len);
                const kept = if (case == .refused) @as(usize, if (window == 0) asked - 31 else 192) else end;
                try t.expectEqual(kept, hc.entries.items[0].tokens.len);
                try t.expectEqual(kept, try h.open(&ids, &hc));
                const binding = PrefixRanks.prefix_cache.ModuleBinding.init(&h.r.xs[0]).?;
                if (window == 0) try t.expectEqual(room, hc.restoredModuleCapacity(binding, kept).?);
                try h.rest(kept);
                try t.expectEqual(cold, h.answers());
            } else {
                _ = try h.read(&ids, &hc);
                cold = h.answers();
            }
            settle.release(&h.r.xs[0], &h.slot.ctx);
        }
    }
}

test "tensor prefix lets a host model's one live request step back over drafts that missed" {
    const t = std.testing;
    var prompt: [50]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast(3 + i * 5 % 97);
    for ([_]bool{ false, true }) |recurrent| {
        var answers: [2][2][3]f32 = undefined;
        for (&answers, [_]bool{ false, true }) |*answer, drafts| {
            var h: HostRanks = .{ .recurrent = recurrent };
            try h.init(0);
            defer h.deinit();
            var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 2);
            defer hc.deinit();
            _ = try h.read(&prompt, &hc);
            try h.reply(50, 6, drafts);
            try h.step(51, &.{7});
            answer[0] = h.answers();
            // The reply ends on a miss: the workers are past rank zero when the prompt is saved, and the next turn starts.
            try h.reply(52, 8, drafts);
            try t.expect(try h.r.commit(&h.slot));
            settle.release(&h.r.xs[0], &h.slot.ctx);
            try t.expectEqual(prompt.len - 31, try h.read(&prompt, &hc));
            answer[1] = h.answers();
            settle.release(&h.r.xs[0], &h.slot.ctx);
        }
        try t.expectEqual(answers[0], answers[1]);
    }
}

test "tensor prefix bypass resets a restored prompt on every rank without capture" {
    const t = std.testing;
    var r: PrefixRanks = undefined;
    try r.init(0);
    defer r.deinit();
    var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 2);
    defer hc.deinit();
    var slot: PrefixRanks.Slot = undefined;
    _ = try r.request(&slot, &hc);
    try r.step(&.{1}, &.{0}, &PrefixRanks.ids);
    try t.expect(try r.commit(&slot));
    try t.expectEqual(3, try r.request(&slot, &hc));
    try r.expectAt(2, 3);
    slot.skip_prefix_cache = true;
    slot.cached_tokens = 3;
    slot.restored_entry = 1;
    try t.expectEqual(0, try PrefixRanks.prefill.restoreModulePrompt(undefined, &slot, PrefixRanks.prefix_cache.ModuleBinding.init(&r.xs[0]).?));
    try r.expectAt(2, 0);
    for (&r.models) |*m| try t.expect(m.slot == 2 and !m.capture);
    try t.expect(slot.cache.step == 0 and slot.moe_seq_offset == 0 and slot.cached_tokens == 0 and slot.restored_entry == 0);
    for (&r.live) |*w| try t.expectEqualSlices(u32, &PrefixRanks.ids, w.states.get(2).?.prompt.items);
}

test "tensor prefix delayed cancellation cleanup leaves the queued request active" {
    const t = std.testing;
    var r: PrefixRanks = undefined;
    try r.init(0);
    defer r.deinit();
    var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 2);
    defer hc.deinit();
    var cancelled: PrefixRanks.Slot = undefined;
    _ = try r.request(&cancelled, &hc);
    try r.step(&.{1}, &.{0}, &PrefixRanks.ids);
    // Warmup and embeddings step without a prompt hook.
    try r.step(&.{2}, &.{0}, &.{ 4, 8 });
    for (&r.live, r.models[1..]) |*w, m| try t.expect(w.states.count() == 1 and w.states.get(2).?.pos == 2 and m.at[1] == 0);
    try t.expect(!try r.commit(&cancelled));
    try t.expectError(error.DistPeerDiverged, r.step(&.{1}, &.{4}, &.{23}));
    settle.release(&r.xs[0], &cancelled.ctx);
    var shell: ForwardCtx = undefined;
    shell.plugin_slot = ForwardCtx.shell_slot;
    settle.release(&r.xs[0], &shell);
    try t.expect(r.peer.ready and r.peer.selected == 2);
    try r.step(&.{2}, &.{2}, &.{15});
    try r.expectAt(2, 3);
}

test "tensor prefix mirrors whole boundaries, drains refusals and rejects a wrong acknowledgement" {
    const t = std.testing;
    const prefix = PrefixRanks.prefix;
    var r: PrefixRanks = undefined;
    try r.init(0);
    defer r.deinit();
    const workers = r.models[1..];
    // A mark behind what is restored, past the prompt, or in one that is not saved.
    const len = PrefixRanks.ids.len;
    for ([_]struct { usize, bool, usize }{ .{ 2, true, 1 }, .{ 2, true, 2 }, .{ 0, true, len }, .{ 0, false, 1 } }) |c|
        try t.expectError(error.DistBadMessage, prefix.begin(&r.peer, 1, &PrefixRanks.ids, c[0], c[1], c[2], 0));
    try t.expectError(error.DistBadMessage, prefix.begin(&r.peer, 1, &PrefixRanks.ids, 0, true, 0, HostPrefix.max_marks + 1));
    try t.expect(try prefix.begin(&r.peer, 1, &PrefixRanks.ids, 0, true, 0, 0));
    try r.step(&.{1}, &.{0}, &PrefixRanks.ids);
    var bytes: u64 = 256;
    workers[0].key = 70;
    workers[1].resident = 8192;
    try t.expect(try prefix.store(&r.peer, 1, 3, 71, &bytes) == null);
    for (workers) |*f| {
        try t.expectEqual(1, f.frees);
        f.key = 71;
        f.captured = true;
    }
    r.room[1] = 8191;
    try t.expect(try prefix.store(&r.peer, 1, 3, 71, &bytes) == null);
    for (workers, &r.held) |*f, *w| {
        try t.expectEqual(0, w.held.count());
        try t.expectEqual(2, f.frees);
        f.captured = true;
    }
    r.room[1] = 8192;
    const id = (try prefix.store(&r.peer, 1, 3, 71, &bytes)).?;
    try t.expectEqual(8192, bytes);
    try t.expect(prefix.restore(&r.peer, 2, id, 3));
    try t.expect(try prefix.begin(&r.peer, 2, &PrefixRanks.ids, 3, true, 0, 0));
    for (&r.live, workers) |*w, *f| {
        try t.expect(w.states.count() == 1 and w.states.get(2).?.pos == 3 and f.slot == 2);
        f.captured = true;
    }
    // The prompt's last token has to run before its boundary can be kept.
    try t.expect(try prefix.store(&r.peer, 2, 3, 71, &bytes) == null);
    r.models[0].at[2] = 3;
    try r.step(&.{2}, &.{3}, &.{16});
    const other = (try prefix.store(&r.peer, 2, 3, 71, &bytes)).?;
    try t.expect(other > id);
    prefix.drop(&r.peer, other);
    workers[0].fail_restore = true;
    try t.expect(!prefix.restore(&r.peer, 3, id, 3));
    for (workers) |f| try t.expectEqual(2, f.restores);
    try t.expect(try prefix.begin(&r.peer, 3, &PrefixRanks.ids, 0, true, 0, 0));
    try r.expectAt(3, 0);
    r.corrupt = true;
    try t.expect(!prefix.restore(&r.peer, 3, id, 3));
    try t.expect(r.peer.failed and !r.peer.ready);
}

test "tensor prefix restores one generation on every rank between another's steps" {
    const t = std.testing;
    var r: PrefixRanks = undefined;
    try r.init(2);
    defer r.deinit();
    var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 2);
    defer hc.deinit();
    var a: PrefixRanks.Slot = undefined;
    var b: PrefixRanks.Slot = undefined;
    // Warmup's shell holds one of the two places until the first request takes it.
    try r.step(&.{ForwardCtx.shell_slot}, &.{0}, &.{ 1, 2 });
    try t.expectEqual(0, try r.request(&a, &hc));
    try t.expectEqual(0, try r.request(&b, &hc));
    try r.step(&.{1}, &.{0}, &.{ 4, 8, 15 });
    try r.step(&.{2}, &.{0}, &.{ 4, 8 });
    try r.step(&.{1}, &.{3}, &.{16});
    try r.step(&.{2}, &.{2}, &.{15});
    // The snapshot is of the generation that ends, whichever stepped last. 2 has not passed its boundary.
    try t.expect(!try r.commit(&b));
    try t.expect(try r.commit(&a));
    for (r.models) |m| try t.expectEqual(1, m.slot);
    settle.release(&r.xs[0], &a.ctx);
    try r.step(&.{2}, &.{3}, &.{16});

    try t.expectEqual(3, try r.request(&a, &hc));
    try t.expectEqual(3, a.ctx.plugin_slot);
    try r.expectAt(3, 3);
    try r.expectAt(2, 4);
    try r.step(&.{2}, &.{4}, &.{23});
    try r.step(&.{3}, &.{3}, &.{16});
    try r.step(&.{ 3, 2 }, &.{ 4, 5 }, &.{ 23, 42 });
    try r.expectAt(3, 5);
    try r.expectAt(2, 6);
    settle.release(&r.xs[0], &b.ctx);
    try r.step(&.{3}, &.{5}, &.{42});
    settle.release(&r.xs[0], &a.ctx);
    for (&r.live, &r.held) |*w, *h| try t.expect(w.states.count() == 0 and h.held.count() == 1);
    try t.expect(r.bounds[0].tensor_live == 0 and r.peer.ready);
}

test "tensor prefix a worker has no room for is named in both logs" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var root: [512]u8 = undefined;
    var path_buf: [600]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/room.log", .{root[0..try tmp.dir.realPath(t.io, &root)]});
    var r: PrefixRanks = undefined;
    try r.init(2);
    defer r.deinit();
    var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 2);
    defer hc.deinit();
    var a: PrefixRanks.Slot = undefined;
    _ = try r.request(&a, &hc);
    try r.step(&.{1}, &.{0}, &PrefixRanks.ids);
    r.models[2].resident = 3 << 20;
    r.room[1] = 2 << 20;
    try log.openFile(path, 0);
    const kept = r.commit(&a);
    log.closeFile();
    try t.expect(!try kept);
    const text = try tmp.dir.readFileAlloc(t.io, "room.log", t.allocator, .limited(4096));
    defer t.allocator.free(text);
    try t.expect(std.mem.indexOf(u8, text, "kept no copy of a 3-token prompt: it needs 3.00 MB and has room for 2.00 MB") != null);
    try t.expect(std.mem.indexOf(u8, text, "skipped module snapshot (3 tokens") != null);
    try t.expect(std.mem.indexOf(u8, text, "a worker kept no copy") != null);
}

test "tensor prefix refused by the last of three ranks starts that generation at zero on all" {
    const t = std.testing;
    inline for (.{ "fail_restore", "fail_warm" }) |refusal| {
        var r: PrefixRanks = undefined;
        try r.init(2);
        defer r.deinit();
        var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 2);
        defer hc.deinit();
        var a: PrefixRanks.Slot = undefined;
        var b: PrefixRanks.Slot = undefined;
        _ = try r.request(&a, &hc);
        try r.step(&.{1}, &.{0}, &PrefixRanks.ids);
        try t.expect(try r.commit(&a));
        @field(r.models[2], refusal) = true;
        try t.expectEqual(0, try r.request(&b, &hc));
        try r.expectAt(2, 0);
        try r.expectAt(1, 4);
        try r.step(&.{2}, &.{0}, &PrefixRanks.ids);
        try r.step(&.{ 1, 2 }, &.{ 4, 4 }, &.{ 23, 42 });
        try t.expect(r.peer.ready and b.cache.step == 0);
    }
}

test "tensor prefix cancelled generation is not reopened by a delayed message once its place is reused" {
    const t = std.testing;
    var r: PrefixRanks = undefined;
    try r.init(1);
    defer r.deinit();
    var hc = PrefixRanks.prefix_cache.HotPrefixCache.init(t.allocator, 2);
    defer hc.deinit();
    var a: PrefixRanks.Slot = undefined;
    _ = try r.request(&a, &hc);
    try r.step(&.{1}, &.{0}, &.{ 4, 8 });
    settle.release(&r.xs[0], &a.ctx);
    try t.expectEqual(0, try r.request(&a, &hc));
    try r.expectAt(2, 0);
    settle.release(&r.xs[0], &a.ctx);
    const begin: PrefixRanks.wire.Msg = .{ distributed.OP_PLUGIN_PREFIX, @backingInt(PrefixRanks.prefix.Op.begin), 0, 0, 0, 4, 0, 1 };
    for (&r.held, &r.live) |*h, *w| {
        try t.expectError(error.DistBadMessage, h.accept(w, begin, &.{ 4, 8, 15, 16 }, 0));
        try w.handle(.{ distributed.OP_PLUGIN_TP_SELECT, 1, 0, 0, 0, 0, 0, 0 }, &.{});
        for ([_]i32{ 0, 2 }) |pos|
            try t.expectError(error.DistBadMessage, w.handle(.{ distributed.OP_PLUGIN_TP, 1, pos, 0, @backingInt(abi.Mode.decode), 15, 0, 0 }, &.{}));
    }
    try t.expect(r.peer.ready);
}

test "tensor prefix failure on rank zero inside a batched step ends the group, a refusal before it does not" {
    const t = std.testing;
    var r: PrefixRanks = undefined;
    try r.init(2);
    defer r.deinit();
    try r.step(&.{1}, &.{0}, &.{4});
    try r.step(&.{2}, &.{0}, &.{4});
    try t.expectError(error.DistBadMessage, r.step(&.{ 1, 2, 3 }, &.{ 1, 1, 0 }, &.{ 8, 8, 8 }));
    try t.expect(r.peer.ready);
    try r.step(&.{ 1, 2 }, &.{ 1, 1 }, &.{ 8, 8 });
    for (r.held) |h| try t.expectEqual(2, h.width);
    r.models[0].fail_step = true;
    try t.expectError(error.PluginForwardFailed, r.step(&.{ 1, 2 }, &.{ 2, 2 }, &.{ 15, 15 }));
    try t.expect(r.peer.failed and !r.peer.ready);
}

test "absent and short auxiliary tables refuse without calling hooks" {
    const t = std.testing;
    var fake: AuxFake = .{};
    var cache: abi.CacheHooks = .{};
    const table = AuxFake.table(&cache);
    var bound: Bound = .{ .table = &table, .model = &fake };
    var x: Transformer = undefined;
    x.plugin = null;
    var info: abi.AuxSnapshotInfo = .{};
    var key: u64 = 0;
    var peak: u64 = 0;
    var exported: abi.AuxExport = .{};
    var imported: abi.Handle = null;
    // The allocation ends before any callback, including the original table's members.
    var short: [@alignOf(abi.AuxHooks)]u8 align(@alignOf(abi.AuxHooks)) = @splat(0);
    @as(*u32, @ptrCast(&short)).* = @sizeOf(u32);
    var hooks = AuxFake.hooks;
    for (0..12) |case| {
        switch (case) {
            0 => x.plugin = null,
            1 => x.plugin = &bound,
            2 => cache.aux = @ptrCast(&short),
            3 => {
                cache.aux = &hooks;
                hooks.size = @offsetOf(abi.AuxHooks, "enabled");
            },
            4 => hooks.size = @offsetOf(abi.AuxHooks, "describe"),
            5 => hooks.size = @offsetOf(abi.AuxHooks, "prefix_key"),
            6 => hooks.size = @offsetOf(abi.AuxHooks, "begin_prompt"),
            7 => hooks.size = @offsetOf(abi.AuxHooks, "import_plan"),
            8 => hooks.size = @offsetOf(abi.AuxHooks, "export_arrays"),
            9 => hooks.size = @offsetOf(abi.AuxHooks, "import_arrays"),
            10 => hooks.size = abi.AuxHooks.min_size - 1,
            11 => {
                hooks.size = @sizeOf(abi.AuxHooks);
                cache.size = @offsetOf(abi.CacheHooks, "aux");
            },
            else => unreachable,
        }
        try t.expect(!auxEnabled(&x));
        try t.expectEqual(@as(abi.Handle, null), auxSnapshot(&x, 7));
        try t.expectEqual(abi.Verdict.Code.unsupported, auxDescribe(&x, &fake, &info).code);
        try t.expectEqual(abi.Verdict.Code.unsupported, auxPrefixKey(&x, &fake.ids, null, &key).code);
        try t.expectEqual(abi.Verdict.Code.unsupported, auxBeginPrompt(&x, 7, &.{ 4, 8, 15, 16 }, null, 0, false).code);
        try t.expectEqual(abi.Verdict.Code.unsupported, auxImportPlan(&x, "codec", &peak).code);
        try t.expectEqual(abi.Verdict.Code.unsupported, auxExportArrays(&x, &fake, &exported).code);
        try t.expectEqual(abi.Verdict.Code.unsupported, auxImportArrays(&x, &fake.ids, "codec", &.{}, &imported).code);
        const v = auxRestoreAt(&x, 7, &fake, 3);
        try t.expectEqual(abi.Verdict.Code.unsupported, v.code);
        try t.expect(v.why.len > 0);
        try t.expectEqual(@as(u64, 0), auxBytes(&x, &fake));
        auxFree(&x, &fake);
        try t.expectEqual(@as(usize, 0), fake.calls);
    }
}

test "a table that ends before the optional import_plan_details plans through import_plan" {
    const t = std.testing;
    var fake: AuxFake = .{ .disk = true };
    var hooks = AuxFake.hooks;
    hooks.import_plan_details = &AuxFake.importPlanDetails;
    const cache: abi.CacheHooks = .{ .aux = &hooks };
    const table = AuxFake.table(&cache);
    var bound: Bound = .{ .table = &table, .model = &fake };
    var x: Transformer = undefined;
    x.plugin = &bound;
    const tail = @offsetOf(abi.AuxHooks, "import_plan_details");
    // The field's own end, not the table's: later optional hooks (settings_key) follow it.
    const details_end = tail + @sizeOf(@FieldType(abi.AuxHooks, "import_plan_details"));
    const sizes = [_]u32{ tail, details_end - 1, details_end, @sizeOf(abi.AuxHooks) };
    const peaks = [_]u64{ 6144, 6144, 7, 7 };
    for (sizes, peaks) |size, peak| {
        hooks.size = size;
        try t.expect(auxEnabled(&x));
        var plan: abi.AuxImportPlan = .{};
        try t.expect(auxImportPlanDetails(&x, "codec", &plan).isOk());
        try t.expectEqual(peak, plan.peak);
        try t.expectEqual(if (peak == 7) @as(u64, 11) else 0, plan.loaded);
        try t.expectEqual(if (peak == 7) @as(u64, 22) else 0, plan.destination);
    }
}

test "plugin aux: a table that ends at import_plan_details binds and contributes no settings key" {
    const t = std.testing;
    const Key = struct {
        fn settingsKey(_: *anyopaque) callconv(.c) u64 {
            return 99;
        }
    };
    var fake: AuxFake = .{ .on = true };
    var hooks = AuxFake.hooks;
    hooks.settings_key = &Key.settingsKey;
    const cache: abi.CacheHooks = .{ .aux = &hooks };
    const table = AuxFake.table(&cache);
    var bound: Bound = .{ .table = &table, .model = &fake };
    var x: Transformer = undefined;
    x.plugin = &bound;
    try t.expectEqual(@as(?u64, 99), auxSettingsKey(&x));
    hooks.size = @offsetOf(abi.AuxHooks, "settings_key");
    try t.expect(auxBinding(&x) != null);
    try t.expect(auxEnabled(&x));
    try t.expectEqual(@as(?u64, null), auxSettingsKey(&x));
    hooks.size = abi.AuxHooks.min_size;
    try t.expect(auxBinding(&x) != null);
    try t.expectEqual(@as(?u64, null), auxSettingsKey(&x));
}

test "plugin aux: eligibility is per instance" {
    const t = std.testing;
    var fake: AuxFake = .{ .on = false };
    const cache: abi.CacheHooks = .{ .aux = &AuxFake.hooks };
    const table = AuxFake.table(&cache);
    var bound: Bound = .{ .table = &table, .model = &fake };
    var x: Transformer = undefined;
    x.plugin = &bound;
    try t.expect(!auxEnabled(&x));
    fake.on = true;
    try t.expect(auxEnabled(&x));
}

test "plugin aux: a missing or failed capture returns no snapshot" {
    const t = std.testing;
    var fake: AuxFake = .{ .captured = false };
    const cache: abi.CacheHooks = .{ .aux = &AuxFake.hooks };
    const table = AuxFake.table(&cache);
    var bound: Bound = .{ .table = &table, .model = &fake };
    var x: Transformer = undefined;
    x.plugin = &bound;
    try t.expectEqual(@as(abi.Handle, null), auxSnapshot(&x, 7));
    fake.fail_snapshot = true;
    try t.expectEqual(@as(abi.Handle, null), auxSnapshot(&x, 7));
    try t.expectEqual(@as(usize, 2), fake.calls);
    try t.expectEqual(@as(u32, 7), fake.slot);
    auxFree(&x, null);
    try t.expectEqual(@as(usize, 0), fake.frees);
}

test "plugin aux: model-local snapshots describe restore and free exactly once" {
    const t = std.testing;
    var models = [_]AuxFake{ .{}, .{ .key = 83, .resident = 8192 } };
    const cache: abi.CacheHooks = .{ .aux = &AuxFake.hooks };
    const table = AuxFake.table(&cache);
    var bounds: [2]Bound = undefined;
    var shells: [2]Transformer = undefined;
    var snaps: [2]abi.Handle = undefined;
    for (&models, 0..) |*fake, i| {
        bounds[i] = .{ .table = &table, .model = fake };
        shells[i].plugin = &bounds[i];
        snaps[i] = auxSnapshot(&shells[i], @intCast(i + 7)) orelse return error.TestExpectedSnapshot;
    }
    for (&models, 0..) |*fake, i| {
        const x = &shells[i];
        const slot: u32 = @intCast(i + 7);
        const snap = snaps[i];
        try t.expectEqual(slot, fake.slot);
        var info: abi.AuxSnapshotInfo = .{};
        try t.expect(auxDescribe(x, snap, &info).isOk());
        try t.expectEqual(@as(u64, 3), info.n);
        try t.expectEqualSlices(u32, &.{ 4, 8, 15 }, info.ids.slice());
        try t.expectEqual(fake.key, info.prefix_key);
        var key: u64 = 0;
        try t.expect(auxPrefixKey(x, info.ids.slice(), .{ .ctx = fake }, &key).isOk());
        try t.expectEqual(info.prefix_key, key);
        try t.expect(fake.media == @as(?*anyopaque, fake));
        try t.expect(auxBeginPrompt(x, slot, &.{ 4, 8, 15, 16 }, .{ .ctx = fake }, info.n, true).isOk());
        try t.expectEqual(info.n, fake.restored_at);
        try t.expect(fake.capture and fake.media == @as(?*anyopaque, fake));
        try t.expectEqual(slot, fake.slot);
        try t.expect(auxBeginPrompt(x, slot, &.{ 4, 8, 15, 16 }, null, 0, false).isOk());
        try t.expectEqual(@as(u64, 0), fake.restored_at);
        try t.expect(!fake.capture and fake.media == null);
        for ([_]u64{ 0, 2, 4 }) |pos| {
            const v = auxRestoreAt(x, slot, snap, pos);
            try t.expectEqual(abi.Verdict.Code.unsupported, v.code);
            try t.expect(v.why.len > 0);
        }
        try t.expectEqual(@as(usize, 0), fake.restores);
        try t.expect(auxRestoreAt(x, slot, snap, info.n).isOk());
        try t.expectEqual(@as(usize, 1), fake.restores);
        try t.expectEqual(slot, fake.slot);
        try t.expectEqual(@as(usize, 0), fake.frees);
        try t.expectEqual(fake.resident, auxBytes(x, snap));
        fake.fail_restore = true;
        const v = auxRestoreAt(x, slot, snap, info.n);
        try t.expectEqual(abi.Verdict.Code.failed, v.code);
        try t.expectEqualStrings("fake restore failed", v.why.slice());
        try t.expectEqual(@as(usize, 0), fake.frees);
        auxFree(x, snap);
        auxFree(x, null);
        try t.expectEqual(@as(usize, 1), fake.frees);
    }
    try t.expectEqual(@as(usize, 1), models[0].frees);
    try t.expectEqual(@as(usize, 1), models[1].frees);
}

test "larger auxiliary tables forward disk hooks through caller storage" {
    const t = std.testing;
    var fake: AuxFake = .{ .disk = true };
    var hooks = AuxFake.hooks;
    hooks.size += 8;
    const cache: abi.CacheHooks = .{ .aux = &hooks };
    const table = AuxFake.table(&cache);
    var bound: Bound = .{ .table = &table, .model = &fake };
    var x: Transformer = undefined;
    x.plugin = &bound;
    var peak: u64 = 0;
    try t.expect(auxImportPlan(&x, "codec", &peak).isOk());
    try t.expectEqual(@as(u64, 6144), peak);
    var tensors: [1]abi.AuxTensor = .{.{}};
    var names: [4]u8 = undefined;
    var header: [5]u8 = undefined;
    var exported: abi.AuxExport = .{
        .tensors = &tensors,
        .tensor_cap = tensors.len,
        .names = &names,
        .names_cap = names.len,
        .header = &header,
        .header_cap = header.len,
    };
    exported.size += 8;
    try t.expect(auxExportArrays(&x, &fake, &exported).isOk());
    try t.expectEqual(@as(usize, 1), exported.tensor_len);
    try t.expectEqual(@as(usize, 4), exported.names_len);
    try t.expectEqual(@as(usize, 5), exported.header_len);
    try t.expectEqualStrings("rows", tensors[0].name.slice());
    try t.expectEqual(@as(?*anyopaque, &fake), tensors[0].array.ctx);
    try t.expectEqualStrings("codec", header[0..exported.header_len]);
    var imported: abi.Handle = null;
    try t.expect(auxImportArrays(&x, &fake.ids, &header, &tensors, &imported).isOk());
    try t.expectEqual(@as(abi.Handle, &fake), imported);
    try t.expectEqual(@as(usize, 3), fake.calls);
}

test "short auxiliary export storage refuses before its tail or callback" {
    const t = std.testing;
    var fake: AuxFake = .{ .disk = true };
    const cache: abi.CacheHooks = .{ .aux = &AuxFake.hooks };
    const table = AuxFake.table(&cache);
    var bound: Bound = .{ .table = &table, .model = &fake };
    var x: Transformer = undefined;
    x.plugin = &bound;
    var short: [@alignOf(abi.AuxExport)]u8 align(@alignOf(abi.AuxExport)) = @splat(0);
    @as(*u32, @ptrCast(&short)).* = @sizeOf(u32);
    const v = auxExportArrays(&x, &fake, @ptrCast(&short));
    try t.expectEqual(abi.Verdict.Code.unsupported, v.code);
    try t.expect(v.why.len > 0);
    try t.expectEqual(@as(usize, 0), fake.calls);
}

test "incompatible auxiliary tensor descriptors refuse before callback" {
    const t = std.testing;
    var fake: AuxFake = .{ .disk = true };
    const cache: abi.CacheHooks = .{ .aux = &AuxFake.hooks };
    const table = AuxFake.table(&cache);
    var bound: Bound = .{ .table = &table, .model = &fake };
    var x: Transformer = undefined;
    x.plugin = &bound;
    var tensors: [1]abi.AuxTensor = .{.{}};
    for ([_]u32{ @sizeOf(u32), @sizeOf(abi.AuxTensor) - 1, @sizeOf(abi.AuxTensor) + 8 }) |size| {
        tensors[0].size = size;
        var imported: abi.Handle = &fake;
        const v = auxImportArrays(&x, &fake.ids, "codec", &tensors, &imported);
        try t.expectEqual(abi.Verdict.Code.unsupported, v.code);
        try t.expect(v.why.len > 0);
        try t.expectEqual(@as(abi.Handle, null), imported);
    }
    try t.expectEqual(@as(usize, 0), fake.calls);
}

test "unsupported disk hooks preserve RAM auxiliary snapshots" {
    const t = std.testing;
    var fake: AuxFake = .{};
    const cache: abi.CacheHooks = .{ .aux = &AuxFake.hooks };
    const table = AuxFake.table(&cache);
    var bound: Bound = .{ .table = &table, .model = &fake };
    var x: Transformer = undefined;
    x.plugin = &bound;
    var peak: u64 = 99;
    var exported: abi.AuxExport = .{};
    var imported: abi.Handle = null;
    const verdicts = [_]abi.Verdict{
        auxImportPlan(&x, "codec", &peak),
        auxExportArrays(&x, &fake, &exported),
        auxImportArrays(&x, &fake.ids, "codec", &.{}, &imported),
    };
    for (verdicts) |v| {
        try t.expectEqual(abi.Verdict.Code.unsupported, v.code);
        try t.expect(v.why.len > 0);
    }
    try t.expectEqual(@as(u64, 0), peak);
    try t.expectEqual(@as(abi.Handle, null), imported);
    try t.expect(auxEnabled(&x));
    const snap = auxSnapshot(&x, 7) orelse return error.TestExpectedSnapshot;
    try t.expect(auxRestoreAt(&x, 7, snap, fake.ids.len).isOk());
    try t.expectEqual(fake.resident, auxBytes(&x, snap));
    auxFree(&x, snap);
    try t.expectEqual(@as(usize, 1), fake.restores);
    try t.expectEqual(@as(usize, 1), fake.frees);
}

// Bar: a sampled round's verify hands the drafter the slot's caches, their ops and the suppress mask (a drafter on
// the engine's caches commits through them at its finish), the slot living in the request's context past the call,
// says the host settles the caches after it, and leaves its start for the finish.
test "plugin driver: a native verify carries the slot's cache, its ops and the suppress mask" {
    const t = std.testing;
    const Fake = struct {
        var caches: usize = 0;
        var handle: ?abi.Handle = null;
        var ops_given = false;
        var mask: ?*anyopaque = null;
        var settles = false;
        fn verify(_: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            caches = f.caches.len;
            settles = f.settles_round;
            handle = if (f.caches.len == 1) f.caches.slice()[0] else null;
            ops_given = f.cache_ops != null;
            mask = f.suppress_mask.ctx;
            const one = [_]f32{0};
            out.logits = .{ .ctx = mlx.mlx_array_new_data(&one, &[_]c_int{ 1, 1 }, 2, .float32).ctx };
            out.round = .{ .n = 1, .rows = 1, .position = f.positions.slice()[0] };
            return .ok;
        }
        fn step(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
            return .ok;
        }
        fn finish(_: *anyopaque, _: u32, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            out.round = .{ .position = 13 };
            return .ok;
        }
        const drafter: abi.NativeDrafter = .{ .step = &step, .verify = &verify, .finish = &finish };
        const spec: abi.SpecHooks = .{ .native_drafter = &drafter };
        const cache: abi.CacheHooks = .{};
        const weights: abi.WeightHooks = .{};
        const table: abi.ModelTable = .{ .name = .of("native_fixture"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = &cache, .spec = &spec, .weights = &weights };
    };
    var m: u8 = 0;
    var bound: Bound = .{ .table = &Fake.table, .model = &m, .positions = .hybrid };
    var x: Transformer = undefined;
    x.plugin = &bound;
    x.batched_kv_append_override = null;
    const zero = [_]u8{0};
    const suppress = mlx.mlx_array_new_data(&zero, &[_]c_int{1}, 1, .bool_);
    defer _ = mlx.mlx_array_free(suppress);
    x.suppress_mask = suppress;
    var kv: KVCache = undefined;
    kv.step = 12;
    var off: usize = 12;
    var ctx: ForwardCtx = .{ .cache = &kv, .moe_seq_offset = &off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    const v = try nativeVerify(&x, &ctx, 5, .{ .cap = 4 });
    defer _ = mlx.mlx_array_free(v.logits);
    try t.expectEqual(@as(usize, 1), Fake.caches);
    try t.expectEqual(@intFromPtr(&ctx.native_slot), @intFromPtr(Fake.handle.?));
    try t.expect(Fake.ops_given);
    try t.expectEqual(suppress.ctx, Fake.mask);
    // The host settles after the round, from the position the verify started at.
    try t.expect(Fake.settles);
    try t.expectEqual(@as(u64, 12), ctx.native_p0);
}

test "plugin driver: a native round and a finish move moe_seq_offset with cache.step" {
    const t = std.testing;
    const Fake = struct {
        fn step(_: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            out.round = .{ .n = 3, .accepted = 2, .next_token = 9, .rows = 3, .position = f.positions.slice()[0] + 3 };
            return .ok;
        }
        fn finish(_: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            // `t1` and the kept drafts after the verify that started at 15
            out.round = .{ .position = 15 + 1 + accepted };
            return .ok;
        }
        const drafter: abi.NativeDrafter = .{ .step = &step, .finish = &finish };
        const spec: abi.SpecHooks = .{ .native_drafter = &drafter };
        const cache: abi.CacheHooks = .{};
        const weights: abi.WeightHooks = .{};
        const table: abi.ModelTable = .{ .name = .of("native_fixture"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = &cache, .spec = &spec, .weights = &weights };
    };
    var m: u8 = 0;
    // A recurrent model: its forward is positioned from `moe_seq_offset`.
    var bound: Bound = .{ .table = &Fake.table, .model = &m, .positions = .hybrid };
    var x: Transformer = undefined;
    x.plugin = &bound;
    x.suppress_mask = null;
    // A model whose layers the engine's cache does not hold (no entries): the settle checks positions only.
    var kv: KVCache = undefined;
    kv.entries = &.{};
    kv.step = 12;
    var off: usize = 12;
    var ctx: ForwardCtx = .{ .cache = &kv, .moe_seq_offset = &off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    const r = try nativeRound(&x, &ctx, 5, .{ .cap = 4 });
    try t.expectEqual(@as(u64, 15), r.position);
    try t.expectEqual(@as(usize, 15), kv.step);
    try t.expectEqual(kv.step, off);
    // The finish settles from where its verify started, which `nativeVerify` leaves in the context.
    ctx.native_p0 = 15;
    try t.expectEqual(@as(u64, 17), try nativeFinish(&x, &ctx, 1));
    try t.expectEqual(@as(usize, 17), kv.step);
    try t.expectEqual(kv.step, off);
}

// Bar: a served drafter groups slots only where its load batches them: verify_group and finish_group set and a
// group_width past 1 (none = the engine's most); width 1 (a load whose module batches no verify) runs solo rounds.
test "plugin driver: a native drafter whose group carries one slot runs solo rounds" {
    const t = std.testing;
    const Fake = struct {
        var width: u32 = 1;
        fn step(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
            return .ok;
        }
        fn verifyGroup(_: *anyopaque, _: [*]const abi.Forward, _: [*]abi.ForwardOut, _: u32) callconv(.c) abi.Verdict {
            return .ok;
        }
        fn finishGroup(_: *anyopaque, _: [*]const u32, _: [*]const u32, _: [*]abi.ForwardOut, _: u32) callconv(.c) abi.Verdict {
            return .ok;
        }
        fn groupWidth(_: *anyopaque) callconv(.c) u32 {
            return width;
        }
        var drafter: abi.NativeDrafter = .{ .step = &step, .verify_group = &verifyGroup, .finish_group = &finishGroup, .group_width = &groupWidth };
        const spec: abi.SpecHooks = .{ .native_drafter = &drafter };
        const cache: abi.CacheHooks = .{};
        const weights: abi.WeightHooks = .{};
        const table: abi.ModelTable = .{ .name = .of("native_fixture"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = &cache, .spec = &spec, .weights = &weights };
    };
    var m: u8 = 0;
    var bound: Bound = .{ .table = &Fake.table, .model = &m, .positions = .hybrid };
    var x: Transformer = undefined;
    x.plugin = &bound;
    try t.expect(!nativeGroups(&x));
    Fake.width = 4;
    try t.expect(nativeGroups(&x));
    try t.expectEqual(@as(u32, 4), nativeGroupWidth(&x));
    Fake.drafter.group_width = null;
    try t.expect(nativeGroups(&x));
    try t.expectEqual(@as(u32, max_native_group), nativeGroupWidth(&x));
    Fake.drafter.finish_group = null;
    try t.expect(!nativeGroups(&x));
}

// Bar: a served drafter's default typical pair reaches the engine only from a drafter that offers one and answers true
// with a pair the rule reads; none, false, a bad pair, or a table that ends before the field is the exact rule.
test "plugin driver: a native drafter's default typical pair, and the exact rule otherwise" {
    const t = std.testing;
    const Fake = struct {
        var answer = true;
        var pair: [2]f32 = .{ 0.3, 0.09 };
        fn step(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
            return .ok;
        }
        fn typical(_: *anyopaque, delta: *f32, eps: *f32) callconv(.c) bool {
            delta.* = pair[0];
            eps.* = pair[1];
            return answer;
        }
        var drafter: abi.NativeDrafter = .{ .step = &step, .default_typical = &typical };
        const spec: abi.SpecHooks = .{ .native_drafter = &drafter };
        const cache: abi.CacheHooks = .{};
        const weights: abi.WeightHooks = .{};
        const table: abi.ModelTable = .{ .name = .of("native_fixture"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = &cache, .spec = &spec, .weights = &weights };
    };
    var m: u8 = 0;
    var bound: Bound = .{ .table = &Fake.table, .model = &m, .positions = .hybrid };
    var x: Transformer = undefined;
    x.plugin = &bound;
    const got = nativeDefaultTypical(&x).?;
    try t.expectEqual(@as(f32, 0.3), got.delta);
    try t.expectEqual(@as(f32, 0.09), got.eps);
    Fake.answer = false;
    try t.expect(nativeDefaultTypical(&x) == null);
    Fake.answer = true;
    Fake.pair = .{ 0.3, 1.5 };
    try t.expect(nativeDefaultTypical(&x) == null);
    Fake.pair = .{ 0.3, 0.09 };
    Fake.drafter.size = @offsetOf(abi.NativeDrafter, "default_typical");
    try t.expect(nativeDefaultTypical(&x) == null);
    Fake.drafter.size = @sizeOf(abi.NativeDrafter);
    Fake.drafter.default_typical = null;
    try t.expect(nativeDefaultTypical(&x) == null);
}

// Bar: a finished slot's sequence is kept for a native drafter; a later prompt names the slot it repeats furthest, how
// far, and what that slot ran past it; the oldest record gives way, and a model without a drafter keeps none.
test "plugin driver: a prompt names the finished slot whose sequence it repeats" {
    const t = std.testing;
    const Fake = struct {
        fn step(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
            return .ok;
        }
        const drafter: abi.NativeDrafter = .{ .step = &step };
        const spec: abi.SpecHooks = .{ .native_drafter = &drafter };
        const table: abi.ModelTable = .{ .name = .of("native_fixture"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = &.{}, .spec = &spec, .weights = &.{} };
        const bare: abi.ModelTable = .{ .name = .of("bare_fixture"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = &.{}, .weights = &.{} };
    };
    var m: u8 = 0;
    var bound: Bound = .{ .table = &Fake.table, .model = &m };
    defer for (&bound.seqs) |*q| q.tokens.deinit(std.heap.c_allocator);
    var x: Transformer = undefined;
    x.plugin = &bound;
    noteSequence(&x, 3, &.{ 1, 2, 3, 4 }, &.{ 7, 8 });
    noteSequence(&x, 5, &.{ 1, 2, 9 }, &.{6});
    const a = adoptFor(&x, &.{ 1, 2, 3, 4 }).?;
    try t.expectEqual(@as(u32, 3), a.slot);
    try t.expectEqual(@as(u64, 4), a.len);
    try t.expectEqualSlices(u32, &.{ 7, 8 }, a.tail);
    try t.expect(adoptFor(&x, &.{ 4, 4 }) == null);
    for ([_]u32{ 6, 7, 8 }) |id| noteSequence(&x, id, &.{id}, &.{});
    // Slot 3, recorded first, gave way.
    try t.expectEqual(@as(u32, 5), adoptFor(&x, &.{ 1, 2, 3, 4 }).?.slot);
    // A prompt that shares only its first ids with a record takes no state.
    try t.expect(adoptFor(&x, &.{ 1, 2, 4, 4, 4 }) == null);
    // The same prompt answered twice: the later answer's slot holds the drafter's state.
    noteSequence(&x, 10, &.{ 1, 2, 3, 4 }, &.{5});
    noteSequence(&x, 11, &.{ 1, 2, 3, 4 }, &.{6});
    const again = adoptFor(&x, &.{ 1, 2, 3, 4 }).?;
    try t.expectEqual(@as(u32, 11), again.slot);
    try t.expectEqualSlices(u32, &.{6}, again.tail);
    var plain_bound: Bound = .{ .table = &Fake.bare, .model = &m };
    x.plugin = &plain_bound;
    noteSequence(&x, 9, &.{ 1, 2 }, &.{});
    try t.expect(adoptFor(&x, &.{ 1, 2 }) == null);
}

// Bar: unretained slots release immediately on settle.release; retained slots defer release until evicted from seqs[4].
test "plugin driver: noteSequenceWith releases unretained slots immediately and evicted retained slots on overwrite" {
    const t = std.testing;
    const Fake = struct {
        var released: [8]u32 = @splat(0);
        var n_released: usize = 0;
        fn step(_: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
            return .ok;
        }
        fn releaseSlot(_: *anyopaque, slot: u32) callconv(.c) void {
            if (n_released < released.len) {
                released[n_released] = slot;
                n_released += 1;
            }
        }
        const drafter: abi.NativeDrafter = .{ .step = &step };
        const spec: abi.SpecHooks = .{ .native_drafter = &drafter };
        const table: abi.ModelTable = .{ .name = .of("native_release"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .release_slot = &releaseSlot, .cache = &.{}, .spec = &spec, .weights = &.{} };
    };
    Fake.n_released = 0;
    var m: u8 = 0;
    var bound: Bound = .{ .table = &Fake.table, .model = &m };
    defer for (&bound.seqs) |*q| q.tokens.deinit(std.heap.c_allocator);
    var x: Transformer = undefined;
    x.plugin = &bound;

    // Unretained slot (greedy): noted for copy-drafting, released immediately by settle.release.
    noteSequenceWith(&x, 1, &.{ 10, 20 }, &.{30}, false);
    var c1: ForwardCtx = undefined;
    c1.plugin_slot = 1;
    settle.release(&x, &c1);
    try t.expectEqual(@as(usize, 1), Fake.n_released);
    try t.expectEqual(@as(u32, 1), Fake.released[0]);
    try t.expectEqualSlices(u32, &.{30}, adoptFor(&x, &.{ 10, 20 }).?.tail);
    try t.expect(adoptRetainedFor(&x, &.{ 10, 20 }) == null);

    // Retained slots (sampled): settle.release defers release while in seqs[4]; a 5th entry evicts the oldest retained slot.
    for ([_]u32{ 2, 3, 4, 5 }) |id| {
        noteSequenceWith(&x, id, &.{id}, &.{}, true);
        var c: ForwardCtx = undefined;
        c.plugin_slot = id;
        settle.release(&x, &c);
    }
    try t.expectEqual(@as(u32, 2), adoptRetainedFor(&x, &.{2}).?.slot);
    try t.expectEqual(@as(usize, 1), Fake.n_released);
    // Evicting slot 2 triggers release_slot(2).
    noteSequenceWith(&x, 6, &.{6}, &.{}, true);
    try t.expectEqual(@as(usize, 2), Fake.n_released);
    try t.expectEqual(@as(u32, 2), Fake.released[1]);
    // Adopting slot 3 clears its retained bit so subsequent eviction does not double-release it.
    bound.clearRetainedSlot(3);
    noteSequenceWith(&x, 7, &.{7}, &.{}, false);
    try t.expectEqual(@as(usize, 2), Fake.n_released);
}

// Bar: a round's reported position is the start plus the tokens it committed, exactly: one reaching past it (the
// verify's rejected rows counted as kept) fails the request, and the position stays where it was.
test "plugin driver: a native round that reports a position other than its start plus its tokens fails" {
    const t = std.testing;
    const Fake = struct {
        var extra: u64 = 0;
        fn step(_: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            out.round = .{ .n = 2, .accepted = 1, .next_token = 9, .rows = 4, .position = f.positions.slice()[0] + 2 + extra };
            return .ok;
        }
        fn finish(_: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            out.round = .{ .position = 12 + 1 + accepted + extra };
            return .ok;
        }
        const drafter: abi.NativeDrafter = .{ .step = &step, .finish = &finish };
        const spec: abi.SpecHooks = .{ .native_drafter = &drafter };
        const cache: abi.CacheHooks = .{};
        const weights: abi.WeightHooks = .{};
        const table: abi.ModelTable = .{ .name = .of("native_fixture"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = undefined, .load = undefined, .unload = undefined, .forward = undefined, .cache = &cache, .spec = &spec, .weights = &weights };
    };
    var m: u8 = 0;
    var bound: Bound = .{ .table = &Fake.table, .model = &m, .positions = .hybrid };
    var x: Transformer = undefined;
    x.plugin = &bound;
    x.suppress_mask = null;
    var kv: KVCache = undefined;
    kv.entries = &.{};
    var off: usize = 12;
    var ctx: ForwardCtx = .{ .cache = &kv, .moe_seq_offset = &off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    ctx.native_p0 = 12;
    for ([_]u64{ 2, 1 }) |extra| {
        Fake.extra = extra;
        kv.step = 12;
        off = 12;
        try t.expectError(error.PluginForwardFailed, nativeRound(&x, &ctx, 5, .{ .cap = 4 }));
        try t.expectError(error.PluginForwardFailed, nativeFinish(&x, &ctx, 1));
        try t.expectEqual(@as(usize, 12), kv.step);
        try t.expectEqual(@as(usize, 12), off);
    }
    Fake.extra = 0;
    _ = try nativeRound(&x, &ctx, 5, .{ .cap = 4 });
    try t.expectEqual(@as(usize, 14), kv.step);
}

test "plugin driver: dist pipeline runs Stage 1 -> hop -> Stage 3 with clean ownership and error paths" {
    const t = std.testing;
    const MockModel = struct {
        stage1_calls: u32 = 0,
        stage3_calls: u32 = 0,
        fail_stage1: bool = false,
        null_stage1_hidden: bool = false,
        fail_stage3: bool = false,
        null_stage3_logits: bool = false,
        saw_stage3_val: f32 = 0,

        fn get(m: *anyopaque) *@This() {
            return @ptrCast(@alignCast(m));
        }
        fn plan(_: *const abi.Parsed, _: u32, _: [*]abi.LayerSpan, _: u32) callconv(.c) u32 {
            return 0;
        }
        fn serve(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            const self = get(m);
            if (f.hidden_in.ctx == null) {
                self.stage1_calls += 1;
                if (f.embeds.ctx != null or !f.want_hidden or f.logits != .none)
                    return abi.Verdict.refuse(.failed, "bad stage1 forward");
                if (self.fail_stage1) return abi.Verdict.refuse(.failed, "stage1 boom");
                if (self.null_stage1_hidden) return .ok;
                const vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
                out.hidden = .{ .ctx = mlx.mlx_array_new_data(&vals, &[_]c_int{ 1, 2, 4 }, 3, .float32).ctx };
                return .ok;
            }
            self.stage3_calls += 1;
            if (f.embeds.ctx != null or f.ids.ctx != null or f.tokens.len != 0)
                return abi.Verdict.refuse(.failed, "bad stage3 forward");
            if (self.fail_stage3) return abi.Verdict.refuse(.failed, "stage3 boom");
            const h_in: Array = .{ .ctx = f.hidden_in.ctx };
            mlx.check(mlx.mlx_array_eval(h_in)) catch return abi.Verdict.refuse(.failed, "eval fail");
            const data = mlx.mlx_array_data_float32(h_in) orelse return abi.Verdict.refuse(.failed, "no data");
            self.saw_stage3_val = data[0];
            if (!self.null_stage3_logits and f.logits != .none) {
                const lvals = [_]f32{ data[0] * 2.0, data[1] * 2.0, data[7] * 2.0 };
                out.logits = .{ .ctx = mlx.mlx_array_new_data(&lvals, &[_]c_int{ 1, 3 }, 2, .float32).ctx };
            }
            if (f.want_hidden) {
                const hvals = [_]f32{ data[0] + 1.0, data[1], data[2], data[3], data[4], data[5], data[6], data[7] };
                out.hidden = .{ .ctx = mlx.mlx_array_new_data(&hvals, &[_]c_int{ 1, 2, 4 }, 3, .float32).ctx };
            }
            return .ok;
        }
        const dist_hooks: abi.DistHooks = .{ .plan = &plan, .serve = &serve };
        const cache_hooks: abi.CacheHooks = .{};
        const weight_hooks: abi.WeightHooks = .{};
        const table: abi.ModelTable = .{
            .name = .of("dist_fixture"),
            .claims = undefined,
            .parse = undefined,
            .free_parsed = undefined,
            .bill = undefined,
            .load = undefined,
            .unload = undefined,
            .forward = undefined,
            .cache = &cache_hooks,
            .dist = &dist_hooks,
            .weights = &weight_hooks,
        };
    };
    const MockHopper = struct {
        calls: u32 = 0,
        last_offset: usize = 0,
        fail: bool = false,

        feeds: u32 = 0,

        fn feedOnly(self: *@This(), _: Array, offset: usize) !void {
            self.feeds += 1;
            self.last_offset = offset;
        }

        fn hop(self: *@This(), h: Array, offset: usize) !Array {
            self.calls += 1;
            self.last_offset = offset;
            if (self.fail) return error.DistPeerDiverged;
            try t.expectEqualSlices(c_int, &.{ 1, 2, 4 }, mlx.getShape(h));
            try t.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(h));
            try mlx.check(mlx.mlx_array_eval(h));
            const src = mlx.mlx_array_data_float32(h) orelse return error.NoData;
            var transformed: [8]f32 = undefined;
            for (&transformed, src[0..8]) |*dst, v| dst.* = v + 10.0;
            return mlx.mlx_array_new_data(&transformed, &[_]c_int{ 1, 2, 4 }, 3, .float32);
        }
    };

    const base_f: abi.Forward = .{
        .mode = .prefill,
        .logits = .last_row,
        .want_hidden = true,
        .rows = 2,
        .tokens = .{},
    };

    // Happy path: Stage 1 -> hop (+10) -> Stage 3 (*2 logits, +1 hidden[0]).
    {
        var mm: MockModel = .{};
        var hopper: MockHopper = .{};
        var out: abi.ForwardOut = .{};
        try forwardDistPipeline(&MockModel.table, &mm, &MockModel.dist_hooks, &base_f, 7, &hopper, &out, &.{});
        defer freeOut(&out, &.{});
        try t.expectEqual(@as(u32, 1), mm.stage1_calls);
        try t.expectEqual(@as(u32, 1), hopper.calls);
        try t.expectEqual(@as(usize, 7), hopper.last_offset);
        try t.expectEqual(@as(u32, 1), mm.stage3_calls);
        try t.expectApproxEqAbs(@as(f32, 11.0), mm.saw_stage3_val, 1e-6);

        const logits: Array = .{ .ctx = out.logits.ctx };
        try mlx.check(mlx.mlx_array_eval(logits));
        const lg = mlx.mlx_array_data_float32(logits).?[0..3];
        try t.expectApproxEqAbs(@as(f32, 22.0), lg[0], 1e-6);
        try t.expectApproxEqAbs(@as(f32, 24.0), lg[1], 1e-6);
        try t.expectApproxEqAbs(@as(f32, 36.0), lg[2], 1e-6);

        const hidden: Array = .{ .ctx = out.hidden.ctx };
        try mlx.check(mlx.mlx_array_eval(hidden));
        try t.expectApproxEqAbs(@as(f32, 12.0), mlx.mlx_array_data_float32(hidden).?[0], 1e-6);
    }

    // A cache-only chunk feeds the ring and returns: no hop, no Stage 3, nothing for the caller to settle.
    {
        var mm: MockModel = .{};
        var hopper: MockHopper = .{};
        var out: abi.ForwardOut = .{};
        var f = base_f;
        f.logits = .none;
        f.want_hidden = false;
        try forwardDistPipeline(&MockModel.table, &mm, &MockModel.dist_hooks, &f, 9, &hopper, &out, &.{});
        try t.expectEqual(@as(u32, 1), mm.stage1_calls);
        try t.expectEqual(@as(u32, 1), hopper.feeds);
        try t.expectEqual(@as(u32, 0), hopper.calls);
        try t.expectEqual(@as(u32, 0), mm.stage3_calls);
        try t.expectEqual(@as(usize, 9), hopper.last_offset);
        try t.expect(out.logits.ctx == null and out.hidden.ctx == null);
    }

    // Stage 1 failure skips hop and Stage 3.
    {
        var mm: MockModel = .{ .fail_stage1 = true };
        var hopper: MockHopper = .{};
        var out: abi.ForwardOut = .{};
        try t.expectError(error.PluginForwardFailed, forwardDistPipeline(&MockModel.table, &mm, &MockModel.dist_hooks, &base_f, 0, &hopper, &out, &.{}));
        try t.expectEqual(@as(u32, 0), hopper.calls);
        try t.expectEqual(@as(u32, 0), mm.stage3_calls);
    }

    // Null Stage 1 hidden fails before hop.
    {
        var mm: MockModel = .{ .null_stage1_hidden = true };
        var hopper: MockHopper = .{};
        var out: abi.ForwardOut = .{};
        try t.expectError(error.PluginForwardFailed, forwardDistPipeline(&MockModel.table, &mm, &MockModel.dist_hooks, &base_f, 0, &hopper, &out, &.{}));
        try t.expectEqual(@as(u32, 0), hopper.calls);
    }

    // Hop failure propagates cleanly without running Stage 3.
    {
        var mm: MockModel = .{};
        var hopper: MockHopper = .{ .fail = true };
        var out: abi.ForwardOut = .{};
        try t.expectError(error.DistPeerDiverged, forwardDistPipeline(&MockModel.table, &mm, &MockModel.dist_hooks, &base_f, 4, &hopper, &out, &.{}));
        try t.expectEqual(@as(u32, 1), hopper.calls);
        try t.expectEqual(@as(u32, 0), mm.stage3_calls);
    }

    // Stage 3 failure and missing logits both fail cleanly.
    {
        var mm: MockModel = .{ .fail_stage3 = true };
        var hopper: MockHopper = .{};
        var out: abi.ForwardOut = .{};
        try t.expectError(error.PluginForwardFailed, forwardDistPipeline(&MockModel.table, &mm, &MockModel.dist_hooks, &base_f, 0, &hopper, &out, &.{}));
    }
    {
        var mm: MockModel = .{ .null_stage3_logits = true };
        var hopper: MockHopper = .{};
        var out: abi.ForwardOut = .{};
        try t.expectError(error.PluginForwardFailed, forwardDistPipeline(&MockModel.table, &mm, &MockModel.dist_hooks, &base_f, 0, &hopper, &out, &.{}));
    }
}

test "plugin driver forward routes through DistHooks.serve when dist_peer is set and table.forward when null" {
    const t = std.testing;

    const RouteModel = struct {
        direct_calls: u32 = 0,
        dist_stage1_calls: u32 = 0,

        fn get(m: *anyopaque) *@This() {
            return @ptrCast(@alignCast(m));
        }
        fn plan(_: *const abi.Parsed, _: u32, _: [*]abi.LayerSpan, _: u32) callconv(.c) u32 {
            return 0;
        }
        fn distServe(m: *anyopaque, _: *const abi.Forward, _: *abi.ForwardOut) callconv(.c) abi.Verdict {
            get(m).dist_stage1_calls += 1;
            // Fail Stage 1 cleanly before `peer.hop` so no live RDMA peer is dereferenced.
            return abi.Verdict.refuse(.failed, "dist stage1 reached");
        }
        fn directForward(m: *anyopaque, _: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            get(m).direct_calls += 1;
            const vals = [_]f32{ 1.0, 2.0, 3.0 };
            out.logits = .{ .ctx = mlx.mlx_array_new_data(&vals, &[_]c_int{ 1, 1, 3 }, 3, .float32).ctx };
            return .ok;
        }
        const dist_hooks: abi.DistHooks = .{ .plan = &plan, .serve = &distServe };
        const cache_hooks: abi.CacheHooks = .{};
        const weight_hooks: abi.WeightHooks = .{};
        const table: abi.ModelTable = .{
            .name = .of("route_fixture"),
            .claims = undefined,
            .parse = undefined,
            .free_parsed = undefined,
            .bill = undefined,
            .load = undefined,
            .unload = undefined,
            .forward = &directForward,
            .cache = &cache_hooks,
            .dist = &dist_hooks,
            .weights = &weight_hooks,
        };
    };

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var binding: plugin_config.Binding = .{ .table = &RouteModel.table, .parsed = .{} };
    var xfm: Transformer = undefined;
    xfm.allocator = t.allocator;
    xfm.s = s;
    xfm.config = .{ .plugin = &binding };
    xfm.embedding_mode = false;
    xfm.ane_prefill = null;
    xfm.plugin = null;
    xfm.rht = null;

    var kv = try KVCache.init(t.allocator, 1);
    defer kv.deinit();
    var moe_off: usize = 0;
    var ctx: ForwardCtx = .{
        .cache = &kv,
        .moe_seq_offset = &moe_off,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
    };

    const tok_vals = [_]i32{5};
    const token_ids = mlx.mlx_array_new_data(&tok_vals, &[_]c_int{ 1, 1 }, 2, .int32);
    defer _ = mlx.mlx_array_free(token_ids);

    var fake_peer: distributed.Peer = undefined;
    fake_peer.mode = .pipeline;
    fake_peer.tensor_slots = 0;
    var rm: RouteModel = .{};
    var bound: Bound = .{
        .table = &RouteModel.table,
        .model = &rm,
        .dist_peer = &fake_peer,
    };
    try t.expectError(error.PluginForwardFailed, forward(&xfm, &bound, &ctx, token_ids));
    try t.expectEqual(@as(u32, 1), rm.dist_stage1_calls);
    try t.expectEqual(@as(u32, 0), rm.direct_calls);

    bound.dist_peer = null;
    const logits = try forward(&xfm, &bound, &ctx, token_ids);
    defer _ = mlx.mlx_array_free(logits);
    try t.expectEqual(@as(u32, 1), rm.dist_stage1_calls);
    try t.expectEqual(@as(u32, 1), rm.direct_calls);
}

test "plugin driver: a stale shard index cannot suppress resident weights" {
    const t = std.testing;
    const Filter = struct {
        fn keep(_: *const abi.Parsed, key: abi.Str) callconv(.c) bool {
            return std.mem.eql(u8, key.slice(), "w");
        }
    };
    var table = AuxFake.table(&.{});
    table.weights = &.{ .keep_key = &Filter.keep };
    const binding: plugin_config.Binding = .{ .table = &table };
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(t.io, &buf)];
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = "" });
    const index = "model.safetensors.index.json";
    try tmp.dir.writeFile(t.io, .{ .sub_path = index, .data = "{\"weight_map\":{\"w\":\"old.safetensors\"}}" });
    try t.expect(keepsAny(t.io, t.allocator, &binding, dir));
    try tmp.dir.writeFile(t.io, .{ .sub_path = index, .data = "{\"weight_map\":{\"unused\":\"model.safetensors\"}}" });
    try t.expect(!keepsAny(t.io, t.allocator, &binding, dir));
    // One named shard on disk makes the index valid, whatever else it names.
    try tmp.dir.writeFile(t.io, .{ .sub_path = index, .data = "{\"weight_map\":{\"w\":\"old.safetensors\",\"unused\":\"model.safetensors\"}}" });
    try t.expect(!keepsAny(t.io, t.allocator, &binding, dir));
}

test "plugin forward: a paired rank is handed no cancel flag" {
    var flag: std.atomic.Value(bool) = .init(false);
    var ctx: ForwardCtx = undefined;
    ctx.cancel_flag = &flag;
    var b: Bound = undefined;
    b.dist_peer = null;
    try std.testing.expect(cancelPtr(&b, &ctx) != null);
    var peer: distributed.Peer = undefined;
    b.dist_peer = &peer;
    try std.testing.expect(cancelPtr(&b, &ctx) == null);
}
