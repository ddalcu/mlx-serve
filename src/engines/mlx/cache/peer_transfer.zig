//! Inference-thread RAM prefix-cache export (`exportWireModule`), peer import (`importWireModule`), and side-queue RPC.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const plugin_abi = @import("../../../abi/plugin.zig");
const plugin_driver = @import("../plugin/driver.zig");
const kv_quant = @import("../../../sdk/blocks/attention/kv_quant.zig");
const decode_attn_quant = @import("../../../sdk/blocks/attention/decode_attn_quant.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const log = @import("../../../sdk/util/log.zig");
const transformer_mod = @import("../transformer.zig");
const prefix_cache_mod = @import("prefix_cache.zig");
const peer_wire = @import("peer_wire.zig");
const peer_kv = @import("peer_kv.zig");
const lane_qmm = @import("../../../sdk/blocks/qmm/lane_qmm.zig");
const lora_stack = @import("../../../sdk/weights/lora.zig");
const glp = @import("../../../sdk/weights/glp.zig");
const prefill_mod = @import("../prefill.zig");
const pack_identity_mod = @import("pack_identity.zig");
const env_vars = @import("../../../env.zig");
const forceGpuFamilyFallback = @import("../../../mlx/device.zig").forceGpuFamilyFallback;
const publishHotCacheResidency = @import("budget.zig").publishHotCacheResidency;
const stagedHostBytes = @import("budget.zig").stagedHostBytes;
const prefillHeadroomNow = @import("../admission/prefill_chunk.zig").prefillHeadroomNow;
const module_record = @import("ssd/module_record.zig");
const nowMsMonotonic = io_util.nowMsMonotonic;
const requests = @import("../../../host/gpu_thread/requests.zig");
const LoadedModel = @import("../../../host/registry/registry.zig").LoadedModel;
const Scheduler = @import("../scheduler.zig").Scheduler;
const http_server = @import("../../../host/http/server.zig");

const Transformer = transformer_mod.Transformer;
const ModelConfig = model_mod.ModelConfig;

pub fn modelLayoutKey(cfg: *const ModelConfig, xfm: *const Transformer) u64 {
    var h = std.hash.Wyhash.init(0x6c61_796f_7574_3630);
    const plugin_name = if (xfm.plugin) |b| b.table.name.slice() else null;
    if (xfm.plugin) |b| {
        h.update(b.table.name.slice());
        if (b.table.cache.layout) |layout_fn| if (cfg.plugin) |pb| {
            var layers: [128]plugin_abi.LayerCache = undefined;
            const n = layout_fn(&pb.parsed, null, &layers, layers.len);
            for (layers[0..n]) |lc| {
                std.hash.autoHash(&h, .{ @backingInt(lc.kind), lc.nope, lc.kv_source, lc.window, lc.kv_heads, lc.k_dim, lc.v_dim });
            }
        };
    } else {
        h.update(cfg.model_type);
    }
    if (cfg.cacheLayoutNamespace()) |ns| {
        h.update("\x00");
        h.update(ns);
    }
    const tp_invariant_cache = if (plugin_name) |name| std.mem.eql(u8, name, "deepseek_v41") else false;
    const moe_inter = if (tp_invariant_cache)
        cfg.moe_intermediate_size * (if (cfg.dist_shard) |sh| sh.size else 1)
    else
        cfg.moe_intermediate_size;
    std.hash.autoHash(&h, .{
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        moe_inter,
        cfg.num_experts,
        cfg.vocab_size,
        cfg.sliding_window,
    });
    if (if (tp_invariant_cache) null else cfg.dist_shard) |sh| {
        std.hash.autoHash(&h, .{ @as(u8, 1), sh.rank, sh.size });
    } else {
        std.hash.autoHash(&h, @as(u8, 0));
    }
    return h.final();
}

fn optBoolTag(v: ?bool) u8 {
    return if (v) |b| (if (b) 2 else 1) else 0;
}

pub fn modelSettingsKey(lm: *const LoadedModel, cfg: *const ModelConfig, xfm: *const Transformer) u64 {
    var h = std.hash.Wyhash.init(0x7365_7474_696e_6773);
    const head_mxfp8 = cfg.lm_head_mxfp8_override orelse transformer_mod.cli().lm_head_mxfp8_cli;
    const mtp_loaded = lm.mtp != null or xfm.dsparkStages() > 0;
    const dq_active = decode_attn_quant.decodeAttnQuantEnabled() and xfm.dense_attn_proj;
    std.hash.autoHash(&h, .{
        optBoolTag(head_mxfp8),
        mtp_loaded,
        optBoolTag(cfg.mtp_override),
        optBoolTag(cfg.int8_prefill_override),
        dq_active,
        decode_attn_quant.decodeAttnQuantExplicit(),
        Transformer.mtpHeadKvQuantEnabled(),
    });
    if (cfg.stream_experts_override) |se| {
        switch (se) {
            .on => std.hash.autoHash(&h, .{ @as(u8, 1), @as(u64, 0) }),
            .rows => |r| std.hash.autoHash(&h, .{ @as(u8, 2), @as(u64, r) }),
        }
    } else {
        std.hash.autoHash(&h, @as(u8, 0));
    }
    std.hash.autoHash(&h, plugin_driver.auxSettingsKey(xfm));
    // What the SSD tier namespaces its entries by: int8 prefill writes other K/V, a launch adapter other weights.
    std.hash.autoHash(&h, if (xfm.plugin) |b| lane_qmm.prefillMode(@intFromPtr(b.model)) else lane_qmm.PrefillMode.off);
    var ids_buf: [64]u8 = undefined;
    if (lora_stack.launchNamespace(&ids_buf, lm.path)) |ns| {
        h.update("\x01");
        h.update(ns);
    }
    var glp_buf: [64]u8 = undefined;
    if (glp.launchNamespace(&glp_buf, lm.path)) |ns| {
        h.update("\x02");
        h.update(ns);
    }
    std.hash.autoHash(&h, .{ env_vars.int(.LAYER_CAP, usize, 0), env_vars.on(.DSV4_SKIP_MOE), forceGpuFamilyFallback() });
    if (model_mod.getConfigOverrides()) |raw| {
        h.update("\x00");
        h.update(raw);
    }
    return h.final();
}

fn rawArrayBytes(a: mlx.mlx_array) ?[*]const u8 {
    return switch (mlx.mlx_array_dtype(a)) {
        .bool_ => @ptrCast(mlx.mlx_array_data_bool(a) orelse return null),
        .uint8, .int8 => @ptrCast(mlx.mlx_array_data_uint8(a) orelse return null),
        .uint16, .int16 => @ptrCast(mlx.mlx_array_data_uint16(a) orelse return null),
        .uint32, .int32 => @ptrCast(mlx.mlx_array_data_uint32(a) orelse return null),
        .uint64, .int64 => @ptrCast(mlx.mlx_array_data_uint64(a) orelse return null),
        .float32 => @ptrCast(mlx.mlx_array_data_float32(a) orelse return null),
        .float16 => @ptrCast(mlx.mlx_array_data_float16(a) orelse return null),
        .bfloat16 => @ptrCast(mlx.mlx_array_data_bfloat16(a) orelse return null),
        else => null,
    };
}

fn materializeExportTensors(tensors: []plugin_abi.AuxTensor, s: mlx.mlx_stream) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (tensors) |*t| {
        const src: mlx.mlx_array = .{ .ctx = t.array.ctx };
        var cont = mlx.mlx_array_new();
        {
            errdefer _ = mlx.mlx_array_free(cont);
            try mlx.check(mlx.mlx_contiguous(&cont, src, false, s));
        }
        _ = mlx.mlx_array_free(src);
        t.array.ctx = cont.ctx;
        try mlx.check(mlx.mlx_vector_array_append_value(vec, cont));
    }
    try mlx.check(mlx.mlx_eval(vec));
    if (mlx.errorPending()) return error.MlxError;
}

pub fn exportWireModule(
    allocator: std.mem.Allocator,
    io: std.Io,
    sch: *const Scheduler,
    lm: *LoadedModel,
    prompt_ids: []const u32,
    has_tools: bool,
    kv_quant_override: ?kv_quant.KVQuantConfig,
    variant: u64,
    cache_key: u64,
    max_bytes: usize,
) !requests.CacheExportOutcome {
    return exportWireModuleWithBudget(allocator, io, sch, lm, prompt_ids, has_tools, kv_quant_override, variant, cache_key, 0, max_bytes, false);
}

const RamModuleHit = prefix_cache_mod.HotPrefixCache.RamModuleHit;

/// The snapshot an SSD record was read back into, freed when the export is done with it.
const DiskSession = struct {
    xfm: ?*const Transformer = null,
    snapshot: plugin_abi.Handle = null,

    fn release(self: *DiskSession) void {
        if (self.snapshot != null) plugin_driver.auxFree(self.xfm.?, self.snapshot);
        self.snapshot = null;
    }
};

const SessionLookup = union(enum) { none, hit: RamModuleHit, refused: requests.CacheExportOutcome };

/// Which entry of a session an export builds: its prompt boundary, or the decode-end entry beside it.
const Pick = enum { boundary, tail };

const ExportOk = @FieldType(requests.CacheExportOutcome, "ok");

pub var after_aux_import_for_test: ?*const fn () void = null;

/// The prompt boundary a session's newest tip names, else the next boundary of the session that has a record, in RAM or
/// on the SSD (`tipHit`). A session whose every tip is gone is `none`: the caller sees `session_not_found`. With
/// `.tail`, the decode-end entry the session committed after its newest tip's boundary (`ramTailOfTip`), RAM only.
fn sessionHit(
    allocator: std.mem.Allocator,
    sch: *const Scheduler,
    cfg: *const ModelConfig,
    hc: *prefix_cache_mod.HotPrefixCache,
    xfm: *Transformer,
    session: u64,
    max_bytes: usize,
    holder: *DiskSession,
    pick: Pick,
) SessionLookup {
    var walk: prefix_cache_mod.HotPrefixCache.TipWalk = .{ .session = session };
    if (pick == .tail) {
        const tip = walk.next(hc) orelse return .none;
        return if (hc.ramTailOfTip(tip, session)) |hit| .{ .hit = hit } else .none;
    }
    while (walk.next(hc)) |tip| {
        const had_error = mlx.errorPending();
        const found = tipHit(allocator, sch, cfg, hc, xfm, session, tip, max_bytes, holder);
        if (found != .none) return found;
        mlx.dropLatchedErrorUnless(had_error);
    }
    return .none;
}

/// The prompt boundary a tip names, found by identity: the RAM entry with that id and length, else the SSD record with
/// it. The record is read back into a snapshot (`holder` frees it) so it exports the way a RAM entry does, under the
/// variant the tip was committed with. The envelope carries the asking session, so the importer records it as an owner
/// even when another session wrote the entry. A tip whose entry is gone, or whose record cannot be read, is `none`.
fn tipHit(
    allocator: std.mem.Allocator,
    sch: *const Scheduler,
    cfg: *const ModelConfig,
    hc: *prefix_cache_mod.HotPrefixCache,
    xfm: *Transformer,
    session: u64,
    tip: prefix_cache_mod.HotPrefixCache.SessionTip,
    max_bytes: usize,
    holder: *DiskSession,
) SessionLookup {
    if (hc.ramHitOfTip(tip, session)) |hit| return .{ .hit = hit };
    const d = if (hc.disk) |*dd| dd else return .none;
    const ref = d.moduleByBoundary(tip.id, tip.n) orelse return .none;
    const binding = prefix_cache_mod.ModuleBinding.forVariant(xfm, tip.variant) orelse return .none;
    const header = d.readModuleHeader(ref.id) catch return .none;
    defer d.allocator.free(header);
    const inventory = d.moduleInventory(ref.id) orelse return .none;
    var stored: u64 = 0;
    for (inventory) |t| stored += t.bytes;
    if (stored > max_bytes) return .{ .refused = .{ .too_large = @intCast(stored) } };
    var plan_peak: u64 = 0;
    if (!plugin_driver.auxImportPlan(binding.xfm, header, &plan_peak).isOk()) return .none;
    const peak = prefill_mod.moduleImportPeak(plan_peak, inventory) catch return .{ .refused = .no_memory };
    if (peak > prefillHeadroomNow(cfg, stagedHostBytes(@constCast(sch)))) return .{ .refused = .no_memory };

    var arrays = d.loadModuleParts(ref.id) catch return .none;
    defer d.freeNamed(&arrays);
    const tensors = allocator.alloc(plugin_abi.AuxTensor, arrays.items.len) catch return .{ .refused = .no_memory };
    defer allocator.free(tensors);
    for (arrays.items, tensors) |array, *t| t.* = .{ .name = .of(array.key), .array = .{ .ctx = array.arr.ctx } };
    var snapshot: plugin_abi.Handle = null;
    const imported = plugin_driver.auxImportArrays(binding.xfm, ref.tokens, header, tensors, &snapshot).isOk();
    if (after_aux_import_for_test) |probe| probe();
    if (!imported or snapshot == null or mlx.errorPending()) {
        if (snapshot != null) plugin_driver.auxFree(binding.xfm, snapshot);
        return .none;
    }
    holder.* = .{ .xfm = binding.xfm, .snapshot = snapshot };
    return .{ .hit = .{
        .payload = .{
            .binding = binding,
            .snapshot = snapshot,
            .n = ref.tokens.len,
            .prefix_key = ref.prefix_key,
            .aux_bytes = plugin_driver.auxBytes(binding.xfm, snapshot),
            .disk_id = ref.id,
        },
        .tokens = ref.tokens,
        .quant_config = ref.quant,
        .cache_key = 0,
        .has_tools = ref.has_tools,
        .media = ref.media,
        .session = session,
    } };
}

/// A session export sends the session's prompt boundary and, when it has one, the decode-end entry it committed after
/// it, both in one bundle (`peer_wire.writeBundle`): the receiver keeps both, so a next prompt that extends the reply
/// restores the tail and one that drops it restores the boundary whole. Anything that keeps the tail out (it is
/// gone, over `max_bytes` with the boundary, refused by the transfer budget or memory, an export error) sends the
/// boundary alone.
fn exportWireModuleWithBudget(
    allocator: std.mem.Allocator,
    io: std.Io,
    sch: *const Scheduler,
    lm: *LoadedModel,
    prompt_ids: []const u32,
    has_tools: bool,
    kv_quant_override: ?kv_quant.KVQuantConfig,
    variant: u64,
    cache_key: u64,
    session: u64,
    max_bytes: usize,
    admit_transfer_budget: bool,
) !requests.CacheExportOutcome {
    var tail_from: usize = 0;
    const base = try exportWireModuleOnce(allocator, io, sch, lm, prompt_ids, has_tools, kv_quant_override, variant, cache_key, session, max_bytes, admit_transfer_budget, .boundary, &tail_from);
    if (session == 0 or base != .ok) return base;
    const remaining = max_bytes -| peer_wire.bundleSize(&.{ base.ok.bytes.len, 0 });
    if (remaining == 0) return base;
    const tail = exportWireModuleOnce(allocator, io, sch, lm, prompt_ids, has_tools, kv_quant_override, variant, cache_key, session, remaining, admit_transfer_budget, .tail, &tail_from) catch return base;
    if (tail != .ok) return base;
    return .{ .ok = bundleOrBoundary(allocator, base.ok, tail.ok, tail_from, admit_transfer_budget) };
}

/// Both members stay reserved until the bundle copy is complete.
fn bundleOrBoundary(allocator: std.mem.Allocator, base: ExportOk, tail: ExportOk, tail_from: usize, admit: bool) ExportOk {
    const total = peer_wire.bundleSize(&.{ base.bytes.len, tail.bytes.len });
    defer {
        allocator.free(tail.bytes);
        if (admit) http_server.releaseCacheExportBytes(@intCast(tail.bytes.len));
    }
    if (admit and !http_server.reserveCacheExportBytes(total)) return base;
    const bytes = allocator.alloc(u8, total) catch {
        if (admit) http_server.releaseCacheExportBytes(total);
        return base;
    };
    peer_wire.writeBundle(bytes, &.{ .{ .tail_from = 0, .body = base.bytes }, .{ .tail_from = tail_from, .body = tail.bytes } });
    allocator.free(base.bytes);
    if (admit) http_server.releaseCacheExportBytes(@intCast(base.bytes.len));
    const peak = if (admit) @max(base.planned_peak -| base.bytes.len, tail.planned_peak -| tail.bytes.len) +| total else 0;
    log.info("[hot-cache] peer module export: bundle of {d} + {d} tokens, bytes={d}\n", .{ base.n, tail.n, total });
    return .{ .bytes = bytes, .n = tail.n, .export_ms = base.export_ms + tail.export_ms, .planned_peak = peak };
}

fn exportWireModuleOnce(
    allocator: std.mem.Allocator,
    io: std.Io,
    sch: *const Scheduler,
    lm: *LoadedModel,
    prompt_ids: []const u32,
    has_tools: bool,
    kv_quant_override: ?kv_quant.KVQuantConfig,
    variant: u64,
    cache_key: u64,
    session: u64,
    max_bytes: usize,
    admit_transfer_budget: bool,
    pick: Pick,
    tail_from: *usize,
) !requests.CacheExportOutcome {
    const t0 = io_util.nowUsMonotonic(io);
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);

    const xfm = lm.transformer orelse return .unsupported_model;
    const cfg = lm.config orelse return .unsupported_model;
    const hc = lm.prefix_cache orelse return .unsupported_model;
    const kv_owned = engineOwnsCache(cfg, xfm);
    if (!kv_owned and prefix_cache_mod.ModuleBinding.init(xfm) == null) return .unsupported_model;
    const pack_identity = switch (pack_identity_mod.status(lm.pack_identity)) {
        .ready => |id| id,
        .pending => return .identity_pending,
        .unsupported => return .transfer_unsupported,
    };
    const quant_config = kv_quant_override orelse cfg.kv_quant_override orelse sch.kv_quant_config;
    if (kv_owned) {
        // The KV cache keys no variant, and a session names its newest entry, sent alone (no decode-end tail).
        if (variant != 0 or pick == .tail) return .not_found;
        const hybrid = cfg.needsSsmEntries();
        const m = (if (session != 0) hc.kvSessionMatch(session, quant_config, hybrid) else hc.kvExportMatch(prompt_ids, has_tools, quant_config, hybrid, 1)) orelse return .not_found;
        var enc = peer_kv.encode(allocator, m, xfm.s) catch |err| return if (err == error.UnsupportedState) .unsupported_model else err;
        defer enc.deinit();
        const in: peer_wire.EnvelopeInput = .{
            .layout_key = modelLayoutKey(cfg, xfm),
            .pack_identity = pack_identity,
            .settings = modelSettingsKey(lm, cfg, xfm),
            .prefix_key = 0,
            .cache_key = if (cache_key != 0) cache_key else m.entry.cache_key,
            .variant = 0,
            .has_tools = m.entry.has_tools,
            .quant_config = quant_config,
            .ids = m.entry.tokens[0..m.n],
            .session = session,
            .plugin_header = enc.header,
            .tensors = enc.tensors,
        };
        return writeExport(allocator, io, sch, cfg, hc, in, enc.arrays, 0, max_bytes, admit_transfer_budget, t0);
    }

    var from_disk: DiskSession = .{};
    defer from_disk.release();
    const hit = if (session != 0) switch (sessionHit(allocator, sch, cfg, hc, xfm, session, max_bytes, &from_disk, pick)) {
        .hit => |h| h,
        .none => return .not_found,
        .refused => |outcome| return outcome,
    } else blk: {
        const by_prompt = prefix_cache_mod.ModuleBinding.forVariant(xfm, variant) orelse return .not_found;
        break :blk hc.findRamModule(by_prompt, prompt_ids, has_tools, quant_config) orelse return .not_found;
    };
    const binding = hit.payload.binding;
    tail_from.* = hit.payload.tail_from;

    var info: plugin_abi.AuxSnapshotInfo = .{};
    if (!plugin_driver.auxDescribe(binding.xfm, hit.payload.snapshot, &info).isOk() or
        info.n != hit.payload.n or
        info.n != hit.tokens.len or
        prefix_cache_mod.variantKey(info.prefix_key, binding.variant) != hit.payload.prefix_key or
        !std.mem.eql(u32, info.ids.slice(), hit.tokens) or
        mlx.errorPending())
    {
        return .not_found;
    }

    const exp = try prefix_cache_mod.ModuleExport.create(allocator, hit.payload);
    defer exp.destroy(allocator);

    var inv_arena = std.heap.ArenaAllocator.init(allocator);
    defer inv_arena.deinit();
    const inv = try exp.inventory(inv_arena.allocator());

    var plugin_import_peak: u64 = 0;
    if (admit_transfer_budget and !plugin_driver.auxImportPlan(binding.xfm, exp.header[0..exp.out.header_len], &plugin_import_peak).isOk()) return .no_memory;
    try materializeExportTensors(exp.tensors[0..exp.out.tensor_len], xfm.s);
    const arrays = try allocator.alloc(mlx.mlx_array, exp.out.tensor_len);
    defer allocator.free(arrays);
    for (exp.tensors[0..exp.out.tensor_len], arrays) |t, *arr| arr.* = .{ .ctx = t.array.ctx };

    return writeExport(allocator, io, sch, cfg, hc, .{
        .layout_key = modelLayoutKey(cfg, xfm),
        .pack_identity = pack_identity,
        .settings = modelSettingsKey(lm, cfg, xfm),
        .prefix_key = info.prefix_key,
        .cache_key = if (cache_key != 0) cache_key else hit.cache_key,
        .variant = binding.variant,
        .has_tools = hit.has_tools,
        .quant_config = hit.quant_config,
        .ids = hit.tokens,
        .plugin_header = exp.header[0..exp.out.header_len],
        .tensors = inv,
        .media = hit.media,
        .session = hit.session,
    }, arrays, plugin_import_peak, max_bytes, admit_transfer_budget, t0);
}

/// A model whose state lives in the engine's `KVCache` (no auxiliary table) and whose pack allows prefix reuse
/// (`HotPrefixCache.shouldUse`): `peer_kv` carries its entries.
fn engineOwnsCache(cfg: *const ModelConfig, xfm: *const Transformer) bool {
    return plugin_driver.auxBinding(xfm) == null and cfg.caps().prefix_cache;
}

/// Prices and reserves the transfer, then writes `in` with `arrays` (contiguous, evaluated, one per tensor) as its
/// payload. The reservation stays with a returned body: the sender releases it once the bytes are gone.
fn writeExport(
    allocator: std.mem.Allocator,
    io: std.Io,
    sch: *const Scheduler,
    cfg: *const ModelConfig,
    hc: *const prefix_cache_mod.HotPrefixCache,
    in: peer_wire.EnvelopeInput,
    arrays: []const mlx.mlx_array,
    plugin_import_peak: u64,
    max_bytes: usize,
    admit_transfer_budget: bool,
    t0: i64,
) !requests.CacheExportOutcome {
    const total_len = try peer_wire.encodedSize(in.ids.len, in.media.len, in.session, in.plugin_header.len, in.tensors);
    if (total_len > max_bytes) return .{ .too_large = @intCast(total_len) };
    const planned_peak: u64 = if (admit_transfer_budget)
        try std.math.add(u64, try prefill_mod.moduleImportPeak(plugin_import_peak, in.tensors), @intCast(total_len))
    else
        0;
    if (admit_transfer_budget and planned_peak > prefillHeadroomNow(cfg, stagedHostBytes(@constCast(sch))) +| hc.residentBytes()) return .no_memory;
    if (admit_transfer_budget and !http_server.reserveCacheExportBytes(@intCast(total_len))) return .no_memory;
    var transfer_reserved = admit_transfer_budget;
    defer if (transfer_reserved) http_server.releaseCacheExportBytes(@intCast(total_len));

    const out = try allocator.alloc(u8, total_len);
    errdefer allocator.free(out);
    var cursor = try peer_wire.writeEnvelopePrefix(out, in);
    for (arrays, in.tensors) |arr, t| {
        const nb: usize = @intCast(t.bytes);
        const src = rawArrayBytes(arr) orelse return error.UnreadableExportTensor;
        @memcpy(out[cursor..][0..nb], src[0..nb]);
        cursor += nb;
    }
    peer_wire.stampChecksum(out);

    const elapsed_ms: u64 = @intCast(@max(@divTrunc(io_util.nowUsMonotonic(io) - t0, 1000), 0));
    log.info("[hot-cache] peer export: n={d} bytes={d} ({d} ms)\n", .{ in.ids.len, out.len, elapsed_ms });
    transfer_reserved = false;
    return .{ .ok = .{ .bytes = out, .n = in.ids.len, .export_ms = elapsed_ms, .planned_peak = planned_peak } };
}

fn mapDecodeError(err: peer_wire.DecodeError) error{OutOfMemory}!requests.CacheImportRefusal {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.TruncatedEnvelope => .truncated_body,
        error.BadEnvelope, error.BadTensorName, error.BadMediaSpans => .bad_envelope,
        error.UnsupportedEnvelopeVersion => .unknown_version,
        error.BadQuantConfig => .bad_quant_config,
        error.BadTensorDtype => .bad_dtype,
        error.BadTensorShape => .bad_shape,
        error.BadTensorOffsets => .bad_offsets,
        error.BadChecksum => .bad_checksum,
    };
}

fn logRefusal(refusal: requests.CacheImportRefusal, tokens: usize) void {
    log.info("[hot-cache] peer module import refused ({s}, n={d})\n", .{ @tagName(refusal), tokens });
}

/// The refusals `commitModule` would give, asked on the envelope's own byte counts before anything is evicted.
fn budgetRefusal(hc: *const prefix_cache_mod.HotPrefixCache, destination_bytes: u64) ?requests.CacheImportRefusal {
    if (!hc.ram_enabled or hc.max_entries == 0) return .commit_declined;
    if (hc.max_kv_bytes == 0) return null;
    if (destination_bytes > hc.max_kv_bytes) return .commit_declined;
    return null;
}

/// A failed import on an out-of-memory latch is the receiver's memory, not a bad pair of boxes.
fn importArraysRefusal() requests.CacheImportRefusal {
    return if (mlx.latchedErrorIs(mlx.mlxErrorIsMemory)) .no_memory else .import_arrays;
}

/// Whether the import of `env` fits, evicting toward it first (a bundle's tail only asks: its boundary was admitted).
fn admitImport(sch: *Scheduler, cfg: *const ModelConfig, hc: *prefix_cache_mod.HotPrefixCache, env: *const peer_wire.DecodedEnvelope, plan_peak: u64, body_len: usize, tail: bool) !bool {
    const body_bytes: u64 = @intCast(body_len);
    const peak = try std.math.add(u64, try prefill_mod.moduleImportPeak(plan_peak, env.tensors), body_bytes);
    var probe: prefill_mod.ModuleImportProbe = .{ .sch = sch, .cfg = cfg, .peak = peak, .body_bytes = body_bytes };
    if (tail) return prefill_mod.ModuleImportProbe.fits(&probe);
    if (peak > prefillHeadroomNow(cfg, stagedHostBytes(sch) -| body_bytes) +| hc.residentBytes()) return false;
    const report = hc.evictLruToAdmit(@intCast(env.ids.len), &probe, prefill_mod.ModuleImportProbe.fits, false);
    publishHotCacheResidency(sch);
    return report.admitted;
}

/// Commits a `peer_kv` envelope, already checked against this model's layout, pack, settings and quant config.
fn importKv(
    sch: *Scheduler,
    cfg: *const ModelConfig,
    hc: *prefix_cache_mod.HotPrefixCache,
    env: *const peer_wire.DecodedEnvelope,
    body_len: usize,
    stats: *requests.CacheImportStats,
    t_decode: i64,
) !requests.CacheImportOutcome {
    const n = env.ids.len;
    if (hc.kvExportMatch(env.ids, env.has_tools, env.quant_config, cfg.needsSsmEntries(), 1)) |m| if (m.n >= n) {
        logRefusal(.stale, n);
        return .{ .refused = .stale };
    };
    var destination: u64 = 0;
    for (env.tensors) |t| destination = try std.math.add(u64, destination, t.bytes);
    if (budgetRefusal(hc, destination)) |r| {
        logRefusal(r, n);
        return .{ .refused = r };
    }
    if (!try admitImport(sch, cfg, hc, env, 0, body_len, false)) {
        logRefusal(.no_memory, n);
        return .{ .refused = .no_memory };
    }
    const t_admit = io_util.nowUsMonotonic(sch.io);

    var dec = peer_kv.decode(hc.allocator, env, cfg.num_hidden_layers, cfg.needsSsmEntries()) catch |err| {
        const r: requests.CacheImportRefusal = switch (err) {
            error.BadEnvelope => .bad_envelope,
            error.MlxError => importArraysRefusal(),
            else => return err,
        };
        logRefusal(r, n);
        return .{ .refused = r };
    };
    defer dec.cache.deinit();
    const t_import = io_util.nowUsMonotonic(sch.io);

    const committed = hc.commitWithMediaState(&dec.cache, env.ids, env.has_tools, &.{}, env.cache_key, dec.checkpoints, null, null, n, null);
    hc.tagSession(env.ids, env.session);
    publishHotCacheResidency(sch);
    const t_commit = io_util.nowUsMonotonic(sch.io);
    switch (try committed) {
        .ok => |kept| {
            stats.n = kept;
            stats.admit_ms = @intCast(@max(@divTrunc(t_admit - t_decode, 1000), 0));
            stats.import_ms = @intCast(@max(@divTrunc(t_import - t_admit, 1000), 0));
            stats.commit_ms = @intCast(@max(@divTrunc(t_commit - t_import, 1000), 0));
            log.info("[hot-cache] peer kv import: n={d} bytes={d} (decode={d}ms admit={d}ms import={d}ms commit={d}ms)\n", .{
                stats.n, stats.bytes, stats.decode_ms, stats.admit_ms, stats.import_ms, stats.commit_ms,
            });
            return .{ .ok = stats.* };
        },
        else => {
            logRefusal(.commit_declined, n);
            return .{ .refused = .commit_declined };
        },
    }
}

const ImportedBoundary = struct {
    env: peer_wire.DecodedEnvelope,
    commit: prefix_cache_mod.ModuleCommit,
};

const TailImport = struct {
    boundary: *const ImportedBoundary,
    from: usize,

    fn matches(self: TailImport, env: peer_wire.DecodedEnvelope) bool {
        const base = self.boundary.env;
        return env.session == base.session and env.variant == base.variant and env.has_tools == base.has_tools and
            std.meta.eql(env.quant_config, base.quant_config) and env.media.len == 0 and base.media.len == 0 and
            self.from >= base.ids.len and self.from <= base.ids.len + 1 and self.from < env.ids.len and
            std.mem.startsWith(u32, env.ids, base.ids);
    }
};

const ImportMember = union(enum) { single, boundary: *?ImportedBoundary, tail: TailImport };

/// A bundle may add a reply only to the prompt boundary this import committed or claimed.
pub fn importWireModule(
    allocator: std.mem.Allocator,
    io: std.Io,
    sch: *Scheduler,
    lm: *LoadedModel,
    body: []const u8,
) !requests.CacheImportOutcome {
    if (!peer_wire.isBundle(body)) return importEnvelope(allocator, io, sch, lm, body, .single);
    var members: [peer_wire.MAX_BUNDLE_MEMBERS]peer_wire.BundleMember = undefined;
    const list = peer_wire.readBundle(body, &members) catch |err| {
        const refusal = try mapDecodeError(err);
        logRefusal(refusal, 0);
        return .{ .refused = refusal };
    };
    if (list.len == 1) return importEnvelope(allocator, io, sch, lm, list[0].body, .single);
    var boundary: ?ImportedBoundary = null;
    const base = try importEnvelope(allocator, io, sch, lm, list[0].body, .{ .boundary = &boundary });
    const imported = if (boundary) |*b| b else return base;
    defer imported.env.deinit();

    const hc = lm.prefix_cache.?;
    if (!hc.pinPeerBoundary(imported.commit.entry_id)) return base;
    defer {
        hc.unpinPeerBoundary();
        publishHotCacheResidency(sch);
    }

    const tail_from = std.math.cast(usize, list[1].tail_from) orelse return .{ .refused = .bad_envelope };
    const tail: ImportMember = .{ .tail = .{ .boundary = imported, .from = tail_from } };
    const out = importEnvelope(allocator, io, sch, lm, list[1].body, tail) catch |err| {
        log.warn("[hot-cache] optional peer tail import failed: {s}\n", .{@errorName(err)});
        return base;
    };
    return if (out == .ok or out.refused == .bad_envelope) out else base;
}

fn refuseUnsupportedModel() requests.CacheImportOutcome {
    logRefusal(.unsupported_model, 0);
    return .{ .refused = .unsupported_model };
}

fn importEnvelope(
    allocator: std.mem.Allocator,
    io: std.Io,
    sch: *Scheduler,
    lm: *LoadedModel,
    body: []const u8,
    member: ImportMember,
) !requests.CacheImportOutcome {
    const t0 = io_util.nowUsMonotonic(io);
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);

    const xfm = lm.transformer orelse return refuseUnsupportedModel();
    const cfg = lm.config orelse return refuseUnsupportedModel();
    const hc = lm.prefix_cache orelse return refuseUnsupportedModel();
    const kv_owned = engineOwnsCache(cfg, xfm);
    const model_binding = prefix_cache_mod.ModuleBinding.init(xfm);
    if (!kv_owned and model_binding == null) return refuseUnsupportedModel();

    const local_pack_id = switch (pack_identity_mod.status(lm.pack_identity)) {
        .ready => |id| id,
        .pending => {
            logRefusal(.identity_pending, 0);
            return .{ .refused = .identity_pending };
        },
        .unsupported => {
            logRefusal(.transfer_unsupported, 0);
            return .{ .refused = .transfer_unsupported };
        },
    };

    var env = peer_wire.decode(allocator, body) catch |err| {
        const r = try mapDecodeError(err);
        logRefusal(r, 0);
        return .{ .refused = r };
    };
    var boundary_commit: ?prefix_cache_mod.ModuleCommit = null;
    defer if (boundary_commit) |c| {
        member.boundary.* = .{ .env = env, .commit = c };
    } else env.deinit();
    const t_decode = io_util.nowUsMonotonic(io);
    var stats: requests.CacheImportStats = .{
        .n = env.ids.len,
        .bytes = body.len,
        .decode_ms = @intCast(@max(@divTrunc(t_decode - t0, 1000), 0)),
        .admit_ms = 0,
        .import_ms = 0,
        .commit_ms = 0,
    };
    // A KV entry is text only, keys no variant, and never rides a bundle.
    if ((member == .boundary and env.session == 0) or (member == .tail and !member.tail.matches(env)) or
        (kv_owned and (member != .single or env.variant != 0 or env.media.len != 0)))
    {
        logRefusal(.bad_envelope, env.ids.len);
        return .{ .refused = .bad_envelope };
    }

    if (env.layout_key != modelLayoutKey(cfg, xfm)) {
        logRefusal(.layout_key, env.ids.len);
        return .{ .refused = .layout_key };
    }
    if (env.pack_identity != local_pack_id) {
        logRefusal(.pack_identity, env.ids.len);
        return .{ .refused = .pack_identity };
    }
    if (env.settings != modelSettingsKey(lm, cfg, xfm)) {
        logRefusal(.settings, env.ids.len);
        return .{ .refused = .settings };
    }
    const local_quant = cfg.kv_quant_override orelse sch.kv_quant_config;
    if (!std.meta.eql(env.quant_config, local_quant)) {
        logRefusal(.quant_config, env.ids.len);
        return .{ .refused = .quant_config };
    }
    if (kv_owned) return importKv(sch, cfg, hc, &env, body.len, &stats, t_decode);

    var binding = model_binding.?;
    binding.variant = env.variant;

    var restore_ssd_tip_seq: ?u64 = null;
    if (member == .tail) {
        if (hc.exactModuleBoundary(binding, env.ids, env.media, env.has_tools, env.quant_config) != null or
            hc.hasSessionTail(env.session, member.tail.boundary.commit.seq))
        {
            logRefusal(.stale, env.ids.len);
            return .{ .refused = .stale };
        }
    } else if (hc.claimCoveringBoundary(binding, env.ids, env.prefix_key, env.media, env.has_tools, env.quant_config, env.session)) |claim| {
        if (member == .boundary and claim.seq != 0) {
            boundary_commit = claim;
            return .{ .ok = stats };
        }
        if (member == .boundary) {
            if (claim.entry_id != 0) {
                if (hc.sessionTipSeqForEntry(env.session, claim.entry_id)) |tip_seq| {
                    if (!hc.hasSessionTail(env.session, tip_seq)) {
                        boundary_commit = .{ .n = claim.n, .entry_id = claim.entry_id, .seq = tip_seq };
                    }
                }
            } else if (hc.ssdCurrentTipSeq(env.session, binding, env.ids, env.prefix_key, env.media, env.has_tools, env.quant_config)) |tip_seq| {
                if (!hc.hasSessionTail(env.session, tip_seq)) restore_ssd_tip_seq = tip_seq;
            }
        }
        if (restore_ssd_tip_seq == null) {
            if (boundary_commit == null) logRefusal(.stale, env.ids.len);
            return .{ .refused = .stale };
        }
    }

    var plan: plugin_abi.AuxImportPlan = .{};
    if (!plugin_driver.auxImportPlanDetails(binding.xfm, env.plugin_header, &plan).isOk()) {
        logRefusal(.import_plan, env.ids.len);
        return .{ .refused = .import_plan };
    }
    const destination_bytes = if (plan.destination == 0) blk: {
        var bytes: u64 = 0;
        for (env.tensors) |tensor| bytes = try std.math.add(u64, bytes, tensor.bytes);
        break :blk bytes;
    } else plan.destination;
    if (budgetRefusal(hc, destination_bytes)) |r| {
        logRefusal(r, env.ids.len);
        return .{ .refused = r };
    }
    if (!try admitImport(sch, cfg, hc, &env, plan.peak, body.len, member == .tail)) {
        logRefusal(.no_memory, env.ids.len);
        return .{ .refused = .no_memory };
    }
    const t_admit = io_util.nowUsMonotonic(io);

    const wrappers = try allocator.alloc(mlx.mlx_array, env.tensors.len);
    for (wrappers) |*w| w.* = .{ .ctx = null };
    defer {
        for (wrappers) |w| {
            if (w.ctx != null) _ = mlx.mlx_array_free(w);
        }
        allocator.free(wrappers);
    }
    const aux_tensors = try allocator.alloc(plugin_abi.AuxTensor, env.tensors.len);
    defer allocator.free(aux_tensors);

    for (env.tensors, env.descriptors, wrappers, aux_tensors) |t, desc, *w, *aux| {
        var c_shape: [8]c_int = undefined;
        for (t.shape, 0..) |dim, k| c_shape[k] = @intCast(dim);
        const slice = env.payload[@intCast(desc.offset)..@intCast(desc.end)];
        w.* = mlx.mlx_array_new_data(slice.ptr, &c_shape, @intCast(t.shape.len), desc.mlx_dtype);
        if (w.ctx == null) {
            const r = importArraysRefusal();
            logRefusal(r, env.ids.len);
            return .{ .refused = r };
        }
        aux.* = .{ .name = .of(t.name), .array = .{ .ctx = w.ctx } };
    }

    var snapshot: plugin_abi.Handle = null;
    if (!plugin_driver.auxImportArrays(binding.xfm, env.ids, env.plugin_header, aux_tensors, &snapshot).isOk() or
        snapshot == null or
        mlx.errorPending())
    {
        if (snapshot != null) plugin_driver.auxFree(binding.xfm, snapshot);
        const r = importArraysRefusal();
        logRefusal(r, env.ids.len);
        return .{ .refused = r };
    }
    const t_import = io_util.nowUsMonotonic(io);

    var info: plugin_abi.AuxSnapshotInfo = .{};
    if (!plugin_driver.auxDescribe(binding.xfm, snapshot, &info).isOk() or
        info.n != env.ids.len or
        info.prefix_key != env.prefix_key or
        prefix_cache_mod.variantKey(info.prefix_key, binding.variant) != prefix_cache_mod.variantKey(env.prefix_key, binding.variant) or
        !std.mem.eql(u32, info.ids.slice(), env.ids) or
        mlx.errorPending())
    {
        plugin_driver.auxFree(binding.xfm, snapshot);
        logRefusal(.describe_mismatch, env.ids.len);
        return .{ .refused = .describe_mismatch };
    }

    const committed = hc.commitModuleTail(
        binding,
        snapshot,
        env.ids,
        env.prefix_key,
        env.media,
        env.has_tools,
        env.quant_config,
        env.cache_key,
        if (restore_ssd_tip_seq != null) 0 else env.session,
        if (member == .tail) member.tail.from else 0,
        if (member == .tail) member.tail.boundary.commit.seq else 0,
    ) catch |err| {
        if (member != .tail) publishHotCacheResidency(sch);
        return err;
    };
    if (member != .tail) publishHotCacheResidency(sch);
    const t_commit = io_util.nowUsMonotonic(io);

    switch (committed) {
        .ok => |c| {
            if (member == .boundary) {
                if (restore_ssd_tip_seq) |tip_seq| {
                    boundary_commit = .{ .n = c.n, .entry_id = c.entry_id, .seq = tip_seq };
                } else if (c.seq != 0) {
                    boundary_commit = c;
                }
            }
            stats.n = c.n;
            stats.admit_ms = @intCast(@max(@divTrunc(t_admit - t_decode, 1000), 0));
            stats.import_ms = @intCast(@max(@divTrunc(t_import - t_admit, 1000), 0));
            stats.commit_ms = @intCast(@max(@divTrunc(t_commit - t_import, 1000), 0));
            log.info("[hot-cache] peer module import: n={d} bytes={d} (decode={d}ms admit={d}ms import={d}ms commit={d}ms)\n", .{
                stats.n, stats.bytes, stats.decode_ms, stats.admit_ms, stats.import_ms, stats.commit_ms,
            });
            return .{ .ok = stats };
        },
        else => {
            logRefusal(.commit_declined, env.ids.len);
            return .{ .refused = .commit_declined };
        },
    }
}

pub fn runCacheExportRequest(sch: *Scheduler, req: *requests.CacheExportRequest) void {
    if (deadlinePassed(sch.io, req.deadline_ms)) {
        req.done_mu.lockUncancelable(sch.io);
        defer req.done_mu.unlock(sch.io);
        req.outcome = .deadline_passed;
        req.done = true;
        req.done_cond.broadcast(sch.io);
        return;
    }
    const out = exportWireModuleWithBudget(
        req.allocator,
        sch.io,
        sch,
        req.model,
        req.prompt_ids,
        req.has_tools,
        req.kv_quant_override,
        req.variant,
        req.cache_key,
        req.session,
        req.max_bytes,
        req.admit_transfer_budget,
    ) catch |err| {
        log.warn("[hot-cache] peer cache export failed: {s}\n", .{@errorName(err)});
        req.done_mu.lockUncancelable(sch.io);
        defer req.done_mu.unlock(sch.io);
        req.error_name = @errorName(err);
        req.done = true;
        req.done_cond.broadcast(sch.io);
        return;
    };
    req.done_mu.lockUncancelable(sch.io);
    defer req.done_mu.unlock(sch.io);
    req.outcome = out;
    req.done = true;
    req.done_cond.broadcast(sch.io);
}

pub fn runCacheImportRequest(sch: *Scheduler, req: *requests.CacheImportRequest) void {
    if (deadlinePassed(sch.io, req.deadline_ms)) {
        req.done_mu.lockUncancelable(sch.io);
        defer req.done_mu.unlock(sch.io);
        req.outcome = .{ .refused = .deadline_passed };
        req.done = true;
        req.done_cond.broadcast(sch.io);
        return;
    }
    const out = importWireModule(req.allocator, sch.io, sch, req.model, req.body) catch |err| {
        log.warn("[hot-cache] peer cache import failed: {s}\n", .{@errorName(err)});
        req.done_mu.lockUncancelable(sch.io);
        defer req.done_mu.unlock(sch.io);
        req.error_name = @errorName(err);
        req.done = true;
        req.done_cond.broadcast(sch.io);
        return;
    };
    req.done_mu.lockUncancelable(sch.io);
    defer req.done_mu.unlock(sch.io);
    req.outcome = out;
    req.done = true;
    req.done_cond.broadcast(sch.io);
}

fn deadlinePassed(io: std.Io, deadline_ms: ?u64) bool {
    const deadline = deadline_ms orelse return false;
    const now: u64 = @intCast(@max(nowMsMonotonic(io), 0));
    return now > deadline;
}

pub fn exportCache(sch: *Scheduler, req: *requests.CacheExportRequest) !void {
    sch.queue_mu.lockUncancelable(sch.io);
    sch.cache_export_queue.append(sch.allocator, req) catch |err| {
        sch.queue_mu.unlock(sch.io);
        return err;
    };
    sch.queue_cond.broadcast(sch.io);
    sch.queue_mu.unlock(sch.io);

    req.done_mu.lockUncancelable(sch.io);
    defer req.done_mu.unlock(sch.io);
    while (!req.done) {
        req.done_cond.waitUncancelable(sch.io, &req.done_mu);
    }
    if (req.error_name != null) {
        req.error_name = null;
        return error.CacheExportFailed;
    }
}

pub fn importCache(sch: *Scheduler, req: *requests.CacheImportRequest) !void {
    sch.queue_mu.lockUncancelable(sch.io);
    sch.cache_import_queue.append(sch.allocator, req) catch |err| {
        sch.queue_mu.unlock(sch.io);
        return err;
    };
    sch.queue_cond.broadcast(sch.io);
    sch.queue_mu.unlock(sch.io);

    req.done_mu.lockUncancelable(sch.io);
    defer req.done_mu.unlock(sch.io);
    while (!req.done) {
        req.done_cond.waitUncancelable(sch.io, &req.done_mu);
    }
    if (req.error_name != null) {
        req.error_name = null;
        return error.CacheImportFailed;
    }
}

test "peer import budget uses resident size before evicting cache entries" {
    const testing = std.testing;
    var hc = prefix_cache_mod.HotPrefixCache.initWithMem(testing.allocator, 4, 128);
    defer hc.deinit();
    hc.current_kv_bytes = 64;
    const wire_tensors = [_]module_record.Tensor{.{ .name = "state", .dtype = "bf16", .shape = &.{4}, .bytes = 32 }};

    const wire_bytes = wire_tensors[0].bytes;
    try testing.expect(wire_bytes < 128);
    const refusal = budgetRefusal(&hc, 160);

    try testing.expectEqual(@as(?requests.CacheImportRefusal, .commit_declined), refusal);
    try testing.expectEqual(@as(u64, 64), hc.residentBytes());
}

const PeerBundleTest = struct {
    const registry_mod = @import("../../../host/registry/registry.zig");
    const scheduler_mod = @import("../scheduler.zig");
    const memory_ceiling = @import("../../../host/registry/memory_ceiling.zig");

    const Snap = struct {
        ids: []u32,
        key: u64,
    };

    const Fake = struct {
        alloc: std.mem.Allocator,
        tail_peak: u64 = 64,
        import_calls: usize = 0,

        fn get(m: *anyopaque) *Fake {
            return @ptrCast(@alignCast(m));
        }
        fn on(_: *anyopaque) callconv(.c) bool {
            return true;
        }
        fn free(m: *anyopaque, snap: plugin_abi.Handle) callconv(.c) void {
            const s: *Snap = @ptrCast(@alignCast(snap.?));
            const self = get(m);
            self.alloc.free(s.ids);
            self.alloc.destroy(s);
        }
        fn bytes(_: *anyopaque, _: plugin_abi.Handle) callconv(.c) u64 {
            return 40;
        }
        fn describe(_: *anyopaque, snap: plugin_abi.Handle, out: *plugin_abi.AuxSnapshotInfo) callconv(.c) plugin_abi.Verdict {
            const s: *Snap = @ptrCast(@alignCast(snap.?));
            out.* = .{ .n = s.ids.len, .ids = .of(s.ids), .prefix_key = s.key };
            return .ok;
        }
        fn prefixKey(_: *anyopaque, ids: plugin_abi.Span(u32), _: plugin_abi.Array, out: *u64) callconv(.c) plugin_abi.Verdict {
            out.* = keyOf(ids.slice());
            return .ok;
        }
        fn importPlanDetails(m: *anyopaque, header: plugin_abi.Str, out: *plugin_abi.AuxImportPlan) callconv(.c) plugin_abi.Verdict {
            const self = get(m);
            out.* = .{
                .peak = if (std.mem.eql(u8, header.slice(), "tail")) self.tail_peak else 64,
                .destination = 40,
            };
            return .ok;
        }
        fn exportArrays(_: *anyopaque, _: plugin_abi.Handle, out: *plugin_abi.AuxExport) callconv(.c) plugin_abi.Verdict {
            if (out.tensor_cap < 1 or out.names_cap < 1 or out.header_cap < 4)
                return plugin_abi.Verdict.refuse(.unsupported, "short");
            out.names.?[0] = 's';
            @memcpy(out.header.?[0..4], "base");
            const cpu = mlx.weightLoadStream();
            defer _ = mlx.mlx_stream_free(cpu);
            const scalar = mlx.mlx_array_new_float(1.0);
            defer _ = mlx.mlx_array_free(scalar);
            var arr = mlx.mlx_array_new();
            const shape = [_]c_int{1};
            _ = mlx.mlx_full(&arr, &shape, 1, scalar, .float32, cpu);
            out.tensors.?[0] = .{ .name = .of(out.names.?[0..1]), .array = .{ .ctx = arr.ctx } };
            out.tensor_len = 1;
            out.names_len = 1;
            out.header_len = 4;
            return .ok;
        }
        fn importArrays(m: *anyopaque, ids: plugin_abi.Span(u32), _: plugin_abi.Str, _: plugin_abi.Span(plugin_abi.AuxTensor), out: *plugin_abi.Handle) callconv(.c) plugin_abi.Verdict {
            const self = get(m);
            self.import_calls += 1;
            const s = self.alloc.create(Snap) catch return plugin_abi.Verdict.refuse(.failed, "oom");
            s.* = .{
                .ids = self.alloc.dupe(u32, ids.slice()) catch {
                    self.alloc.destroy(s);
                    return plugin_abi.Verdict.refuse(.failed, "oom");
                },
                .key = keyOf(ids.slice()),
            };
            out.* = s;
            return .ok;
        }
    };

    const hooks: plugin_abi.AuxHooks = .{
        .reserve = undefined,
        .commit = undefined,
        .snapshot = undefined,
        .restore_at = undefined,
        .slice = undefined,
        .handoff = undefined,
        .free = &Fake.free,
        .bytes = &Fake.bytes,
        .enabled = &Fake.on,
        .describe = &Fake.describe,
        .prefix_key = &Fake.prefixKey,
        .begin_prompt = undefined,
        .import_plan = undefined,
        .export_arrays = &Fake.exportArrays,
        .import_arrays = &Fake.importArrays,
        .import_plan_details = &Fake.importPlanDetails,
    };
    const cache_hooks: plugin_abi.CacheHooks = .{ .aux = &hooks };
    const weights: plugin_abi.WeightHooks = .{};
    const table: plugin_abi.ModelTable = .{
        .name = .of("peer_bundle_test"),
        .claims = undefined,
        .parse = undefined,
        .free_parsed = undefined,
        .bill = undefined,
        .load = undefined,
        .unload = undefined,
        .forward = undefined,
        .cache = &cache_hooks,
        .weights = &weights,
    };

    fn keyOf(ids: []const u32) u64 {
        var k: u64 = 0;
        for (ids) |id| k +%= id;
        return k;
    }

    fn makeEnvelopeWithKey(
        alloc: std.mem.Allocator,
        lm: *const LoadedModel,
        cfg: *const ModelConfig,
        xfm: *const Transformer,
        pack_id: u64,
        ids: []const u32,
        prefix_key: u64,
        session: u64,
        header: []const u8,
    ) ![]u8 {
        const tensors = [_]module_record.Tensor{.{ .name = "s", .dtype = "F32", .shape = &.{1}, .bytes = 4 }};
        const in: peer_wire.EnvelopeInput = .{
            .layout_key = modelLayoutKey(cfg, xfm),
            .pack_identity = pack_id,
            .settings = modelSettingsKey(lm, cfg, xfm),
            .prefix_key = prefix_key,
            .cache_key = 0,
            .variant = 0,
            .has_tools = false,
            .quant_config = kv_quant.KVQuantConfig.dense,
            .ids = ids,
            .session = session,
            .plugin_header = header,
            .tensors = &tensors,
        };
        const total = try peer_wire.encodedSize(in.ids.len, in.media.len, in.session, in.plugin_header.len, in.tensors);
        const buf = try alloc.alloc(u8, total);
        errdefer alloc.free(buf);
        const cursor = try peer_wire.writeEnvelopePrefix(buf, in);
        @memset(buf[cursor..][0..4], 0);
        peer_wire.stampChecksum(buf);
        return buf;
    }

    fn makeEnvelope(
        alloc: std.mem.Allocator,
        lm: *const LoadedModel,
        cfg: *const ModelConfig,
        xfm: *const Transformer,
        pack_id: u64,
        ids: []const u32,
        session: u64,
        header: []const u8,
    ) ![]u8 {
        return makeEnvelopeWithKey(alloc, lm, cfg, xfm, pack_id, ids, keyOf(ids), session, header);
    }

    fn makeBundle(alloc: std.mem.Allocator, base: []const u8, tail: []const u8, tail_from: usize) ![]u8 {
        const total = peer_wire.bundleSize(&.{ base.len, tail.len });
        const buf = try alloc.alloc(u8, total);
        peer_wire.writeBundle(buf, &.{ .{ .tail_from = 0, .body = base }, .{ .tail_from = tail_from, .body = tail } });
        return buf;
    }

    const Harness = struct {
        fake: Fake,
        bound: plugin_driver.Bound,
        xfm: Transformer,
        cfg: ModelConfig,
        hc: prefix_cache_mod.HotPrefixCache,
        pack_job: pack_identity_mod.Job,
        reg: *registry_mod.ModelRegistry,
        sch: Scheduler,
        lm: *LoadedModel,

        fn init(alloc: std.mem.Allocator, io: std.Io, max_entries: u32) !*Harness {
            const self = try alloc.create(Harness);
            errdefer alloc.destroy(self);
            self.fake = .{ .alloc = alloc };
            self.bound = .{ .table = &table, .model = &self.fake };
            self.xfm = undefined;
            self.xfm.plugin = &self.bound;
            self.xfm.dense_attn_proj = false;
            self.cfg = .{};
            self.hc = prefix_cache_mod.HotPrefixCache.init(alloc, max_entries);
            errdefer self.hc.deinit();
            self.pack_job = .{ .allocator = alloc, .io = io, .path = &.{}, .state = .init(.ready), .id = 0x55AA };
            self.reg = try registry_mod.ModelRegistry.init(alloc, io, null, 1, 0, null);
            errdefer self.reg.deinit();
            self.sch = undefined;
            self.sch.allocator = alloc;
            self.sch.io = io;
            self.sch.registry = self.reg;
            self.sch.kv_quant_config = kv_quant.KVQuantConfig.dense;
            self.sch.hot_prefix_cache = &self.hc;
            self.sch.resident_hot_cache_bytes = .init(0);
            self.sch.reclaimable_hot_cache_bytes = .init(0);
            self.sch.hot_cache_parked_bytes = .init(0);
            self.sch.hot_cache_checked_out_bytes = .init(0);
            self.sch.hot_cache_evicted_billed_bytes = .init(0);
            self.sch.hot_cache_evicted_live_bytes = .init(0);
            self.sch.digest_mu = .init;
            self.sch.hot_cache_digests = &.{};
            self.sch.digest_residency = 0;
            self.sch.metrics = null;
            self.lm = try alloc.create(LoadedModel);
            self.lm.* = undefined;
            self.lm.allocator = alloc;
            self.lm.id = "";
            self.lm.path = "";
            self.lm.pack_identity = &self.pack_job;
            self.lm.config = &self.cfg;
            self.lm.transformer = &self.xfm;
            self.lm.mtp = null;
            self.lm.prefix_cache = &self.hc;
            self.lm.state = .ready;
            return self;
        }

        fn deinit(self: *Harness) void {
            const alloc = self.fake.alloc;
            if (self.sch.hot_cache_digests.len > 0) alloc.free(self.sch.hot_cache_digests);
            self.hc.deinit();
            self.reg.deinit();
            alloc.destroy(self.lm);
            alloc.destroy(self);
        }
    };
};

test "peer import: bundle with env_0.session == 0 refuses as bad_envelope and leaves cache untouched" {
    const testing = std.testing;
    const h = try PeerBundleTest.Harness.init(testing.allocator, testing.io, 1);
    defer h.deinit();

    const binding = prefix_cache_mod.ModuleBinding.init(&h.xfm).?;
    const existing_ids = [_]u32{ 10, 11 };
    var snap: plugin_abi.Handle = null;
    try testing.expect(PeerBundleTest.Fake.importArrays(&h.fake, .of(&existing_ids), .of("base"), .of(&.{}), &snap).isOk());
    try testing.expectEqual(prefix_cache_mod.ModuleCommitStatus.ok, @as(std.meta.Tag(prefix_cache_mod.ModuleCommitStatus), try h.hc.commitModule(
        binding,
        snap,
        &existing_ids,
        PeerBundleTest.keyOf(&existing_ids),
        &.{},
        false,
        kv_quant.KVQuantConfig.dense,
        0,
        99,
    )));

    const b1 = try PeerBundleTest.makeEnvelope(testing.allocator, h.lm, &h.cfg, &h.xfm, h.pack_job.id, &.{ 1, 2, 3, 4 }, 0, "base");
    defer testing.allocator.free(b1);
    const t1 = try PeerBundleTest.makeEnvelope(testing.allocator, h.lm, &h.cfg, &h.xfm, h.pack_job.id, &.{ 1, 2, 3, 4, 5, 6 }, 0, "tail");
    defer testing.allocator.free(t1);
    const wire = try PeerBundleTest.makeBundle(testing.allocator, b1, t1, 5);
    defer testing.allocator.free(wire);

    const out = try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, wire);
    try testing.expectEqual(@as(requests.CacheImportOutcome, .{ .refused = .bad_envelope }), out);
    try testing.expectEqual(@as(usize, 1), h.hc.entries.items.len);
    try testing.expectEqualSlices(u32, &existing_ids, h.hc.entries.items[0].tokens);
}

test "peer import: retrying a bundle whose tail was refused for no_memory imports the missing tail" {
    const testing = std.testing;
    const old_fits = PeerBundleTest.scheduler_mod.prefill_admission_fits;
    defer PeerBundleTest.scheduler_mod.prefill_admission_fits = old_fits;
    PeerBundleTest.scheduler_mod.prefill_admission_fits = null;

    const limits = PeerBundleTest.memory_ceiling.overrides();
    const prev_limits = limits.*;
    defer limits.* = prev_limits;
    limits.* = .{
        .static_ceiling = 1024 * 1024,
        .device_working_set = 1024 * 1024,
        .wired_limit_mb = 0,
        .machine_free = .{ .idle = 1024 * 1024, .request = 1024 * 1024 },
        .mlx = .{ .active = 0, .pool = 0 },
    };

    const h = try PeerBundleTest.Harness.init(testing.allocator, testing.io, 8);
    defer h.deinit();
    h.fake.tail_peak = 64 * 1024 * 1024;

    const b1 = try PeerBundleTest.makeEnvelope(testing.allocator, h.lm, &h.cfg, &h.xfm, h.pack_job.id, &.{ 1, 2, 3, 4 }, 77, "base");
    defer testing.allocator.free(b1);
    const t1 = try PeerBundleTest.makeEnvelope(testing.allocator, h.lm, &h.cfg, &h.xfm, h.pack_job.id, &.{ 1, 2, 3, 4, 5, 6 }, 77, "tail");
    defer testing.allocator.free(t1);
    const wire = try PeerBundleTest.makeBundle(testing.allocator, b1, t1, 5);
    defer testing.allocator.free(wire);

    const first = try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, wire);
    try testing.expect(first == .ok);
    try testing.expectEqual(@as(usize, 4), first.ok.n);
    try testing.expectEqual(@as(usize, 1), h.hc.entries.items.len);
    try testing.expectEqual(@as(?prefix_cache_mod.HotPrefixCache.RamModuleHit, null), h.hc.ramTailOfTip(h.hc.sessionTip(77).?, 77));

    limits.* = .{
        .static_ceiling = 256 * 1024 * 1024,
        .device_working_set = 256 * 1024 * 1024,
        .wired_limit_mb = 0,
        .machine_free = .{ .idle = 256 * 1024 * 1024, .request = 256 * 1024 * 1024 },
        .mlx = .{ .active = 0, .pool = 0 },
    };

    const retry = try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, wire);
    try testing.expect(retry == .ok);
    try testing.expectEqual(@as(usize, 6), retry.ok.n);
    try testing.expectEqual(@as(usize, 2), h.hc.entries.items.len);
    const tail_hit = h.hc.ramTailOfTip(h.hc.sessionTip(77).?, 77) orelse return error.TestExpectedTail;
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 6 }, tail_hit.tokens);

    // Once the session advances past B1, retrying (B1, T1) must be refused as stale.
    const b2 = try PeerBundleTest.makeEnvelope(testing.allocator, h.lm, &h.cfg, &h.xfm, h.pack_job.id, &.{ 1, 2, 3, 4, 5, 8 }, 77, "base");
    defer testing.allocator.free(b2);
    const advance = try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, b2);
    try testing.expect(advance == .ok);
    const stale = try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, wire);
    try testing.expectEqual(@as(requests.CacheImportOutcome, .{ .refused = .stale }), stale);
}

test "peer import: repeated bundle preserves existing tail and skips import even when continuations differ" {
    const testing = std.testing;
    const old_fits = PeerBundleTest.scheduler_mod.prefill_admission_fits;
    defer PeerBundleTest.scheduler_mod.prefill_admission_fits = old_fits;
    PeerBundleTest.scheduler_mod.prefill_admission_fits = null;

    const limits = PeerBundleTest.memory_ceiling.overrides();
    const prev_limits = limits.*;
    defer limits.* = prev_limits;
    limits.* = .{
        .static_ceiling = 256 * 1024 * 1024,
        .device_working_set = 256 * 1024 * 1024,
        .wired_limit_mb = 0,
        .machine_free = .{ .idle = 256 * 1024 * 1024, .request = 256 * 1024 * 1024 },
        .mlx = .{ .active = 0, .pool = 0 },
    };

    const h = try PeerBundleTest.Harness.init(testing.allocator, testing.io, 8);
    defer h.deinit();

    const b1 = try PeerBundleTest.makeEnvelope(testing.allocator, h.lm, &h.cfg, &h.xfm, h.pack_job.id, &.{ 1, 2, 3, 4 }, 77, "base");
    defer testing.allocator.free(b1);
    const t1 = try PeerBundleTest.makeEnvelope(testing.allocator, h.lm, &h.cfg, &h.xfm, h.pack_job.id, &.{ 1, 2, 3, 4, 5, 6 }, 77, "tail");
    defer testing.allocator.free(t1);
    const wire = try PeerBundleTest.makeBundle(testing.allocator, b1, t1, 5);
    defer testing.allocator.free(wire);

    const first = try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, wire);
    try testing.expect(first == .ok);
    try testing.expectEqual(@as(usize, 2), h.fake.import_calls);

    // Identical replay must refuse as stale without reimporting arrays.
    h.fake.import_calls = 0;
    const replay = try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, wire);
    try testing.expectEqual(@as(requests.CacheImportOutcome, .{ .refused = .stale }), replay);
    try testing.expectEqual(@as(usize, 0), h.fake.import_calls);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 6 }, h.hc.ramTailOfTip(h.hc.sessionTip(77).?, 77).?.tokens);

    // Delayed bundle with a different continuation for the same prompt and sequence must also preserve the existing tail.
    const t1_alt = try PeerBundleTest.makeEnvelope(testing.allocator, h.lm, &h.cfg, &h.xfm, h.pack_job.id, &.{ 1, 2, 3, 4, 5, 9 }, 77, "tail");
    defer testing.allocator.free(t1_alt);
    const wire_alt = try PeerBundleTest.makeBundle(testing.allocator, b1, t1_alt, 5);
    defer testing.allocator.free(wire_alt);

    const delayed = try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, wire_alt);
    try testing.expectEqual(@as(requests.CacheImportOutcome, .{ .refused = .stale }), delayed);
    try testing.expectEqual(@as(usize, 0), h.fake.import_calls);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 6 }, h.hc.ramTailOfTip(h.hc.sessionTip(77).?, 77).?.tokens);
}

test "peer import: retrying a partial transfer after current boundary moved to SSD preserves seq and imports tail" {
    const testing = std.testing;
    const kv_disk_cache = @import("ssd/disk_tier.zig");
    const old_fits = PeerBundleTest.scheduler_mod.prefill_admission_fits;
    defer PeerBundleTest.scheduler_mod.prefill_admission_fits = old_fits;
    PeerBundleTest.scheduler_mod.prefill_admission_fits = null;

    const limits = PeerBundleTest.memory_ceiling.overrides();
    const prev_limits = limits.*;
    defer limits.* = prev_limits;
    limits.* = .{
        .static_ceiling = 1024 * 1024,
        .device_working_set = 1024 * 1024,
        .wired_limit_mb = 0,
        .machine_free = .{ .idle = 1024 * 1024, .request = 1024 * 1024 },
        .mlx = .{ .active = 0, .pool = 0 },
    };

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base_dir = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

    const h = try PeerBundleTest.Harness.init(testing.allocator, testing.io, 8);
    defer h.deinit();
    const Ctx = struct {
        fn validate(_: ?*anyopaque, _: []const u8, _: *const module_record.Envelope) bool {
            return true;
        }
        fn neverFits(_: ?*anyopaque) bool {
            return false;
        }
    };
    h.hc.disk = try kv_disk_cache.DiskTier.initWithModule(testing.allocator, testing.io, base_dir, "peer-ssd-retry", 0, 512, .{
        .identity = "peer-ssd-retry",
        .validate = &Ctx.validate,
    });
    h.hc.disk.?.armTestSpace(1024 * kv_disk_cache.DISK_STORE_FLOOR, 2048 * kv_disk_cache.DISK_STORE_FLOOR);
    h.hc.disk.?.enableBackgroundWriter();
    h.hc.module_quiet_ms = 0;
    h.fake.tail_peak = 64 * 1024 * 1024;
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);

    var ids_buf: [515]u32 = undefined;
    for (&ids_buf, 0..) |*id, i| id.* = @intCast(i + 1);
    const b1_ids = ids_buf[0..512];
    const t1_ids = ids_buf[0..514];
    const b2_ids = ids_buf[0..515];

    const b1 = try PeerBundleTest.makeEnvelope(testing.allocator, h.lm, &h.cfg, &h.xfm, h.pack_job.id, b1_ids, 77, "base");
    defer testing.allocator.free(b1);
    const t1 = try PeerBundleTest.makeEnvelope(testing.allocator, h.lm, &h.cfg, &h.xfm, h.pack_job.id, t1_ids, 77, "tail");
    defer testing.allocator.free(t1);
    const wire = try PeerBundleTest.makeBundle(testing.allocator, b1, t1, 513);
    defer testing.allocator.free(wire);

    const first = try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, wire);
    try testing.expect(first == .ok);
    const tip_seq = h.hc.sessionTip(77).?.seq;
    try testing.expect(tip_seq != 0);

    // Flush B1 to SSD and evict it from RAM.
    var calls: usize = 0;
    while (h.hc.disk_dirty and calls < 32) : (calls += 1) {
        _ = h.hc.flushOwedSlice(cpu);
        h.hc.disk.?.drainWriter();
    }
    h.hc.disk.?.pollModuleWrites();
    _ = h.hc.evictLruToAdmit(0, null, &Ctx.neverFits, false);
    try testing.expectEqual(@as(usize, 0), h.hc.entries.items.len);

    limits.* = .{
        .static_ceiling = 256 * 1024 * 1024,
        .device_working_set = 256 * 1024 * 1024,
        .wired_limit_mb = 0,
        .machine_free = .{ .idle = 256 * 1024 * 1024, .request = 256 * 1024 * 1024 },
        .mlx = .{ .active = 0, .pool = 0 },
    };

    const retry = try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, wire);
    try testing.expect(retry == .ok);
    try testing.expectEqual(@as(usize, 514), retry.ok.n);
    try testing.expectEqual(tip_seq, h.hc.sessionTip(77).?.seq);
    const tail_hit = h.hc.ramTailOfTip(h.hc.sessionTip(77).?, 77) orelse return error.TestExpectedTail;
    try testing.expectEqualSlices(u32, t1_ids, tail_hit.tokens);

    // Advance session 77 to B2 on SSD and evict RAM: delayed (B1, T1) must stay stale.
    const b2 = try PeerBundleTest.makeEnvelope(testing.allocator, h.lm, &h.cfg, &h.xfm, h.pack_job.id, b2_ids, 77, "base");
    defer testing.allocator.free(b2);
    try testing.expect((try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, b2)) == .ok);
    const b2_tip = h.hc.sessionTip(77).?;
    calls = 0;
    while (h.hc.disk_dirty and calls < 32) : (calls += 1) {
        _ = h.hc.flushOwedSlice(cpu);
        h.hc.disk.?.drainWriter();
    }
    h.hc.disk.?.pollModuleWrites();
    _ = h.hc.evictLruToAdmit(0, null, &Ctx.neverFits, false);

    const stale = try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, wire);
    try testing.expectEqual(@as(requests.CacheImportOutcome, .{ .refused = .stale }), stale);
    try testing.expectEqual(b2_tip.id, h.hc.sessionTip(77).?.id);
    try testing.expectEqual(b2_tip.seq, h.hc.sessionTip(77).?.seq);
}

test "peer import: two sessions with identical prompt and reply keep both tails across bundle imports" {
    const testing = std.testing;
    const old_fits = PeerBundleTest.scheduler_mod.prefill_admission_fits;
    defer PeerBundleTest.scheduler_mod.prefill_admission_fits = old_fits;
    PeerBundleTest.scheduler_mod.prefill_admission_fits = null;

    const limits = PeerBundleTest.memory_ceiling.overrides();
    const prev_limits = limits.*;
    defer limits.* = prev_limits;
    limits.* = .{
        .static_ceiling = 256 * 1024 * 1024,
        .device_working_set = 256 * 1024 * 1024,
        .wired_limit_mb = 0,
        .machine_free = .{ .idle = 256 * 1024 * 1024, .request = 256 * 1024 * 1024 },
        .mlx = .{ .active = 0, .pool = 0 },
    };

    const h = try PeerBundleTest.Harness.init(testing.allocator, testing.io, 8);
    defer h.deinit();

    const b_77 = try PeerBundleTest.makeEnvelope(testing.allocator, h.lm, &h.cfg, &h.xfm, h.pack_job.id, &.{ 1, 2, 3, 4 }, 77, "base");
    defer testing.allocator.free(b_77);
    const t_77 = try PeerBundleTest.makeEnvelope(testing.allocator, h.lm, &h.cfg, &h.xfm, h.pack_job.id, &.{ 1, 2, 3, 4, 5, 6 }, 77, "tail");
    defer testing.allocator.free(t_77);
    const w_77 = try PeerBundleTest.makeBundle(testing.allocator, b_77, t_77, 5);
    defer testing.allocator.free(w_77);

    const b_78 = try PeerBundleTest.makeEnvelope(testing.allocator, h.lm, &h.cfg, &h.xfm, h.pack_job.id, &.{ 1, 2, 3, 4 }, 78, "base");
    defer testing.allocator.free(b_78);
    const t_78 = try PeerBundleTest.makeEnvelope(testing.allocator, h.lm, &h.cfg, &h.xfm, h.pack_job.id, &.{ 1, 2, 3, 4, 5, 6 }, 78, "tail");
    defer testing.allocator.free(t_78);
    const w_78 = try PeerBundleTest.makeBundle(testing.allocator, b_78, t_78, 5);
    defer testing.allocator.free(w_78);

    try testing.expect((try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, w_77)) == .ok);
    try testing.expect((try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, w_78)) == .ok);

    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 6 }, h.hc.ramTailOfTip(h.hc.sessionTip(77).?, 77).?.tokens);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 6 }, h.hc.ramTailOfTip(h.hc.sessionTip(78).?, 78).?.tokens);
}

test "peer import: SSD retry with identical ids and different plugin prefix_key refuses stale before admission" {
    const testing = std.testing;
    const kv_disk_cache = @import("ssd/disk_tier.zig");
    const old_fits = PeerBundleTest.scheduler_mod.prefill_admission_fits;
    defer PeerBundleTest.scheduler_mod.prefill_admission_fits = old_fits;
    PeerBundleTest.scheduler_mod.prefill_admission_fits = null;

    const limits = PeerBundleTest.memory_ceiling.overrides();
    const prev_limits = limits.*;
    defer limits.* = prev_limits;
    limits.* = .{
        .static_ceiling = 1024 * 1024,
        .device_working_set = 1024 * 1024,
        .wired_limit_mb = 0,
        .machine_free = .{ .idle = 1024 * 1024, .request = 1024 * 1024 },
        .mlx = .{ .active = 0, .pool = 0 },
    };

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base_dir = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];

    const h = try PeerBundleTest.Harness.init(testing.allocator, testing.io, 8);
    defer h.deinit();
    const Ctx = struct {
        fn validate(_: ?*anyopaque, _: []const u8, _: *const module_record.Envelope) bool {
            return true;
        }
        fn neverFits(_: ?*anyopaque) bool {
            return false;
        }
    };
    h.hc.disk = try kv_disk_cache.DiskTier.initWithModule(testing.allocator, testing.io, base_dir, "peer-ssd-key", 0, 512, .{
        .identity = "peer-ssd-key",
        .validate = &Ctx.validate,
    });
    h.hc.disk.?.armTestSpace(1024 * kv_disk_cache.DISK_STORE_FLOOR, 2048 * kv_disk_cache.DISK_STORE_FLOOR);
    h.hc.disk.?.enableBackgroundWriter();
    h.hc.module_quiet_ms = 0;
    h.fake.tail_peak = 64 * 1024 * 1024;
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);

    var ids_buf: [514]u32 = undefined;
    for (&ids_buf, 0..) |*id, i| id.* = @intCast(i + 1);
    const b1_ids = ids_buf[0..512];
    const t1_ids = ids_buf[0..514];

    const b1 = try PeerBundleTest.makeEnvelope(testing.allocator, h.lm, &h.cfg, &h.xfm, h.pack_job.id, b1_ids, 77, "base");
    defer testing.allocator.free(b1);
    const t1 = try PeerBundleTest.makeEnvelope(testing.allocator, h.lm, &h.cfg, &h.xfm, h.pack_job.id, t1_ids, 77, "tail");
    defer testing.allocator.free(t1);
    const wire = try PeerBundleTest.makeBundle(testing.allocator, b1, t1, 513);
    defer testing.allocator.free(wire);

    try testing.expect((try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, wire)) == .ok);
    const tip_before = h.hc.sessionTip(77).?;

    const b1_diff_key = try PeerBundleTest.makeEnvelopeWithKey(
        testing.allocator,
        h.lm,
        &h.cfg,
        &h.xfm,
        h.pack_job.id,
        b1_ids,
        PeerBundleTest.keyOf(b1_ids) ^ 0x1234,
        77,
        "base",
    );
    defer testing.allocator.free(b1_diff_key);
    const wire_diff = try PeerBundleTest.makeBundle(testing.allocator, b1_diff_key, t1, 513);
    defer testing.allocator.free(wire_diff);

    // Mismatched plugin prefix_key must refuse stale before admission while B1 is still in RAM.
    limits.* = .{
        .static_ceiling = 256 * 1024 * 1024,
        .device_working_set = 256 * 1024 * 1024,
        .wired_limit_mb = 0,
        .machine_free = .{ .idle = 256 * 1024 * 1024, .request = 256 * 1024 * 1024 },
        .mlx = .{ .active = 0, .pool = 0 },
    };
    h.fake.import_calls = 0;
    const ram_refused = try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, wire_diff);
    try testing.expectEqual(@as(requests.CacheImportOutcome, .{ .refused = .stale }), ram_refused);
    try testing.expectEqual(@as(usize, 0), h.fake.import_calls);
    try testing.expectEqual(tip_before.id, h.hc.sessionTip(77).?.id);
    try testing.expectEqual(tip_before.seq, h.hc.sessionTip(77).?.seq);
    try testing.expect(!h.hc.hasSessionTail(77, tip_before.seq));

    var calls: usize = 0;
    while (h.hc.disk_dirty and calls < 32) : (calls += 1) {
        _ = h.hc.flushOwedSlice(cpu);
        h.hc.disk.?.drainWriter();
    }
    h.hc.disk.?.pollModuleWrites();
    _ = h.hc.evictLruToAdmit(0, null, &Ctx.neverFits, false);
    try testing.expectEqual(@as(usize, 0), h.hc.entries.items.len);

    h.fake.import_calls = 0;
    const refused = try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, wire_diff);
    try testing.expectEqual(@as(requests.CacheImportOutcome, .{ .refused = .stale }), refused);
    try testing.expectEqual(@as(usize, 0), h.fake.import_calls);
    try testing.expectEqual(tip_before.id, h.hc.sessionTip(77).?.id);
    try testing.expectEqual(tip_before.seq, h.hc.sessionTip(77).?.seq);
    try testing.expect(!h.hc.hasSessionTail(77, tip_before.seq));

    // The matching bundle still restores the SSD tip with its original seq and imports the missing tail.
    const retry = try importWireModule(testing.allocator, testing.io, &h.sch, h.lm, wire);
    try testing.expect(retry == .ok);
    try testing.expectEqual(tip_before.seq, h.hc.sessionTip(77).?.seq);
    try testing.expect(h.hc.hasSessionTail(77, tip_before.seq));
}

test "peer transfer modelLayoutKey: deepseek_v41 is invariant across TP widths and ranks while non-TP fields differ" {
    const testing = std.testing;
    const cache_hooks: plugin_abi.CacheHooks = .{};
    const table: plugin_abi.ModelTable = .{
        .name = .of("deepseek_v41"),
        .claims = undefined,
        .parse = undefined,
        .free_parsed = undefined,
        .bill = undefined,
        .load = undefined,
        .unload = undefined,
        .forward = undefined,
        .cache = &cache_hooks,
        .weights = &.{},
    };
    var bound: plugin_driver.Bound = .{ .table = &table, .model = undefined };
    var xfm: Transformer = undefined;
    xfm.plugin = &bound;

    var base: ModelConfig = .{
        .model_type = "deepseek_v41",
        .num_hidden_layers = 8,
        .hidden_size = 128,
        .num_attention_heads = 4,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .moe_intermediate_size = 256,
        .num_experts = 8,
        .vocab_size = 320,
        .sliding_window = 8,
        .dsv4_o_groups = 4,
    };
    const base_key = modelLayoutKey(&base, &xfm);

    var tp2_r0 = base;
    try tp2_r0.applyShard(.{ .rank = 0, .size = 2 });
    var tp2_r1 = base;
    try tp2_r1.applyShard(.{ .rank = 1, .size = 2 });
    var tp4_r0 = base;
    try tp4_r0.applyShard(.{ .rank = 0, .size = 4 });
    var tp4_r3 = base;
    try tp4_r3.applyShard(.{ .rank = 3, .size = 4 });

    try testing.expectEqual(base_key, modelLayoutKey(&tp2_r0, &xfm));
    try testing.expectEqual(base_key, modelLayoutKey(&tp2_r1, &xfm));
    try testing.expectEqual(base_key, modelLayoutKey(&tp4_r0, &xfm));
    try testing.expectEqual(base_key, modelLayoutKey(&tp4_r3, &xfm));

    var diff_experts = base;
    diff_experts.num_experts += 1;
    try testing.expect(base_key != modelLayoutKey(&diff_experts, &xfm));

    var diff_window = base;
    diff_window.sliding_window += 1;
    try testing.expect(base_key != modelLayoutKey(&diff_window, &xfm));

    var diff_layers = base;
    diff_layers.num_hidden_layers += 1;
    try testing.expect(base_key != modelLayoutKey(&diff_layers, &xfm));
}

test "peer transfer modelLayoutKey: non-DSv4.1 sharded KV models keep TP width and rank in layout_key" {
    const testing = std.testing;
    var xfm: Transformer = undefined;
    xfm.plugin = null;

    const base: ModelConfig = .{
        .model_type = "qwen3",
        .num_hidden_layers = 8,
        .hidden_size = 128,
        .num_attention_heads = 4,
        .num_key_value_heads = 4,
        .head_dim = 64,
        .moe_intermediate_size = 256,
        .num_experts = 8,
        .vocab_size = 320,
        .sliding_window = 0,
        .dsv4_o_groups = 4,
    };
    const tp1_key = modelLayoutKey(&base, &xfm);
    var tp2_r0 = base;
    try tp2_r0.applyShard(.{ .rank = 0, .size = 2 });
    var tp2_r1 = base;
    try tp2_r1.applyShard(.{ .rank = 1, .size = 2 });
    var tp4_r0 = base;
    try tp4_r0.applyShard(.{ .rank = 0, .size = 4 });

    const k2_r0 = modelLayoutKey(&tp2_r0, &xfm);
    const k2_r1 = modelLayoutKey(&tp2_r1, &xfm);
    const k4_r0 = modelLayoutKey(&tp4_r0, &xfm);

    try testing.expect(tp1_key != k2_r0);
    try testing.expect(k2_r0 != k2_r1);
    try testing.expect(k2_r0 != k4_r0);

    const cache_hooks: plugin_abi.CacheHooks = .{};
    const qwen4_table: plugin_abi.ModelTable = .{
        .name = .of("qwen4_exp"),
        .claims = undefined,
        .parse = undefined,
        .free_parsed = undefined,
        .bill = undefined,
        .load = undefined,
        .unload = undefined,
        .forward = undefined,
        .cache = &cache_hooks,
        .weights = &.{},
    };
    var bound: plugin_driver.Bound = .{ .table = &qwen4_table, .model = undefined };
    xfm.plugin = &bound;
    try testing.expect(modelLayoutKey(&base, &xfm) != modelLayoutKey(&tp2_r0, &xfm));
}
