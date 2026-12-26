//! Qwen3.8-Flash-Next (`qwen4_exp`): the family's own forward behind the model table. The plugin's trunk module
//! (`trunk.zig`: hyper-connection streams, the n-gram PLE, QSA sparse attention, GatedDeltaNet + MoE layers, the MTP
//! head) runs `forwardQwen4With` and the batched GDN tick on each slot's caches.

const std = @import("std");
const KVQuantConfig = @import("../../sdk/blocks/attention/kv_quant.zig").KVQuantConfig;
const abi = @import("../../abi/plugin.zig");
const quant_abi = @import("../../abi/quant.zig");
const sdk = @import("../../sdk/root.zig");
const sdk_host = @import("../../sdk/host.zig");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../../sdk/util/log.zig");
const err_name = @import("../../sdk/util/err_name.zig");
const model = @import("../../sdk/config/model.zig");
const device = @import("../../mlx/device.zig");
const engine_cache_ops = @import("../../engines/mlx/kv/cache_ops.zig");
const ForwardCtx = @import("../../engines/mlx/forward_ctx.zig").ForwardCtx;
const CaptureLayers = @import("../../engines/mlx/forward_ctx.zig").CaptureLayers;
const KVCache = @import("../../engines/mlx/kv/cache.zig").KVCache;
const SSMCacheEntry = @import("../../engines/mlx/ssm/entry.zig").SSMCacheEntry;
const ssmFreeSpecCapture = @import("../../engines/mlx/ssm/entry.zig").ssmFreeSpecCapture;
const nextSsmMemberGen = @import("../../engines/mlx/ssm/group.zig").nextSsmMemberGen;
const ssmFreeQsaState = @import("qsa/history.zig").ssmFreeQsaState;
const QsaArmCounts = @import("qsa/arms.zig").QsaArmCounts;
const ple = @import("ple.zig");
const prompt_int8 = @import("w8a8.zig");
const lane_qmm = @import("../../sdk/blocks/qmm/lane_qmm.zig");
const Resident = @import("../../sdk/weights/resident.zig").Resident;
const weights_load = @import("../../sdk/weights/load.zig");
const streamed = @import("../../sdk/weights/streamed.zig");
const glp_stack = @import("../../sdk/weights/glp.zig");
const MAX_BATCH_ROWS = @import("../../engines/mlx/batched/layered.zig").MAX_BATCH_ROWS;
const bill_mod = @import("bill.zig");
const fixture = @import("fixture.zig");
const toModelConfig = @import("model_config.zig").toModelConfig;
const trunk_load = @import("trunk_load.zig");
const lora = @import("../../sdk/weights/lora.zig");
const AttnLora = @import("trunk/linear.zig").AttnLora;
const distributed = @import("../../engines/mlx/cluster/distributed.zig");
const lmHeadMxfp8On = @import("../../sdk/quant/mxfp8.zig").lmHeadMxfp8On;
pub const config = @import("config.zig");

pub const plugin = config.plugin;

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill_mod.bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .forward_settle = &forwardSettle,
    .release_slot = &releaseSlot,
    .meters = &meters,
    .cache = &.{ .layout = &layout },
    .spec = &.{ .trunk_weight = &trunkWeight },
    .weights = &.{ .resident_bytes = &residentBytes },
};

fn trunkWeight(mp: *anyopaque, which: abi.TrunkWeight, out: *quant_abi.Weight) callconv(.c) abi.Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    const t = &m.trunk;
    const w = switch (which) {
        .embed => t.emb_w,
        .head => t.lm_head_w,
    };
    const sc = switch (which) {
        .embed => t.emb_s,
        .head => t.lm_head_s,
    };
    const bi = switch (which) {
        .embed => t.emb_b,
        .head => t.lm_head_b,
    };
    if (sc.ctx != null) {
        const qp = t.quantParamsHinted(w, sc, t.config.hidden_size);
        out.* = .{ .w = .{ .ctx = w.ctx }, .scales = .{ .ctx = sc.ctx }, .biases = .{ .ctx = bi.ctx }, .bits = @intCast(qp.bits), .group_size = qp.group_size };
    } else {
        out.* = .{ .w = .{ .ctx = w.ctx }, .scales = .{ .ctx = null }, .biases = .{ .ctx = null }, .bits = 0, .group_size = 0 };
    }
    return .ok;
}

/// P8 debt (`engines/mlx/plugin/intree.zig`): the engine's context of the serial forward in flight when the MLX
/// engine serves this plugin in-tree; the slot's M-RoPE table rides it.
pub fn engineCtx() *?*const ForwardCtx {
    return EngineCtx.get();
}
pub const EngineCtx = @import("../../sdk/util/shared.zig").SharedThreadLocal(?*const ForwardCtx, "qwen4_engine_ctx", null, @This());

/// Each slot's engine context of the batched forward in flight (`intree.enterBatch`), else empty.
pub fn engineBatch() *[]const *const ForwardCtx {
    return EngineBatch.get();
}
pub const EngineBatch = @import("../../sdk/util/shared.zig").SharedThreadLocal([]const *const ForwardCtx, "qwen4_engine_batch", &.{}, @This());

/// Slot `i`'s cache position in a batched forward. An M-RoPE slot's `Forward.positions` entry carries its delta, so
/// the slot's engine context gives the cache position back and lends its table to `ctx`; the trunk re-adds the delta
/// where it ropes, as on the serial path.
fn batchedCachePos(f: *const abi.Forward, i: usize, ctx: *ForwardCtx) u32 {
    const pos = f.positions.slice()[i];
    const eb = engineBatch().*;
    if (eb.len != f.positions.len) return pos;
    const ec = eb[i];
    if (ec.mrope_pos == null) return pos;
    ctx.mrope_pos = ec.mrope_pos;
    ctx.mrope_total = ec.mrope_total;
    ctx.mrope_delta = ec.mrope_delta;
    return @intCast(@as(i64, pos) - ec.mrope_delta);
}

const Verdict = abi.Verdict;
const Array = mlx.mlx_array;
const Trunk = @import("trunk.zig").Trunk;
const gpa = std.heap.c_allocator;

/// GatedDeltaNet layers keep a recurrent state; every `full_attention_interval`-th layer caches KV at the shell's
/// geometry (QSA reads a sparse subset of it past the indexer budget).
pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    const c = config.of(p);
    const first: u32 = if (span) |s| s.first else 0;
    const n = @min(if (span) |s| s.count else c.num_hidden_layers, cap);
    for (out[0..n], first..) |*l, li| l.* = if (c.isFullLayer(@intCast(li)))
        .{ .kind = .full, .kv_heads = c.num_key_value_heads, .k_dim = c.head_dim, .v_dim = c.head_dim }
    else
        .{ .kind = .linear };
    return n;
}

/// A slot's state when the host's caches are not the engine's: the KV cache, the per-layer recurrent entries (GDN
/// pair, PLE window and history, QSA keys) and the next position. A whole-prompt table ends the slot.
const OwnSlot = struct {
    id: u32,
    cache: KVCache,
    ssm: []SSMCacheEntry,
    pos: u64 = 0,
    release_required: bool = false,

    fn init(id: u32, layers: u32) !OwnSlot {
        var cache = try KVCache.init(gpa, layers);
        errdefer cache.deinit();
        const ssm = try gpa.alloc(SSMCacheEntry, layers);
        const gen = nextSsmMemberGen();
        for (ssm) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false, .member_gen = gen };
        return .{ .id = id, .cache = cache, .ssm = ssm };
    }

    fn deinit(self: *OwnSlot, xfm: *Trunk) void {
        xfm.ssmGroupDrop(self.ssm);
        for (self.ssm) |*e| {
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
            ssmFreeSpecCapture(e);
            ssmFreeQsaState(e);
        }
        gpa.free(self.ssm);
        self.cache.deinit();
    }
};

/// What a slot id carries between forwards: the n-gram PLE work a `defer_host` forward left owed, the QSA arm
/// tally for its meter line, and the engine entries its last forward ran on (a batched group may hold them).
const Rec = struct {
    pending: ?ple.PlePending = null,
    arms: QsaArmCounts = .{},
    ssm: ?[]SSMCacheEntry = null,
};

/// MLX's command-buffer MB split during batched decode: at long contexts each slot's KV cache
/// buffer is 68–268 MB, so MLX's 50 MB device default commits a separate Metal command buffer on
/// every slot's `SliceUpdate`. Lifting to 512 MB via the process-wide `sdk_host.BufferSplit`
/// keeps batched decode slots packed without interfering with other loaded models or non-batched ticks.
pub const command_buffer_mb: i32 = 512;
const BufferSplit = sdk_host.BufferSplit;

pub const Model = struct {
    cfg: model.ModelConfig,
    weights: model.Weights,
    trunk: Trunk,
    /// Routed experts streamed from the pack (`stream_experts` setting); null when resident.
    experts: ?streamed.Streamed = null,
    /// The cache a settle-only context names (it reads no cache).
    scratch: KVCache,
    caps: abi.Caps,
    /// The host's command-buffer split, moved per forward (`BufferSplit`).
    split: BufferSplit = .{},
    /// Heap-allocated per-slot states so pointers collected across batched slots stay valid as the list grows.
    own: std.ArrayList(*OwnSlot) = .empty,
    recs: std.AutoHashMapUnmanaged(u32, Rec) = .empty,
    meter_buf: [192]u8 = undefined,

    fn rec(m: *Model, id: u32) !*Rec {
        const g = try m.recs.getOrPut(gpa, id);
        if (!g.found_existing) g.value_ptr.* = .{};
        return g.value_ptr;
    }

    /// A context for host work on `r`'s owed record alone (no forward reads its cache).
    fn settleCtx(m: *Model, r: *Rec, offset: *usize) ForwardCtx {
        return .{ .cache = &m.scratch, .moe_seq_offset = offset, .ssm_entries = r.ssm, .capture_hidden = null, .vision_embeddings = null, .ple_pending = r.pending };
    }

    fn ownSlot(m: *Model, id: u32, pos: u64) !*OwnSlot {
        for (m.own.items) |o| if (o.id == id) {
            if (o.release_required) return error.ReleaseRequired;
            if (pos == 0) {
                const fresh = try OwnSlot.init(id, m.cfg.num_hidden_layers);
                o.deinit(&m.trunk);
                o.* = fresh;
            } else if (o.pos != pos) return error.PositionDoesNotFollow;
            return o;
        };
        if (pos != 0) return error.PositionDoesNotFollow;
        const o = try gpa.create(OwnSlot);
        errdefer gpa.destroy(o);
        o.* = try OwnSlot.init(id, m.cfg.num_hidden_layers);
        errdefer o.deinit(&m.trunk);
        try m.own.append(gpa, o);
        return o;
    }
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    return loadModel(ctx) catch |e| {
        out.* = switch (e) {
            error.OutOfMemory => Verdict.refuse(.failed, "qwen4_exp: out of memory"),
            error.Qwen4PairStreamedExperts => Verdict.refuse(.unsupported, "qwen4_exp: stream_experts does not run on a Thunderbolt pair or tensor split; turn it off"),
            error.Qwen4OutsideStreamedExperts => Verdict.refuse(.unsupported, "qwen4_exp: stream_experts does not run on an outside expert quant pack; turn it off"),
            error.StreamedExpertScales => Verdict.refuse(.unsupported, "qwen4_exp: stream_experts does not support per-expert projection scales"),
            else => Verdict.named(.failed, @errorName(e)),
        };
        return null;
    };
}

const LoadFlags = struct { lm_head_mxfp8: ?bool = null, mtp: ?bool = null, vision: ?bool = null };

fn parseLoadFlags(settings_json: []const u8) LoadFlags {
    if (settings_json.len == 0) return .{};
    const parsed = std.json.parseFromSlice(LoadFlags, gpa, settings_json, .{ .ignore_unknown_fields = true }) catch return .{};
    defer parsed.deinit();
    return parsed.value;
}

fn kvBitsSetting(settings_json: []const u8) u64 {
    if (settings_json.len == 0) return 16;
    const S = struct { kv_quant: ?std.json.Value = null };
    const parsed = std.json.parseFromSlice(S, gpa, settings_json, .{ .ignore_unknown_fields = true }) catch return 16;
    defer parsed.deinit();
    const kv = KVQuantConfig.fromJsonValue(parsed.value.kv_quant orelse return 16) orelse return 16;
    return if (kv.isQuant()) kv.bits else 16;
}

/// The trunk module keeps the loader's whole map (folds and n-gram shards included): the engine's own when the
/// driver loaded it with this config (`Resident.take`), else read here. The vision tower stays the engine's.
fn loadModel(ctx: *const abi.LoadCtx) !*Model {
    const io = std.Io.Threaded.global_single_threaded.io();
    const m = try gpa.create(Model);
    errdefer gpa.destroy(m);
    m.* = .{ .cfg = undefined, .weights = undefined, .trunk = undefined, .scratch = try KVCache.init(gpa, 0), .caps = ctx.parsed.caps };
    errdefer m.scratch.deinit();
    m.cfg = try toModelConfig(gpa, config.of(ctx.parsed), ctx.model_dir.slice());
    errdefer m.cfg.deinit(gpa);
    const flags = parseLoadFlags(ctx.settings_json.slice());
    if (flags.mtp == false) m.cfg.mtp_override = false;
    const taken = if (ctx.weights) |src| Resident.take(src) else null;
    m.weights = taken orelse try model.loadModelWeights(io, gpa, ctx.model_dir.slice(), &m.cfg, false);
    errdefer m.weights.deinit();
    // The driver's load planned a Thunderbolt pair on the engine's config, and its map holds this Mac's part: the
    // same plan here (the plugin's own load applies it itself).
    const armed = glp_stack.launchFor(ctx.model_dir.slice());
    defer if (armed) |a| glp_stack.releaseVector(a.vector);
    const stream_setting = streamed.Setting.parse(ctx.settings_json.slice());
    var split = ctx.span != null or ctx.tp_size > 1 or ctx.distOps() != null;
    if (taken != null) if (try distributed.planFor(ctx.model_dir.slice(), &m.cfg)) |part| {
        split = true;
        // Each Mac of a pair loads under its own launch: a vector armed here would steer this Mac's part alone.
        if (armed != null) {
            log.err("[glp] qwen4_exp: a GLP vector is not served on a Thunderbolt pair\n", .{});
            return error.GlpOnPair;
        }
        if (stream_setting != null) {
            log.err("[qwen4] stream_experts is not served on a Thunderbolt pair\n", .{});
            return error.Qwen4PairStreamedExperts;
        }
        switch (part) {
            .span => |sp| try m.cfg.applyLayerSpan(sp),
            .shard, .remote => {},
        }
    };
    // A tensor rank's map holds its slice of every expert, on rank 0 and on a worker alike.
    if (taken != null and ctx.tp_size > 1) try m.cfg.applyShard(.{ .rank = ctx.tp_rank, .size = ctx.tp_size });
    model.resolveWeightPrefix(&m.cfg, &m.weights);
    if (stream_setting) |st| if (m.cfg.num_experts > 0) {
        if (ctx.tp_size > 1 or ctx.distOps() != null) {
            log.err("[qwen4] stream_experts is not served on a tensor split\n", .{});
            return error.Qwen4PairStreamedExperts;
        }
        if (config.of(ctx.parsed).expert_quant) return error.Qwen4OutsideStreamedExperts;
        const stream_s: mlx.mlx_stream = if (ctx.stream.ctx != null) .{ .ctx = ctx.stream.ctx } else mlx.gpuStream();
        m.cfg.stream_experts_override = st;
        m.experts = try streamed.Streamed.openPack(gpa, ctx.model_dir.slice(), stream_s, st.slotRows(m.cfg.num_experts), true, ctx.parsed.caps.experts_stream_prefetch);
    };
    errdefer if (m.experts) |*x| x.close();
    const w8a8_wanted = prompt_int8.requested(config.of(ctx.parsed), ctx.settings_json.slice());
    const requested: prompt_int8.Mode = if (m.experts != null) .off else w8a8_wanted;
    m.trunk = try trunk_load.load(io, gpa, &m.cfg, &m.weights, .{
        .head_mxfp8 = lmHeadMxfp8On(flags.lm_head_mxfp8, null, mlx.cudaIntegrated(), true, m.cfg.quant_bits),
        .ctx = ctx,
        .trunk_quant = config.of(ctx.parsed).trunk_quant,
        .expert_quant = config.of(ctx.parsed).expert_quant,
        .kv_bits = kvBitsSetting(ctx.settings_json.slice()),
        .w8a8_extra_bytes = prompt_int8.resident(requested),
        .experts = if (m.experts != null) &m.experts.? else null,
    });
    errdefer m.trunk.deinit();
    if (m.experts != null) {
        // Drop lazy routed-expert handles from `m.weights` so no references stay pinned in memory.
        var drop: std.ArrayList([]const u8) = .empty;
        defer drop.deinit(gpa);
        var it = m.weights.map.keyIterator();
        while (it.next()) |k| if (streamed.expertTensor(k.*)) try drop.append(gpa, k.*);
        for (drop.items) |k| m.weights.remove(k);
        const st = stream_setting.?;
        log.info("[qwen4] stream_experts active: {d}/{d} slot rows/layer ({d} dropped lazy tensors)\n", .{ st.slotRows(m.cfg.num_experts), m.cfg.num_experts, drop.items.len });
    }
    if (requested != .off) {
        m.trunk.w8a8 = prompt_int8.Bank.init(&m.trunk, requested) catch |e| blk: {
            log.warn("[qwen4-w8a8] keeping packed weights: {s}\n", .{@errorName(e)});
            break :blk .{};
        };
        if (m.trunk.w8a8.mode != .off) {
            try lane_qmm.setPrefillMode(@intFromPtr(m), if (requested == .experts) .w8a8_experts else .w8a8);
            log.info("[qwen4-w8a8] lossy prefill armed ({s}, extra_bytes={d})\n", .{ @tagName(requested), m.trunk.w8a8.bytes });
        }
    } else if (m.experts != null and w8a8_wanted != .off) {
        log.info("[qwen4-w8a8] disabled under stream_experts (requested={s})\n", .{@tagName(w8a8_wanted)});
    } else if (@import("../../sdk/blocks/dit/w8a8.zig").w8a8State().qwen4 != .off) {
        log.info("[qwen4-w8a8] declined by model layout, device, settings or memory budget\n", .{});
    }
    m.trunk.prepare();
    if (lora.launchFor(ctx.model_dir.slice()).any()) try attachLora(m, ctx.model_dir.slice(), split);
    m.split = BufferSplit.of(ctx.host, command_buffer_mb);
    if (armed) |a| try m.trunk.armGlp(a);
    return m;
}

/// The launch's `--lora` adapter, served unfused on `lm_head` and the full-attention layers' q/k/v/o
/// (`--lora-module` is refused, as on `qwen3_5`). The refs live on the trunk, so every site that projects
/// through those weights adds the same delta.
fn attachLora(m: *Model, model_dir: []const u8, split: bool) !void {
    var at = (try lora.LaunchAttach.open(model_dir, .qwen4_exp, .bfloat16, m.trunk.s)) orelse return;
    defer at.deinit();
    if (at.ad.file.find("lm_head")) |e| {
        const sh_a = mlx.getShape(e.at);
        const sh_b = mlx.getShape(e.bt);
        if (sh_a[0] != m.cfg.hidden_size or sh_b[1] != m.cfg.vocab_size) {
            log.err("[lora] {s}: lm_head A {any} / B {any} do not fit the projection [{d} -> {d}]\n", .{ model_dir, sh_a, sh_b, m.cfg.hidden_size, m.cfg.vocab_size });
            return error.LoraShape;
        }
        at.taken += 1;
        m.trunk.lm_head_lora = try lora.textRef(e.at, e.bt, null, 0, e.scale, .bfloat16, m.trunk.s);
        at.n += 1;
    }
    try attachAttnLora(m, &at);
    // The other Mac of a pair runs its layers without the adapter; only the head is this Mac's alone.
    if (split and at.taken > @intFromBool(m.trunk.lm_head_lora.at.ctx != null)) {
        log.err("[lora] {s}: an attention adapter is not served on a split model\n", .{model_dir});
        return error.LoraOnPair;
    }
    try at.finish(model_dir);
}

fn attachAttnLora(m: *Model, at: *lora.LaunchAttach) !void {
    const t = &m.trunk;
    const hidden: c_int = @intCast(m.cfg.hidden_size);
    const heads: c_int = @intCast(m.cfg.num_attention_heads * m.cfg.head_dim);
    const kv: c_int = @intCast(m.cfg.num_key_value_heads * m.cfg.head_dim);
    // A gated q_proj carries the output gate beside the queries.
    const q_out = if (m.cfg.attn_output_gate) heads * 2 else heads;
    t.attn_lora = try t.allocator.alloc(AttnLora, t.moe_layers.len);
    @memset(t.attn_lora, .{});
    for (t.moe_layers, t.attn_lora, 0..) |*layer, *l, i| {
        const fa = switch (layer.attn) {
            .full => |*fa| fa,
            .linear => continue,
        };
        inline for (.{ "q", "k", "v", "o" }, .{ hidden, hidden, hidden, heads }, .{ q_out, kv, kv, hidden }) |name, in, out| {
            if (try at.ref(i, "self_attn." ++ name ++ "_proj", in, out, null, 0)) |r| {
                @field(l, name) = r;
                at.n += 1;
            }
        }
        if (fa.qkv.w.ctx == null) continue;
        const parts = [_]?*const lora.Ref{ refOrNull(&l.q), refOrNull(&l.k), refOrNull(&l.v) };
        if (try lora.joinRefs(&parts, fa.qkv.widths[0..3], t.s)) |r| l.qkv = r;
    }
}

fn refOrNull(r: *const lora.Ref) ?*const lora.Ref {
    return if (r.at.ctx != null) r else null;
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (m.trunk.w8a8.mode != .off) lane_qmm.setInt8Prefill(@intFromPtr(m), false);
    m.split.follow(false);
    var it = m.recs.iterator();
    while (it.next()) |e| if (e.value_ptr.pending) |p| ple.releasePlePending(p);
    m.recs.deinit(gpa);
    for (m.own.items) |o| {
        o.deinit(&m.trunk);
        gpa.destroy(o);
    }
    m.own.deinit(gpa);
    m.trunk.deinit();
    if (m.experts) |*x| x.close();
    m.scratch.deinit();
    m.weights.deinit();
    m.cfg.deinit(gpa);
    gpa.destroy(m);
}

/// One slot's caches for this forward: the engine's own (its `cache_ops.Slot`) or the model's.
const SlotCaches = struct { kv: *KVCache, ssm: []SSMCacheEntry, packed_reads: bool = false, own: ?*OwnSlot = null };

fn slotCaches(m: *Model, f: *const abi.Forward, i: usize) !SlotCaches {
    const pos: u64 = if (f.positions.len > i) f.positions.slice()[i] else 0;
    if (f.cache_ops != null and f.cache_ops.?.sdkSlots() and f.caches.len > i) {
        const s: *engine_cache_ops.Slot = @ptrCast(@alignCast(f.caches.slice()[i].?));
        if (s.ssm.len != m.cfg.num_hidden_layers) return error.SlotWithoutSsmEntries;
        return .{ .kv = s.kv, .ssm = s.ssm, .packed_reads = s.packed_reads };
    }
    const id: u32 = if (f.slots.len > i) f.slots.slice()[i] else @intCast(i);
    const o = try m.ownSlot(id, pos);
    return .{ .kv = &o.cache, .ssm = o.ssm, .own = o };
}

fn tokenArray(f: *const abi.Forward, slots: usize) !Array {
    if (f.ids.ctx != null) {
        var a = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&a, .{ .ctx = f.ids.ctx }));
        return a;
    }
    // A tensor split's ranks pass host ids for every chunk, prompt chunks wider than the stack buffer included.
    var stack: [4096]i32 = undefined;
    const t = f.tokens.slice();
    if (t.len != slots * f.rows) return error.TokenCount;
    const buf = if (t.len <= stack.len) stack[0..t.len] else try gpa.alloc(i32, t.len);
    defer if (t.len > stack.len) gpa.free(buf);
    for (t, buf) |id, *b| b.* = @intCast(id);
    return mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ @intCast(slots), @intCast(f.rows) }, 2, .int32);
}

fn batchOps(d: device.Device, positions: []const u32) i32 {
    // Short per-slot attention reads hit the op cap before the byte cap.
    if (!d.nax or d.dies != 2 or positions.len < 32) return 0;
    return if (std.mem.max(u32, positions) < 1024) 250 else 0;
}

pub fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (!abi.declaresMode(m.caps, f.mode)) return Verdict.refuse(.unsupported, "qwen4_exp: forward mode not declared");
    if (f.rows == 0) return Verdict.refuse(.failed, "qwen4_exp: a forward of no rows");
    const slots = @max(f.positions.len, 1);
    if (f.mode != .batched_rows and slots != 1) return Verdict.refuse(.unsupported, "qwen4_exp: one slot's rows at a time outside batched rows");
    if (f.ids.ctx == null) for (f.tokens.slice()) |t| if (t >= m.cfg.vocab_size) return Verdict.refuse(.failed, "qwen4_exp: token id past the vocabulary");
    // A nested trunk can see its caller's engine context. Only the engine's rank-five angles use it.
    const axes = if (f.mrope.ctx != null and (engineCtx().* == null or mlx.mlx_array_ndim(.{ .ctx = f.mrope.ctx }) != 5))
        promptAxes(f) catch |e| return switch (e) {
            error.AxesUnfit => Verdict.refuse(.unsupported, "qwen4_exp: M-RoPE needs the slot's position table"),
            error.AxesNotEvaluated => Verdict.refuse(.unsupported, "qwen4_exp: the M-RoPE position table is not evaluated on the host"),
        }
    else
        null;
    // The armed vector steers only a `+glp` request's forward; the engine's direct trunk calls carry plain rows.
    m.trunk.glp_on = f.steered();
    defer m.trunk.glp_on = false;
    const batched_decode = device.naxAvailable() and f.mode == .batched_rows and f.rows == 1 and slots >= 2;
    m.split.target_ops = if (batched_decode) batchOps(device.device(), f.positions.slice()) else 0;
    m.split.follow(batched_decode);
    const r = if (f.mode == .batched_rows) runBatched(m, f, out) else runOne(m, f, out, axes);
    r catch |e| {
        if (e == error.ReleaseRequired) return Verdict.refuse(.unsupported, "qwen4_exp: release the slot after an axis-table prefill");
        const last = err_name.last();
        const cause = if (e == error.EngineFailed and last.len > 0) last else @errorName(e);
        // The verdict text is static; the cause is only named here.
        log.err("[qwen4_exp] {s} forward failed: {s} (slots={d} rows={d}, mlx latch: {s})\n", .{ @tagName(f.mode), cause, slots, f.rows, mlx.peekErrorName() orelse "none" });
        return switch (e) {
            error.PositionDoesNotFollow => Verdict.refuse(.failed, "qwen4_exp: the position does not follow the slot's state"),
            error.SlotWithoutSsmEntries => Verdict.refuse(.failed, "qwen4_exp: the engine slot carries no recurrent entries"),
            error.StreamedBankTooFewRows => Verdict.named(.failed, @errorName(e)),
            error.EngineFailed => Verdict.named(.failed, cause),
            else => Verdict.refuse(.failed, "qwen4_exp: the forward failed"),
        };
    };
    if (m.trunk.streamed_routed) |routed| return streamed.settleOut(routed, f, out);
    return .ok;
}

/// `logits` `[B, S, V]` as the table returns it: every row, or each slot's last one.
fn shapeLogits(m: *Model, logits: Array, all: bool) !Array {
    const sh = mlx.getShape(logits);
    const s = m.trunk.s;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (all) {
        try mlx.check(mlx.mlx_reshape(&out, logits, &[_]c_int{ sh[0] * sh[1], sh[2] }, 2, s));
        return out;
    }
    var last = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(last);
    try mlx.check(mlx.mlx_slice(&last, logits, &[_]c_int{ 0, sh[1] - 1, 0 }, 3, &[_]c_int{ sh[0], sh[1], sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    try mlx.check(mlx.mlx_reshape(&out, last, &[_]c_int{ sh[0], sh[2] }, 2, s));
    return out;
}

// Pooled QSA keys need positions at block starts, which a chunk's precomputed angles cannot supply.
fn promptAxes(f: *const abi.Forward) error{ AxesUnfit, AxesNotEvaluated }![]const i32 {
    if (f.mode != .prefill or (f.positions.len != 0 and f.positions.slice()[0] != 0)) return error.AxesUnfit;
    if (f.ids.ctx != null) {
        const ids = mlx.getShape(.{ .ctx = f.ids.ctx });
        if (ids.len != 2 or ids[0] != 1 or ids[1] != f.rows) return error.AxesUnfit;
    }
    const a = Array{ .ctx = f.mrope.ctx };
    const shape = mlx.getShape(a);
    if (mlx.mlx_array_dtype(a) != .int32 or shape.len != 2 or shape[0] != 3 or shape[1] != f.rows) return error.AxesUnfit;
    const strides = mlx.arrayStridesIfAvailable(a) orelse return error.AxesNotEvaluated;
    if (strides[0] != f.rows or strides[1] != 1) return error.AxesUnfit;
    const pos = (mlx.mlx_array_data_int32(a) orelse return error.AxesNotEvaluated)[0 .. 3 * @as(usize, f.rows)];
    for (pos) |v| if (v < 0 or v >= f.rows) return error.AxesUnfit;
    return pos;
}

fn runOne(m: *Model, f: *const abi.Forward, out: *abi.ForwardOut, axes: ?[]const i32) !void {
    const sc = try slotCaches(m, f, 0);
    const ids = try tokenArray(f, 1);
    defer _ = mlx.mlx_array_free(ids);
    var offset: usize = @intCast(if (f.positions.len > 0) f.positions.slice()[0] else 0);
    var hidden = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hidden);
    var captured: [64]Array = undefined;
    const cap_ids = f.capture_layers.slice();
    if (cap_ids.len > captured.len) return error.TooManyCaptures;
    for (captured[0..cap_ids.len]) |*c| c.* = mlx.mlx_array_new();
    defer for (captured[0..cap_ids.len]) |c| {
        _ = mlx.mlx_array_free(c);
    };
    var cl: CaptureLayers = .{ .ids = cap_ids, .out = captured[0..cap_ids.len] };
    const r = try m.rec(if (f.slots.len > 0) f.slots.slice()[0] else 0);
    r.ssm = sc.ssm;
    // On the M-RoPE table the slot's position is the engine's own (`Forward.positions` carries its delta past it).
    const ec = if (axes == null) engineCtx().* else null;
    const on_table = if (ec) |e| e.mrope_pos != null else false;
    if (on_table) offset = ec.?.moe_seq_offset.*;
    // A verify leaves each recurrent row's state for the partial-accept rollback; the stream is the head's input.
    var ctx: ForwardCtx = .{
        .cache = sc.kv,
        .moe_seq_offset = &offset,
        .ssm_entries = sc.ssm,
        .capture_hidden = null,
        .capture_hidden_all = if (f.want_hidden and f.logits != .none) &hidden else null,
        .capture_layers = if (cap_ids.len > 0) &cl else null,
        .capture_ssm_seq = f.mode == .verify,
        .vision_embeddings = if (f.media.ctx != null) Array{ .ctx = f.media.ctx } else null,
        .vision_splice_offset = f.media_offset,
        .mrope_pos = if (on_table) ec.?.mrope_pos else null,
        .mrope_total = if (on_table) ec.?.mrope_total else 0,
        .mrope_delta = if (on_table) ec.?.mrope_delta else 0,
        .spec_verify = f.mode == .verify,
        .kv_attn_fused = sc.packed_reads,
        .skip_lm_head = f.logits == .none,
        .ple_defer = f.defer_host and m.experts == null,
        .ple_pending = r.pending,
    };
    defer if (axes != null) m.trunk.markQsaPooledRopeStale();
    if (axes) |pos| {
        if (sc.own) |o| o.release_required = true;
        ctx.mrope_pos = pos;
        ctx.mrope_total = f.rows;
        ctx.mrope_delta = std.mem.max(i32, pos) + 1 - @as(i32, @intCast(f.rows));
    }
    r.pending = null;
    defer {
        r.pending = ctx.ple_pending;
        r.arms.add(ctx.qsa_arms);
    }
    try m.trunk.ssmGroupRelease(&ctx);
    const saved_dflash_bound = m.trunk.config.dflash_bound;
    m.trunk.config.dflash_bound = f.row_exact;
    defer m.trunk.config.dflash_bound = saved_dflash_bound;
    const res = m.trunk.forwardQwen4With(&ctx, ids) catch |e| {
        ple.discardDeferredPle(&m.trunk, &ctx);
        return e;
    };
    defer _ = mlx.mlx_array_free(res);
    if (sc.own) |o| o.pos = offset;
    if (ctx.ple_pending) |p| out.owed = if (p.gpu) .history else .input;
    if (f.logits == .none) {
        // No head: the result is the mixer output, the vector the lm_head reads.
        var h = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&h, res);
        out.hidden = .{ .ctx = h.ctx };
    } else out.logits = .{ .ctx = (try shapeLogits(m, res, f.logits == .all_rows)).ctx };
    if (f.want_hidden and f.logits != .none) {
        var h = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&h, hidden);
        out.hidden = .{ .ctx = h.ctx };
    }
    if (out.captured) |dst| for (captured[0..cap_ids.len], 0..) |c, k| {
        var h = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&h, c);
        dst[k] = .{ .ctx = h.ctx };
    };
}

/// One row per slot at its own position: the batched GDN tick when every slot's recurrent state is live (the
/// engine's gate), else each slot's serial step.
fn runBatched(m: *Model, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    const n = f.positions.len;
    if (n == 0 or n > MAX_BATCH_ROWS) return error.BatchShape;
    if (f.rows > 1) return runBatchedVerify(m, f, out);
    if (f.ids.ctx != null or f.tokens.len != n) return error.BatchShape;
    var caches: [MAX_BATCH_ROWS]SlotCaches = undefined;
    var offsets: [MAX_BATCH_ROWS]usize = undefined;
    var cpos: [MAX_BATCH_ROWS]u32 = undefined;
    var ctxs: [MAX_BATCH_ROWS]ForwardCtx = undefined;
    var ptrs: [MAX_BATCH_ROWS]*ForwardCtx = undefined;
    for (0..n) |i| {
        caches[i] = try slotCaches(m, f, i);
        ctxs[i] = .{ .cache = caches[i].kv, .moe_seq_offset = &offsets[i], .ssm_entries = caches[i].ssm, .capture_hidden = null, .vision_embeddings = null, .kv_attn_fused = caches[i].packed_reads };
        cpos[i] = batchedCachePos(f, i, &ctxs[i]);
        offsets[i] = cpos[i];
        ptrs[i] = &ctxs[i];
    }
    var rows: [MAX_BATCH_ROWS]Array = undefined;
    var made: usize = 0;
    defer for (rows[0..made]) |r| {
        _ = mlx.mlx_array_free(r);
    };
    var hidden: [MAX_BATCH_ROWS]Array = undefined;
    var made_hidden: usize = 0;
    defer for (hidden[0..made_hidden]) |h| {
        _ = mlx.mlx_array_free(h);
    };
    // The legacy tick's PLE gather defers inside it and settles once, before it returns: nothing is left owed.
    if (n > 1 and m.trunk.batchedGdnReady(ptrs[0..n])) {
        var hrows: ?[]Array = null;
        const got = try m.trunk.forwardMoeBatchedDecode(f.tokens.slice(), ptrs[0..n], cpos[0..n], if (f.want_hidden) &hrows else null);
        defer gpa.free(got);
        @memcpy(rows[0..n], got);
        made = n;
        if (hrows) |hr| {
            defer gpa.free(hr);
            @memcpy(hidden[0..n], hr);
            made_hidden = n;
        }
    } else for (0..n) |i| {
        var id: i32 = @intCast(f.tokens.slice()[i]);
        const ids = mlx.mlx_array_new_data(&id, &[_]c_int{ 1, 1 }, 2, .int32);
        defer _ = mlx.mlx_array_free(ids);
        try m.trunk.ssmGroupRelease(ptrs[i]);
        if (f.want_hidden) {
            hidden[i] = mlx.mlx_array_new();
            made_hidden += 1;
            ptrs[i].capture_hidden = &hidden[i];
        }
        rows[i] = try m.trunk.forwardQwen4With(ptrs[i], ids);
        made += 1;
        // Serial batched-decode fallback runs independent per-slot forwards: materialize and settle streamed slots
        // before slot `i + 1` enters `fetch()`.
        if (m.experts != null) {
            const eval_h = if (f.want_hidden) hidden[i] else mlx.mlx_array{ .ctx = null };
            try m.trunk.evalAndSettleStreamed(&.{ rows[i], eval_h });
        }
    }
    for (0..n) |i| {
        if (caches[i].own) |o| o.pos = cpos[i] + 1;
        if (f.slots.len > i) {
            const r = try m.rec(f.slots.slice()[i]);
            r.ssm = caches[i].ssm;
            r.arms.add(ctxs[i].qsa_arms);
        }
    }
    // `shapeLogits` takes its own reference; the stacked `[N, 1, V]` handle is ours to free.
    const cat = try concatRows(m, rows[0..n]);
    defer _ = mlx.mlx_array_free(cat);
    out.logits = .{ .ctx = (try shapeLogits(m, cat, false)).ctx };
    if (made_hidden == n and f.want_hidden) out.hidden = .{ .ctx = (try concatRows(m, hidden[0..n])).ctx };
}

/// Every slot's `[t1, drafts…]` row of `f.ids` `[N, S]` at its own position: the legacy batched verify, each
/// recurrent row's state captured for the slot's own rollback; logits for every row, the stream at every row.
fn runBatchedVerify(m: *Model, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    const n = f.positions.len;
    if (f.ids.ctx == null) return error.BatchShape;
    var caches: [MAX_BATCH_ROWS]SlotCaches = undefined;
    var offsets: [MAX_BATCH_ROWS]usize = undefined;
    var cpos: [MAX_BATCH_ROWS]u32 = undefined;
    var ctxs: [MAX_BATCH_ROWS]ForwardCtx = undefined;
    var ptrs: [MAX_BATCH_ROWS]*ForwardCtx = undefined;
    for (0..n) |i| {
        caches[i] = try slotCaches(m, f, i);
        ctxs[i] = .{ .cache = caches[i].kv, .moe_seq_offset = &offsets[i], .ssm_entries = caches[i].ssm, .capture_hidden = null, .vision_embeddings = null, .kv_attn_fused = caches[i].packed_reads };
        cpos[i] = batchedCachePos(f, i, &ctxs[i]);
        offsets[i] = cpos[i];
        ptrs[i] = &ctxs[i];
    }
    var last = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(last);
    var all = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(all);
    const logits = try m.trunk.forwardMoeBatchedVerify(.{ .ctx = f.ids.ctx }, ptrs[0..n], cpos[0..n], &last, &all);
    defer _ = mlx.mlx_array_free(logits);
    for (0..n) |i| {
        if (caches[i].own) |o| o.pos = cpos[i] + f.rows;
        if (f.slots.len > i) {
            const r = try m.rec(f.slots.slice()[i]);
            r.ssm = caches[i].ssm;
            r.arms.add(ctxs[i].qsa_arms);
        }
    }
    out.logits = .{ .ctx = (try shapeLogits(m, logits, true)).ctx };
    out.hidden = .{ .ctx = all.ctx };
}

/// `xs` stacked on the batch axis (a new array).
fn concatRows(m: *Model, xs: []const Array) !Array {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (xs) |x| _ = mlx.mlx_vector_array_append_value(vec, x);
    var cat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cat);
    try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 0, m.trunk.s));
    return cat;
}

/// Settles what `slots` were left owed: the n-gram rows of a deferred leaf (`input`) or the history of the GPU
/// arm (`history`), from the device or the engine's `tokens`; `.discard` drops it and the spec slot it claimed.
fn forwardSettle(mp: *anyopaque, slots: abi.Span(u32), how: abi.Settle, tokens: *const abi.Span(u32)) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    settleSlots(m, slots.slice(), how, tokens.slice()) catch |e| return Verdict.named(.failed, @errorName(e));
    return .ok;
}

fn settleSlots(m: *Model, ids: []const u32, how: abi.Settle, tokens: []const u32) !void {
    if (ids.len > MAX_BATCH_ROWS) return error.PleGroupTooWide;
    var offs: [MAX_BATCH_ROWS]usize = @splat(0);
    var ctxs: [MAX_BATCH_ROWS]ForwardCtx = undefined;
    var ptrs: [MAX_BATCH_ROWS]*ForwardCtx = undefined;
    var recs: [MAX_BATCH_ROWS]*Rec = undefined;
    var n: usize = 0;
    for (ids) |id| {
        const r = m.recs.getPtr(id) orelse continue;
        if (r.pending == null) continue;
        recs[n] = r;
        ctxs[n] = m.settleCtx(r, &offs[n]);
        ptrs[n] = &ctxs[n];
        r.pending = null;
        n += 1;
    }
    if (n == 0) return;
    // A failed settle leaves nothing owed behind it: the engine discards the forward.
    defer for (ctxs[0..n]) |*c| if (c.ple_pending) |p| ple.releasePlePending(p);
    switch (how) {
        .discard => for (ctxs[0..n]) |*c| ple.discardDeferredPle(&m.trunk, c),
        .flush => if (tokens.len > 0) {
            if (n != 1) return error.PleSettleWidth;
            try ple.settleDeferredPle(&m.trunk, &ctxs[0], tokens);
        } else if (n == 1) try ple.flushDeferredPle(&m.trunk, &ctxs[0]) else try ple.flushDeferredPleGroup(&m.trunk, ptrs[0..n]),
    }
}

/// The slot id is gone: what it was owed dies with it, a batched group lets its entries go, and its own state
/// (another host's) is freed.
fn releaseSlot(mp: *anyopaque, slot: u32) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (m.recs.fetchRemove(slot)) |kv| {
        var r = kv.value;
        var off: usize = 0;
        var c = m.settleCtx(&r, &off);
        ple.discardDeferredPle(&m.trunk, &c);
        if (r.ssm) |entries| m.trunk.ssmGroupDrop(entries);
    }
    m.trunk.markQsaPooledRopeStale();
    for (m.own.items, 0..) |o, i| if (o.id == slot) {
        o.deinit(&m.trunk);
        gpa.destroy(o);
        _ = m.own.swapRemove(i);
        break;
    };
}

/// The slot's `[qsa-arms]` line (the legacy request summary's), its tally reset.
fn meters(mp: *anyopaque, slot: u32, out: *abi.Str) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    out.* = .{};
    const r = m.recs.getPtr(slot) orelse return;
    const c = r.arms.take() orelse return;
    const arm = c.majority() orelse return;
    const line = std.fmt.bufPrint(&m.meter_buf, "[qsa-arms] qsa={s} calls={d} mask={d} decode={d} verify={d} prefill={d}\n", .{ @tagName(arm), c.total(), c.mask, c.decode, c.verify, c.prefill }) catch return;
    out.* = abi.Str.of(line);
}

/// An n-gram table embedded in the shards is read from disk per lookup, never resident; the launch's GLP vector is
/// resident.
fn residentBytes(p: *const abi.Parsed, model_dir: abi.Str, settings: abi.Str, shards: u64, out: *u64) callconv(.c) Verdict {
    const c = config.of(p);
    const streaming = streamed.Setting.parse(settings.slice()) != null;
    const io = std.Io.Threaded.global_single_threaded.io();
    const flags = parseLoadFlags(settings.slice());
    const mtp_bytes: u64 = if (!c.modelopt and flags.mtp == false)
        weights_load.mtpWeightBytes(io, gpa, model_dir.slice())
    else
        0;
    const vision_bytes: u64 = if (flags.vision == false)
        weights_load.visionWeightBytes(io, gpa, model_dir.slice())
    else
        0;
    var ngram_bytes: u64 = 0;
    if (c.embedded_ngram) {
        var mc = toModelConfig(gpa, c, null) catch |e| return Verdict.named(.failed, @errorName(e));
        defer mc.deinit(gpa);
        const spec = model.qwen4EmbeddedSpec(&mc) catch |e| return Verdict.named(.failed, @errorName(e));
        if (tryInspectEmbedded(model_dir.slice(), spec)) |bytes| {
            ngram_bytes = bytes;
        } else |e| return Verdict.named(.failed, @errorName(e));
    }
    const skip_bytes = ngram_bytes +| mtp_bytes +| vision_bytes;
    if (skip_bytes > shards) return Verdict.named(.failed, if (ngram_bytes > 0) "InvalidEmbeddedNgramTable" else if (mtp_bytes > 0) "InvalidMtpPayload" else "InvalidVisionPayload");
    out.* = (shards - skip_bytes) +| if (streaming) @as(u64, 0) else prompt_int8.resident(prompt_int8.requested(c, settings.slice()));
    if (glp_stack.launchFor(model_dir.slice())) |armed| {
        defer glp_stack.releaseVector(armed.vector);
        out.* +|= @import("glp.zig").residentBytes(armed);
    }
    return .ok;
}

fn tryInspectEmbedded(model_dir: []const u8, spec: anytype) !u64 {
    const info = (try @import("qwen4_exp.zig").inspectEmbedded(model_dir, spec)) orelse return 0;
    return info.payload_bytes;
}

/// The tiny pack the conformance suite runs: four layers (GDN and QSA attention), the PLE, bf16 weights.
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    // MLX's CPU backend gathers a dense expert in f32 only.
    return .{ .files = try fixture.files(a, 7, if (mlx.noGpuBackend()) .q4 else .bf16) };
}

// ── tests ──

test "qwen4_exp resident bill: an embedded n-gram table's payload is not resident" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try @import("ple_table.zig").writeFixture(&td, .valid);
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try td.dir.realPath(io, &path)];
    var c: config.Config = .{ .vocab_size = 1, .ngram_size = 3, .heads_per_ngram = 1, .ngram_vocab_base = 2, .ngram_vocab_divisor = 6, .ple_embed_dim = 64, .split_ngram_parts = 3, .ple_layer_idx = 1, .embedded_ngram = true };
    var out: u64 = 0;
    try std.testing.expect(residentBytes(&.{ .private = &c }, .of(dir), .{}, 1000, &out).isOk());
    try std.testing.expectEqual(@as(u64, 1000 - 120), out);
    try std.testing.expect(!residentBytes(&.{ .private = &c }, .of(dir), .{}, 100, &out).isOk());
    c.embedded_ngram = false;
    try std.testing.expect(residentBytes(&.{ .private = &c }, .of(dir), .{}, 1000, &out).isOk());
    try std.testing.expectEqual(@as(u64, 1000), out);
}

test "qwen4_exp resident bill subtracts embedded MTP payload only for non-ModelOpt when mtp is false" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = std.testing.tmpDir(.{ .iterate = true });
    defer td.cleanup();
    try @import("ple_table.zig").writeFixture(&td, .valid);
    const prev_idx = try td.dir.readFileAlloc(io, "model.safetensors.index.json", std.testing.allocator, .limited(64 << 10));
    defer std.testing.allocator.free(prev_idx);
    const merged_idx = try std.fmt.allocPrint(std.testing.allocator, "{s},\"language_model.model.mtp.fc_hidden.weight\":\"model.safetensors\",\"vision_tower.ln_pre.weight\":\"model.safetensors\"}}}}", .{prev_idx[0 .. prev_idx.len - 2]});
    defer std.testing.allocator.free(merged_idx);
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = merged_idx });
    const header = "{\"model.embed_tokens.weight\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"language_model.model.mtp.fc_hidden.weight\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[4,12]},\"vision_tower.ln_pre.weight\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[12,16]}}";
    var shard_buf: [8 + header.len + 16]u8 = @splat(0);
    std.mem.writeInt(u64, shard_buf[0..8], header.len, .little);
    @memcpy(shard_buf[8..][0..header.len], header);
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &shard_buf });
    var path: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path[0..try td.dir.realPath(io, &path)];
    var c: config.Config = .{};
    var out: u64 = 0;
    for ([_]abi.Str{ .{}, .of("{\"mtp\":true}"), .of("{\"vision\":true}") }) |s| {
        try std.testing.expect(residentBytes(&.{ .private = &c }, .of(dir), s, 1000, &out).isOk());
        try std.testing.expectEqual(@as(u64, 1000), out);
    }
    try std.testing.expect(residentBytes(&.{ .private = &c }, .of(dir), .of("{\"vision\":false}"), 1000, &out).isOk());
    try std.testing.expectEqual(@as(u64, 1000 - 4), out);
    try std.testing.expect(residentBytes(&.{ .private = &c }, .of(dir), .of("{\"mtp\":false}"), 1000, &out).isOk());
    try std.testing.expectEqual(@as(u64, 1000 - 8), out);
    try std.testing.expect(residentBytes(&.{ .private = &c }, .of(dir), .of("{\"mtp\":false,\"vision\":false}"), 1000, &out).isOk());
    try std.testing.expectEqual(@as(u64, 1000 - 8 - 4), out);
    // ModelOpt packs can reload MTP expert banks independently, so do not subtract MTP (vision stays excluded when off).
    c.modelopt = true;
    try std.testing.expect(residentBytes(&.{ .private = &c }, .of(dir), .of("{\"mtp\":false,\"vision\":false}"), 1000, &out).isOk());
    try std.testing.expectEqual(@as(u64, 1000 - 4), out);
    // Combined embedded n-gram (120) + MTP (8) + vision (4) validates against shards before subtracting.
    c = .{ .vocab_size = 1, .ngram_size = 3, .heads_per_ngram = 1, .ngram_vocab_base = 2, .ngram_vocab_divisor = 6, .ple_embed_dim = 64, .split_ngram_parts = 3, .ple_layer_idx = 1, .embedded_ngram = true };
    try std.testing.expect(residentBytes(&.{ .private = &c }, .of(dir), .of("{\"mtp\":false,\"vision\":false}"), 1000, &out).isOk());
    try std.testing.expectEqual(@as(u64, 1000 - 120 - 8 - 4), out);
    try std.testing.expect(!residentBytes(&.{ .private = &c }, .of(dir), .of("{\"mtp\":false,\"vision\":false}"), 130, &out).isOk());
}

test "qwen4_exp tokenArray: a tensor rank's host ids for a prompt chunk wider than 4096 rows are one [1, n] array" {
    var toks: [5119]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i);
    const f: abi.Forward = .{ .mode = .prefill, .rows = toks.len, .tokens = .of(&toks) };
    const ids = try tokenArray(&f, 1);
    defer _ = mlx.mlx_array_free(ids);
    try std.testing.expectEqualSlices(c_int, &.{ 1, toks.len }, mlx.getShape(ids));
    try mlx.check(mlx.mlx_array_eval(ids));
    const got = (mlx.mlx_array_data_int32(ids) orelse return error.TestUnexpectedResult)[0..toks.len];
    for (got, 0..) |id, i| try std.testing.expectEqual(@as(i32, @intCast(i)), id);
}

test {
    _ = config;
    _ = bill_mod;
    _ = fixture;
    _ = @import("model_config.zig");
    _ = @import("proof_test.zig");
    _ = @import("contract.zig");
    _ = @import("served_test.zig");
    _ = @import("glp.zig");
    _ = @import("oracle_test.zig");
    _ = @import("cost_profile.zig");
    _ = @import("trunk.zig");
    _ = @import("outside.zig");
    _ = trunk_load;
}

test "qwen4_exp batched forward: an M-RoPE slot runs at its cache position, its delta left to the rope" {
    var cache_pos: [2]usize = .{ 5000, 900 };
    const rope_table = [_]i32{ 0, 1, 2 };
    var img: ForwardCtx = .{ .cache = undefined, .moe_seq_offset = &cache_pos[0], .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null, .mrope_pos = &rope_table, .mrope_total = 4200, .mrope_delta = -1200 };
    var txt: ForwardCtx = .{ .cache = undefined, .moe_seq_offset = &cache_pos[1], .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    const engine = [_]*const ForwardCtx{ &img, &txt };
    const positions = [_]u32{ 3800, 900 };
    const f: abi.Forward = .{ .mode = .batched_rows, .rows = 1, .tokens = .{}, .positions = .of(&positions) };
    var a: ForwardCtx = .{ .cache = undefined, .moe_seq_offset = undefined, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    var b = a;

    engineBatch().* = &engine;
    defer engineBatch().* = &.{};
    try std.testing.expectEqual(@as(u32, 5000), batchedCachePos(&f, 0, &a));
    try std.testing.expectEqual(@as(i32, -1200), a.mrope_delta);
    try std.testing.expectEqual(@as(usize, 4200), a.mrope_total);
    try std.testing.expect(a.mrope_pos != null);
    try std.testing.expectEqual(@as(u32, 900), batchedCachePos(&f, 1, &b));
    try std.testing.expect(b.mrope_pos == null);

    // Outside the in-tree driver the positions stand as given.
    engineBatch().* = &.{};
    var c: ForwardCtx = .{ .cache = undefined, .moe_seq_offset = undefined, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    try std.testing.expectEqual(@as(u32, 3800), batchedCachePos(&f, 0, &c));
}

test "qwen4_exp trunk_weight: a head quantized away from the model default resolves its own bits and group" {
    const hidden: c_int = 256;
    const vocab: c_int = 8;
    var codes: [8 * 64]u32 = @splat(0);
    var sc: [8 * 2]f32 = @splat(1);
    const w = mlx.mlx_array_new_data(&codes, &[_]c_int{ vocab, @divExact(hidden, 4) }, 2, .uint32);
    defer _ = mlx.mlx_array_free(w);
    const s = mlx.mlx_array_new_data(&sc, &[_]c_int{ vocab, @divExact(hidden, 128) }, 2, .float32);
    defer _ = mlx.mlx_array_free(s);

    var m: Model = undefined;
    m.trunk.bits_cache = .{};
    m.trunk.config = std.mem.zeroes(@TypeOf(m.trunk.config));
    m.trunk.config.quant_mode = .affine;
    m.trunk.config.quant_bits = 8;
    m.trunk.config.quant_group_size = 64;
    m.trunk.config.hidden_size = hidden;
    m.trunk.lm_head_w = w;
    m.trunk.lm_head_s = s;
    m.trunk.lm_head_b = .{ .ctx = null };

    var out: quant_abi.Weight = .{};
    try std.testing.expect(trunkWeight(&m, .head, &out).isOk());
    try std.testing.expectEqual(@as(u8, 8), out.bits);
    try std.testing.expectEqual(@as(u32, 128), out.group_size);
    const later = m.trunk.quantParamsHinted(w, s, hidden);
    try std.testing.expectEqual(@as(u32, 8), later.bits);
    try std.testing.expectEqual(@as(u32, 128), later.group_size);
}

test "qwen4_exp BufferSplit: lifts MB limit on batched decode, restores on non-batched and unload, never lowers higher host limit" {
    const fake_host = @import("../../sdk/testing/fake_host.zig");
    const State = struct {
        var cur_mb: i32 = 50;
        var calls: usize = 0;
        fn set(_: ?*anyopaque, _: i32, mb: i32, prev_ops: *i32, prev_mb: *i32) callconv(.c) Verdict {
            calls += 1;
            prev_ops.* = 50;
            prev_mb.* = cur_mb;
            if (mb > 0) cur_mb = mb;
            return .ok;
        }
    };

    var fh: fake_host.FakeHost = undefined;
    fh.init(.{});
    fh.gpu_table.command_buffer_limits = State.set;

    // Default 50 MB host: lifts to 512 MB on batched decode, no-ops on repeat, restores to 50 MB on prefill/unload.
    State.cur_mb = 50;
    State.calls = 0;
    defer BufferSplit.resetForTest();
    BufferSplit.resetForTest();
    var sp = BufferSplit.of(fh.host(), command_buffer_mb);
    try std.testing.expectEqual(@as(usize, 0), State.calls);

    sp.follow(true);
    try std.testing.expectEqual(command_buffer_mb, State.cur_mb);
    try std.testing.expectEqual(@as(usize, 2), State.calls);

    // Steady-state consecutive batched decode ticks do not re-call the host.
    sp.follow(true);
    try std.testing.expectEqual(@as(usize, 2), State.calls);

    // Non-batched forward or unload restores the host's previous MB limit.
    sp.follow(false);
    try std.testing.expectEqual(@as(i32, 50), State.cur_mb);
    try std.testing.expectEqual(@as(usize, 3), State.calls);

    // Higher host/user MB setting (e.g. 1024 MB) is never lowered.
    State.cur_mb = 1024;
    State.calls = 0;
    BufferSplit.resetForTest();
    var sp_hi = BufferSplit.of(fh.host(), command_buffer_mb);
    sp_hi.follow(true);
    try std.testing.expectEqual(@as(i32, 1024), State.cur_mb);
    try std.testing.expectEqual(@as(usize, 1), State.calls);
    sp_hi.follow(false);
    try std.testing.expectEqual(@as(i32, 1024), State.cur_mb);

    // Null host handle is a clean no-op.
    var sp_null = BufferSplit.of(null, command_buffer_mb);
    sp_null.follow(true);
    sp_null.follow(false);
    try std.testing.expect(sp_null.gpu == null);
}

test "qwen4_exp BufferSplit: only wide short-context batches on dual-die NAX raise the op limit" {
    const ultra = device.Device{ .nax = true, .dies = 2 };
    var positions: [64]u32 = @splat(127);
    try std.testing.expectEqual(@as(i32, 0), batchOps(ultra, positions[0..31]));
    try std.testing.expectEqual(@as(i32, 250), batchOps(ultra, positions[0..32]));
    try std.testing.expectEqual(@as(i32, 0), batchOps(.{ .nax = true }, &positions));
    try std.testing.expectEqual(@as(i32, 0), batchOps(.{ .dies = 2 }, &positions));
    positions[63] = 1024;
    try std.testing.expectEqual(@as(i32, 0), batchOps(ultra, &positions));
}

test "qwen4 W8A8 retains packed weights and honors accelerator refusal in the resident bill" {
    const t = std.testing;
    const w8 = @import("../../sdk/blocks/dit/w8a8.zig");
    const old = w8.w8a8State().qwen4;
    const nax = w8.nax_override;
    defer {
        w8.w8a8State().qwen4 = old;
        w8.nax_override = nax;
    }
    var c = config.Config{
        .num_hidden_layers = 40,
        .hidden_size = 2048,
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .quant_bits = 4,
        .full_attention_interval = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
    };
    const p: abi.Parsed = .{ .private = &c };
    var bytes: u64 = 0;
    w8.nax_override = true;
    w8.w8a8State().qwen4 = .off;
    for ([_][]const u8{ "{\"qwen4_w8a8\":\"linears\"}", "{\"qwen4_w8a8\":\"experts\"}" }, [_]u64{ 1_407_754_240, 33_745_838_080 }) |settings, extra| {
        try t.expect(residentBytes(&p, .{}, .of(settings), 137, &bytes).isOk());
        try t.expectEqual(137 + extra, bytes);
    }
    for ([_]w8.Qwen4Mode{ .off, .linears, .experts }, [_]u64{ 0, 1_407_754_240, 33_745_838_080 }) |mode, extra| {
        w8.w8a8State().qwen4 = mode;
        try t.expect(residentBytes(&p, .{}, .{}, 137, &bytes).isOk());
        try t.expectEqual(137 + extra, bytes);
    }
    for ([_][]const u8{ "{\"accel\":false}", "{\"int8_prefill\":false}", "{\"qwen4_w8a8\":\"off\"}", "{\"qwen4_w8a8\":\"experts\",\"accel\":false}", "{\"qwen4_w8a8\":\"experts\",\"int8_prefill\":false}" }) |settings| {
        try t.expect(residentBytes(&p, .{}, .of(settings), 137, &bytes).isOk());
        try t.expectEqual(137, bytes);
    }
    w8.nax_override = false;
    try t.expect(residentBytes(&p, .{}, .{}, 137, &bytes).isOk());
    try t.expectEqual(137, bytes);
    w8.nax_override = true;
    c.hidden_size = 2560;
    try t.expect(residentBytes(&p, .{}, .{}, 137, &bytes).isOk());
    try t.expectEqual(137, bytes);
}

test "qwen4 kvBitsSetting: parses active kv_quant wire names" {
    // Bar: wire names "4" and "8" select quantized bit widths; "off", absent, or invalid fall back to 16.
    const t = std.testing;
    try t.expectEqual(@as(u64, 16), kvBitsSetting(""));
    try t.expectEqual(@as(u64, 16), kvBitsSetting("{}"));
    try t.expectEqual(@as(u64, 16), kvBitsSetting("{\"kv_quant\":\"off\"}"));
    try t.expectEqual(@as(u64, 8), kvBitsSetting("{\"kv_quant\":\"8\"}"));
    try t.expectEqual(@as(u64, 4), kvBitsSetting("{\"kv_quant\":\"4\"}"));
    try t.expectEqual(@as(u64, 16), kvBitsSetting("{\"kv_quant\":\"bogus\"}"));
}
