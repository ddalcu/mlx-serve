//! The one price of a request on a model whose plugin sets `BillFlags.prices_request`: the engine's counts (KV rows,
//! ring rows, checkpoint positions, copies) times the plugin's byte rates (`abi.Bill`), plus the plugin's working sets
//! and the engine's own terms (runtime floor, its drafter, the 5/4 margin), in three classes the reserve
//! (`reserve.zig`) counts by a slot's phase. Every caller builds its inputs through `priceInputs`. Pure: it keeps no
//! state, reads no live memory and reads nothing of the shell's `model_type`.

const std = @import("std");
const abi = @import("../../../abi/plugin.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const KVCache = @import("../../../sdk/kv/cache.zig").KVCache;
const KVQuantConfig = @import("../../../sdk/blocks/attention/kv_quant.zig").KVQuantConfig;
const sdk_bill = @import("../../../sdk/bill/prefill.zig");
const alloc = @import("../../../sdk/bill/alloc.zig");
const mlxAllocBytes = alloc.mlxAllocBytes;
const generate_mod = @import("../generate.zig");
const prefill_plan = @import("../generate/prefill_chunk.zig");
const http_server = @import("../../../host/http/server.zig");
const bills = @import("bills.zig");
const WarmPrefix = bills.WarmPrefix;
const Spec = bills.Spec;
const SpecSwitches = bills.SpecSwitches;
const plugin_config = @import("../plugin/config.zig");

const ModelConfig = model_mod.ModelConfig;

/// The most rows one decode step writes past its last token: a verify's (`verify_rows_max`).
pub const verify_rows: u64 = @import("../generate/init.zig").verify_rows_max;

/// The rows one decode step of a slot of `config` may write at most: the widest engine verify, or a plugin's native
/// drafter round (its token and up to `max_round_tokens` drafts). Grows and the decode working set are priced at it.
pub fn decodeRows(config: *const ModelConfig) u64 {
    return if (config.spec_facts.has_native_draft) @max(verify_rows, abi.max_round_tokens + 1) else verify_rows;
}

/// Whether `config`'s plugin prices its requests (`BillFlags.prices_request`).
pub fn priced(config: *const ModelConfig) bool {
    return config.pricesRequest();
}

/// One request as the price reads it, built by `priceInputs` alone. `chunk` is the width the forward runs; `ctx` is the
/// server's context, 0 = unknown (no clamp).
pub const Request = struct {
    seq: u64,
    max_tokens: u64,
    /// The width the engine serves (`servedKvBits`): 16 the activation dtype, 32 f32, 8 or 4.
    kv_bits: u64 = 16,
    chunk: u64,
    ctx: u64 = 0,
    spec: Spec = .{},
    stream_kind: abi.StreamKind = .gpu,
    /// Prompt rows a restore put in place: the prefill files no checkpoint at or below them.
    matched: u64 = 0,
    /// The capacity of a checked-out restore's buffers, which the first forward grows past; 0 = no checkout.
    checkout_capacity: u64 = 0,
};

/// What a caller knows of a request. `chunk` null = the width the engine runs for this prompt (`promptChunkAt`).
pub const Query = struct {
    seq: u64,
    max_tokens: u64,
    kv_bits: u64 = 16,
    chunk: ?u64 = null,
    warm: WarmPrefix = .{},
    /// null = the server's context (`getEffectiveContextLength`); 0 = no clamp.
    ctx: ?u64 = null,
};

/// The one builder of a request's price inputs: the served KV width, the chunk, the context, the stream kind, the spec
/// path and the restore, each from its one owner.
pub fn priceInputs(config: *const ModelConfig, q: Query) Request {
    return .{
        .seq = q.seq,
        .max_tokens = q.max_tokens,
        .kv_bits = servedKvBits(config, q.kv_bits),
        .chunk = q.chunk orelse promptChunkAt(config, q.seq),
        .ctx = q.ctx orelse @import("context.zig").getEffectiveContextLength(config),
        .spec = .{ .mtp = q.warm.mtp_on, .verify_snapshot = q.warm.verify_snapshot },
        .stream_kind = plugin_config.servedStreamKind(),
        .matched = q.warm.matched_tokens,
        .checkout_capacity = if (q.warm.will_donate and q.warm.matched_tokens > 0) q.warm.capacity_tokens else 0,
    };
}

/// The spec path a model serves when a request names none (`D2`: the advertised context and the load-time prices).
pub fn defaultSpec(config: *const ModelConfig) Spec {
    const f = config.spec_facts;
    const switches: SpecSwitches = .{
        .mtp = f.has_mtp and config.mtp_override != false,
        .pld = http_server.serverState().server_config.default_enable_pld,
        .drafter = f.has_drafter or f.has_dflash,
    };
    return @import("../spec/wiring.zig").specPath(f, switches);
}

/// The KV width the engine serves a priced plugin at for a request asking `asked` bits (16 = the activation dtype): the
/// nearest the plugin declares (`Bill.kv_widths`), the wider on a tie; `asked` when it declares none.
pub fn servedKvBits(config: *const ModelConfig, asked: u64) u64 {
    if (!config.pricesRequest()) return asked;
    const w = config.plugin.?.billTerms().kv_widths;
    const have = [_]struct { on: bool, bits: u64 }{ .{ .on = w.f32, .bits = 32 }, .{ .on = w.activation, .bits = 16 }, .{ .on = w.q8, .bits = 8 }, .{ .on = w.q4, .bits = 4 } };
    var best: ?u64 = null;
    var best_d: u64 = std.math.maxInt(u64);
    for (have) |h| if (h.on) {
        const d = if (h.bits > asked) h.bits / asked else asked / h.bits;
        if (d < best_d) {
            best_d = d;
            best = h.bits;
        }
    };
    return best orelse asked;
}

/// The KV scheme a priced slot's cache runs at for `asked`: dense for the activation dtype and f32 (the plugin writes
/// its own dtype), affine at the served bits otherwise.
pub fn servedKvQuant(config: *const ModelConfig, asked: KVQuantConfig) KVQuantConfig {
    if (!config.pricesRequest()) return asked;
    const bits = servedKvBits(config, if (asked.scheme == .off) 16 else asked.bits);
    if (bits >= 16) return .dense;
    return .affine(@intCast(bits));
}

/// The price's terms, in bytes before the 5/4 margin, in the reserve's three classes.
pub const Price = struct {
    // Persistent: from admission to release.
    kv: u64 = 0,
    rings: u64 = 0,
    /// The live copy of the slot's state, at its reserved rows.
    state: u64 = 0,
    checkpoints: u64 = 0,
    snapshot: u64 = 0,
    /// The engine's own drafter context (`ModelConfig.drafter_ctx_bytes_per_token`).
    drafter: u64 = 0,
    // Prompt: from admission to decode start.
    prompt_ws: u64 = 0,
    floor: u64 = sdk_bill.PREFILL_RUNTIME_FLOOR_BYTES,
    /// A checked-out restore's buffers beside their replacement until the first forward evaluates.
    warm_grow: u64 = 0,
    // Prompt and decode: one sliding layer's old ring while `growAhead` regrows the rings a layer at a time.
    ring_old: u64 = 0,
    // Decode: from admission to the slot's finish.
    /// The copy a verify's KV snapshot forces of every buffer it writes, and one state copy on engine state entries.
    verify_snapshot: u64 = 0,
    decode_ws: u64 = 0,
    /// What a decode or verify step's write keeps alive until its command buffer's handler is released (amendment A7,
    /// revised): the step's K and V rows at the served store's element (an affine store's at the activation dtype
    /// beside the quantized rows) and the plugin's retained buffers (`Bill.write_retained`), each at the step's rows.
    /// A prompt chunk ends synchronized and keeps none.
    decode_race: u64 = 0,
    /// The KV rows the request reserves (`reservedRows`) and the capacity their first write allocates.
    rows: u64 = 0,
    cap: u64 = 0,

    pub fn persistent(p: Price) u64 {
        return p.kv +| p.rings +| p.state +| p.checkpoints +| p.snapshot +| p.drafter;
    }

    pub fn promptClass(p: Price) u64 {
        return p.prompt_ws +| p.floor +| p.warm_grow +| p.ring_old;
    }

    pub fn decodeClass(p: Price) u64 {
        return p.verify_snapshot +| p.decode_ws +| p.decode_race +| p.ring_old;
    }

    /// Before decode: the persistent class and the larger of the two others, which never live at once.
    pub fn gross(p: Price) u64 {
        return p.persistent() +| @max(p.promptClass(), p.decodeClass());
    }

    pub fn total(p: Price) u64 {
        return p.gross() *| 5 / 4;
    }

    /// One forward's reserve beside the persistent terms, at the 5/4 margin: the load-time chunk pin's.
    pub fn transient(p: Price) u64 {
        return @max(p.promptClass(), p.decodeClass()) *| 5 / 4;
    }
};

/// The plugin's rates at one KV width and one request's reservation, and the layers its stores span.
const Rates = struct {
    b: *const plugin_config.Binding,
    bits: u8,
    kind: abi.StreamKind,
    reserved: u64,
    kv_per_token: u64,
    ring_row: u64,
    sliding_layers: u64,
    full_layers: u64,
    prefill: @FieldType(abi.Bill, "prefill_bytes"),
    decode: @FieldType(abi.Bill, "decode_bytes"),
    groups: [abi.max_row_groups]abi.RowGroup = @splat(.{}),
    group_count: usize = 0,
    /// The layout's own-KV layer geometries (`BillTerms.kv_shapes`) and the store at this width: each KV buffer's
    /// bytes at a capacity come from them, at MLX's allocation size.
    kv_shapes: [plugin_config.Binding.max_kv_shapes]plugin_config.Binding.KvLayers = @splat(.{}),
    kv_shape_count: usize = 0,
    store: alloc.KvStore = .{},
    /// The pack's activation dtype (`Shell.act_dtype`, amendment A4): the element of a dense row and of the scales.
    act: abi.DType = .bf16,
    /// `Bill.write_retained` at this width (A6).
    retained: [abi.max_write_retained]abi.Retained = @splat(.{}),
    retained_count: usize = 0,

    fn kvLayers(r: *const Rates) []const plugin_config.Binding.KvLayers {
        return r.kv_shapes[0..r.kv_shape_count];
    }

    /// The store layers of geometry `k` hold at this width: the activation dtype at every width for a layer that names
    /// `LayerCache.activation_width`.
    fn storeOf(r: *const Rates, k: plugin_config.Binding.KvLayers) alloc.KvStore {
        return if (k.activation) .atShapeBits(0, r.act) else r.store;
    }

    fn shape(r: Rates, p: u64) abi.Shape {
        return .{ .context = p, .kv_bits = r.bits, .stream_kind = r.kind, .reserved_tokens = r.reserved };
    }

    /// The plugin's own row stores at `tokens` reserved tokens: each group's `capacityFor(ceil(tokens / ratio))` rows of
    /// each of its stores (`Bill.row_groups`), one buffer a store at MLX's allocation size.
    fn groupBytes(r: Rates, tokens: u64) u64 {
        var sum: u64 = 0;
        for (r.groups[0..r.group_count]) |g| sum +|= @as(u64, @max(g.stores, 1)) *| storeBytes(g, tokens);
        return sum;
    }

    /// The largest one store's buffer of any group at `tokens`: what stands beside a store's grow.
    fn largestStore(r: Rates, tokens: u64) u64 {
        var most: u64 = 0;
        for (r.groups[0..r.group_count]) |g| most = @max(most, storeBytes(g, tokens));
        return most;
    }

    /// The bytes a row adds over the layout's own-KV layers, ring layers or the rest: the part of `kv_per_token` (or
    /// `fixed_slot_bytes`) the layout names.
    fn layoutRate(r: Rates, ring: bool) u64 {
        var sum: u64 = 0;
        for (r.kvLayers()) |k| if (k.ring == ring) {
            sum +|= @as(u64, k.layers) *| alloc.kvLayerRowBytes(k.heads, k.k_dim, k.v_dim, r.storeOf(k));
        };
        return sum;
    }

    /// The KV buffers of the full layers (`ring` false) or the ring layers at `cap` rows: each layout layer's K and V
    /// buffers at MLX's allocation size (`kit.bill.kvLayerBytes`), and any part of the plugin's rate the layout does
    /// not name at the rate (none once conformance passes).
    fn buffersAt(r: Rates, ring: bool, cap: u64) u64 {
        var sum: u64 = 0;
        for (r.kvLayers()) |k| if (k.ring == ring) {
            sum +|= @as(u64, k.layers) *| alloc.kvLayerBytes(k.heads, k.k_dim, k.v_dim, cap, r.storeOf(k));
        };
        const rate = if (ring) r.ring_row else r.kv_per_token;
        return sum +| cap *| (rate -| r.layoutRate(ring));
    }

    /// The full layers' KV buffers at `cap` rows.
    fn kvAt(r: Rates, cap: u64) u64 {
        return r.buffersAt(false, cap);
    }

    /// The ring layers' KV buffers at `cap` ring rows.
    fn ringAt(r: Rates, cap: u64) u64 {
        return r.buffersAt(true, cap);
    }

    /// What one step's write of `rows` rows keeps alive until its command buffer's handler is released (`Price.decode_race`):
    /// each own-KV layer's K and V rows, at the served dense store's element or, for an affine store, at the activation
    /// dtype beside the quantized rows, and the plugin's retained buffers, each at MLX's allocation size.
    fn stepRace(r: Rates, rows: u64) u64 {
        var sum: u64 = 0;
        for (r.kvLayers()) |k| {
            const st = r.storeOf(k);
            var per: u64 = alloc.kvLayerBytes(k.heads, k.k_dim, k.v_dim, rows, if (st.bits == 0) st else .atShapeBits(0, r.act));
            if (st.bits != 0) per +|= alloc.kvLayerBytes(k.heads, k.k_dim, k.v_dim, rows, st);
            sum +|= @as(u64, k.layers) *| per;
        }
        for (r.retained[0..r.retained_count]) |e| sum +|= @as(u64, e.count) *| alloc.mlxAllocBytes(rows *| e.row_bytes +| e.fixed_bytes);
        return sum;
    }

    /// One layer's KV buffers at `cap` rows, the largest of the full layers (`ring` false) or the ring layers: the old
    /// buffers beside a layer's grow, which the engine and a plugin-owned cache (`AuxHooks.reserve`) make one layer or
    /// store at a time.
    fn oneLayerAt(r: Rates, ring: bool, cap: u64) u64 {
        var most: u64 = 0;
        for (r.kvLayers()) |k| if (k.ring == ring) {
            most = @max(most, alloc.kvLayerBytes(k.heads, k.k_dim, k.v_dim, cap, r.storeOf(k)));
        };
        const rate = if (ring) r.ring_row else r.kv_per_token;
        const layers: u64 = if (ring) r.sliding_layers else r.full_layers;
        return most +| cap *| (rate -| r.layoutRate(ring)) / @max(layers, 1);
    }

    /// One copy of the slot's state at position `p` (`Bill.ssm_checkpoint` at `Shape.context` = p).
    fn stateAt(r: Rates, p: u64) u64 {
        var bill: abi.Bill = .{};
        const sh = r.shape(p);
        r.b.table.bill(&r.b.parsed, &sh, &bill);
        return bill.ssm_checkpoint;
    }

    /// One prompt forward of `chunk` rows whose keys end at `seq`; a bill without the hook has none beyond the floor.
    fn promptSet(r: Rates, seq: u64, chunk: u64) u64 {
        const f = r.prefill orelse return 0;
        return f(&r.b.parsed, seq, @intCast(@min(chunk, std.math.maxInt(u32))), r.bits, 0);
    }

    /// One decode or verify forward of `rows` rows whose keys end at `seq`.
    fn decodeSet(r: Rates, seq: u64, rows: u64) u64 {
        const f = r.decode orelse return 0;
        return f(&r.b.parsed, seq, @intCast(@min(rows, std.math.maxInt(u32))), r.bits);
    }
};

/// `Shape.kv_bits` for the engine's KV width (16 = the activation dtype, 0 in the ABI; 32 = f32).
pub fn shapeBits(kv_bits: u64) u8 {
    return if (kv_bits == 16) 0 else @intCast(kv_bits);
}

fn ratesOf(config: *const ModelConfig, kv_bits: u64, kind: abi.StreamKind, reserved: u64) Rates {
    const b = config.plugin.?;
    const t = b.billTerms();
    const bits = shapeBits(kv_bits);
    var r: Rates = .{ .b = b, .bits = bits, .kind = kind, .reserved = reserved, .kv_per_token = t.kv_per_token, .ring_row = t.ring_row_bytes, .sliding_layers = @max(t.sliding_layers, 1), .full_layers = @max(t.full_layers, 1), .prefill = t.prefill_bytes, .decode = t.decode_bytes, .groups = t.row_groups, .group_count = t.row_group_count, .kv_shapes = t.kv_shapes, .kv_shape_count = t.kv_shape_count, .store = .atShapeBits(bits, b.parsed.shell.act_dtype), .act = b.parsed.shell.act_dtype, .retained = t.write_retained, .retained_count = t.write_retained_count };
    if (r.bits != 0 or kind != .gpu or reserved != 0) {
        // The rates at this width, kind and reservation are the plugin's own: the engine never rescales one.
        var bill: abi.Bill = .{};
        const sh = r.shape(abi.stream_room_cell);
        b.table.bill(&b.parsed, &sh, &bill);
        r.kv_per_token = bill.kv_per_token;
        r.ring_row = bill.fixed_slot_bytes;
        r.prefill = bill.prefill_bytes;
        r.decode = bill.decodeBytes();
        const retained = bill.writeRetained();
        @memcpy(r.retained[0..retained.len], retained);
        r.retained_count = retained.len;
        const groups = bill.rowGroups();
        @memcpy(r.groups[0..groups.len], groups);
        r.group_count = groups.len;
    }
    return r;
}

/// One store of group `g` at `tokens` reserved tokens: its rows times its share of the group's row bytes (the stores
/// of a group are alike), at MLX's allocation size.
fn storeBytes(g: abi.RowGroup, tokens: u64) u64 {
    return mlxAllocBytes(groupRows(g, tokens) *| (g.row_bytes / @max(g.stores, 1)));
}

/// A row-store group's rows at `tokens` reserved tokens, by the kit's capacity rule over a row every `ratio` positions,
/// as the plugin grows it (`KVCache.capacityFor(reserve, reserve, cap, used)`, `reserve` = ceil(tokens / ratio)).
pub fn groupRows(g: abi.RowGroup, tokens: u64) u64 {
    const ratio: u64 = @max(g.ratio, 1);
    const want: usize = @intCast((tokens + ratio - 1) / ratio);
    return KVCache.capacityFor(want, want, 0, want);
}

/// The KV rows a request reserves: its prompt, its reply held to `KVCache.RESERVE_GEN_HEADROOM` and to the context,
/// and one chunk of slack, at every prompt length (`KVCache.reservedTokens` without its short-prompt threshold).
pub fn reservedRows(seq: u64, max_tokens: u64, chunk: u64, ctx: u64) u64 {
    return KVCache.reservedTokensAll(seq, max_tokens, chunk, ctx);
}

/// The capacity a cache that reserved `rows` allocates at its first write of `fwd` rows, held to the context `ctx`.
pub fn reservedCapacity(rows: u64, ctx: u64, fwd: u64) u64 {
    return KVCache.capacityFor(@intCast(rows), @intCast(growLimit(ctx)), 0, @intCast(@max(fwd, 1)));
}

/// The KV capacity request `r` holds after its first write: what a plugin that keeps its own KV is asked to hold
/// (`AuxHooks.reserve`) at the record's rows.
pub fn capacityOf(r: Request) u64 {
    const fwd: u64 = @min(r.chunk, @max(r.seq, 1));
    return reservedCapacity(reservedRows(r.seq, r.max_tokens, fwd, r.ctx), r.ctx, fwd);
}

/// The grow limit every request's cache holds (`ForwardCtx.cache.limitGrowth`): the context plus the widest verify.
pub fn growLimit(ctx: u64) u64 {
    return if (ctx == 0) 0 else ctx +| verify_rows;
}

/// The capacity rows a sliding ring of `keep` rows reaches over a prompt of `seq` rows written `fwd` at a time and a
/// reply of `reply` rows written one at a time (`KVCache.planGrow` with keep), and the capacity it last grew from: a
/// ring regrows to a fresh buffer of the same size whenever its rows pass it, and the old one stands until it evaluates.
pub fn ringRows(keep: u64, seq: u64, fwd: u64, reply: u64) struct { cap: u64, old: u64 } {
    var rows: u64 = 0;
    var cap: u64 = 0;
    var old_at_peak: u64 = 0;
    var peak: u64 = 0;
    for ([_]struct { left: u64, w: u64 }{ .{ .left = seq, .w = @max(fwd, 1) }, .{ .left = reply, .w = 1 } }) |run| {
        var left = run.left;
        while (left > 0) {
            const w = @min(run.w, left);
            if (rows + w <= cap) {
                // Every write that still fits, at once (at least this one).
                const n = @min((cap - rows) / w, left / w);
                rows += n * w;
                left -= n * w;
                continue;
            }
            const drop: u64 = if (rows > keep) (rows - keep) / KVCache.ring_drop_align * KVCache.ring_drop_align else 0;
            const kept = rows - drop;
            const next: u64 = KVCache.nextCapacity(@intCast(cap), @intCast(kept + w));
            if (next + cap > peak) {
                peak = next + cap;
                old_at_peak = cap;
            }
            cap = next;
            rows = kept + w;
            left -= w;
        }
    }
    return .{ .cap = cap, .old = old_at_peak };
}

/// The positions a prompt of `seq` tokens (`matched` of them restored) files checkpoints at, as the chunk loop does
/// (`wholePromptPlan`), summed at one state copy each; 0 for a plugin that owns its decode state, whose engine entries
/// hold nothing.
fn checkpointBytes(config: *const ModelConfig, r: Rates, seq: u64, matched: u64, chunk: u64) u64 {
    const b = config.plugin.?;
    if (b.parsed.caps.owns_decode_state or b.parsed.cache.ssm_state.entries == 0) return 0;
    const base: usize = @import("hot_cache_plan.zig").launchSsmCheckpointStride();
    if (base == 0 or seq <= matched) return 0;
    const c: usize = @intCast(@max(chunk, 1));
    const stride = generate_mod.chunkAlignedSsmCheckpointStride(generate_mod.effectiveSsmCheckpointStride(base, @max(c, generate_mod.prefillCli().override)), c, generate_mod.ssmStrideOnChunk(config));
    const gated = config.longCtxGated();
    var plan = prefill_plan.wholePromptPlan(std.heap.c_allocator, @intCast(seq - matched), c, true, stride, @intCast(matched), @import("prefill_chunk.zig").adaptivePrefillChunkEnabled(config), gated, .{
        .max = http_server.launch().ssm_checkpoint_max,
        .thin = if (gated) .min_span_recency else .oldest,
        .low_anchors = if (gated) @import("../cache/ssd/disk_tier.zig").SSM_DISK_LOW_ANCHORS else 0,
    }) catch {
        // No room to plan: every kept position priced at the prompt's end, the largest copy.
        const n = prefill_plan.wholePromptCheckpointBound(@intCast(seq), base, gated, http_server.launch().ssm_checkpoint_max);
        return n *| r.stateAt(seq);
    };
    defer plan.deinit(std.heap.c_allocator);
    var sum: u64 = 0;
    for (plan.checkpoints) |p| sum +|= r.stateAt(p);
    return sum;
}

/// Whether the plugin keeps its own prefix-cache snapshot of a slot (`CacheHooks.aux`) on a server that keeps a cache.
fn keepsSnapshot(config: *const ModelConfig) bool {
    const b = config.plugin.?;
    const hooks = b.table.cache;
    if (hooks.size < @sizeOf(abi.CacheHooks) or hooks.aux == null) return false;
    return http_server.launch().prefix_cache_capacity > 0;
}

/// The price of request `r` on a priced model.
pub fn requestPrice(config: *const ModelConfig, r: Request) Price {
    const fwd: u64 = @min(r.chunk, @max(r.seq, 1));
    const rows = reservedRows(r.seq, r.max_tokens, fwd, r.ctx);
    const t = ratesOf(config, r.kv_bits, r.stream_kind, rows);
    const cap = reservedCapacity(rows, r.ctx, fwd);
    const reply = rows -| r.seq -| fwd;
    const b = config.plugin.?;
    const engine_state = !b.parsed.caps.owns_decode_state and b.parsed.cache.ssm_state.entries > 0;
    var p: Price = .{ .rows = rows, .cap = cap };
    p.kv = t.kvAt(cap) +| t.groupBytes(cap);
    var ring_cap: u64 = 0;
    if (t.ring_row > 0) {
        const keep: u64 = b.parsed.cache.sliding_ring;
        const ring = ringRows(keep, r.seq, fwd, reply);
        ring_cap = ring.cap;
        p.rings = t.ringAt(ring.cap);
        p.ring_old = t.oneLayerAt(true, ring.old);
    }
    p.state = t.stateAt(rows);
    p.checkpoints = checkpointBytes(config, t, r.seq, r.matched, fwd);
    if (keepsSnapshot(config)) p.snapshot = snapshotBytes(t, r.seq);
    p.drafter = (r.seq +| @min(r.max_tokens, KVCache.RESERVE_GEN_HEADROOM)) *| config.drafter_ctx_bytes_per_token;
    p.prompt_ws = t.promptSet(r.seq, fwd);
    if (r.checkout_capacity > 0 and r.checkout_capacity < cap) p.warm_grow = t.kvAt(r.checkout_capacity);
    // A plugin that keeps its own decode state copies nothing of the engine's cache at a verify: its copies are its
    // decode working set.
    if (r.spec.verify_snapshot and !b.parsed.caps.owns_decode_state)
        p.verify_snapshot = t.kvAt(cap) +| t.ringAt(ring_cap) +| (if (engine_state) t.stateAt(rows) else 0);
    p.decode_ws = t.decodeSet(r.seq +| reply, decodeRows(config));
    p.decode_race = t.stepRace(decodeRows(config));
    return p;
}

/// The prompt-end snapshot a plugin with `CacheHooks.aux` keeps of a slot at `seq`: its KV there and one state copy. The
/// module decode-end commit copy is the same formula at the committed rows.
fn snapshotBytes(t: Rates, seq: u64) u64 {
    return t.kvAt(seq) +| t.groupBytes(seq) +| t.stateAt(seq);
}

/// The module decode-end commit copy at `rows` committed rows (`commit.zig`, claimed before the copy).
pub fn moduleCopyBytes(config: *const ModelConfig, kv_bits: u64, rows: u64) u64 {
    return snapshotBytes(ratesOf(config, kv_bits, plugin_config.servedStreamKind(), rows), rows);
}

/// One prompt forward's reserve at width `chunk` over `kv_len` keys, at the 5/4 margin (`bills.prefillTransientReserveAtKv`
/// for a priced model): the prompt class.
pub fn transientReserve(config: *const ModelConfig, kv_bits: u64, chunk: u64, kv_len: u64) u64 {
    const seq = @max(kv_len, chunk);
    return requestPrice(config, priceInputs(config, .{ .seq = seq, .max_tokens = 0, .kv_bits = kv_bits, .chunk = chunk, .ctx = 0 })).promptClass() *| 5 / 4;
}

/// What a session of `ctx` tokens holds once its prompt is in (`Price.persistent`).
pub fn sessionBytes(config: *const ModelConfig, kv_bits: u64, ctx: u64, chunk: u64) u64 {
    return requestPrice(config, priceInputs(config, .{ .seq = ctx, .max_tokens = 0, .kv_bits = kv_bits, .chunk = chunk, .ctx = 0 })).persistent();
}

/// What the next prompt chunk of `width` rows at `kv_len` keys costs beyond what is resident: its forward's reserve
/// and the state it adds (the KV is reserved at admission).
pub fn chunkCost(config: *const ModelConfig, kv_bits: u64, width: u64, kv_len: u64) u64 {
    const t = ratesOf(config, servedKvBits(config, kv_bits), plugin_config.servedStreamKind(), 0);
    return transientReserve(config, kv_bits, width, kv_len) +| (t.stateAt(kv_len +| width) -| t.stateAt(kv_len));
}

/// The largest prompt whose price at a reply of one token on the default spec path (D2) fits `budget`, at the width
/// `chunk` the sizer bills; 0 when none does. The price grows with the prompt, so a bisection finds it.
pub fn contextFor(config: *const ModelConfig, kv_bits: u64, chunk: u64, budget: u64, cap: u64) u64 {
    const spec = defaultSpec(config);
    const fits = struct {
        fn at(c: *const ModelConfig, bits: u64, w: u64, sp: Spec, seq: u64, room: u64) bool {
            var in = priceInputs(c, .{ .seq = seq, .max_tokens = 1, .kv_bits = bits, .chunk = w, .ctx = 0 });
            in.spec = sp;
            return requestPrice(c, in).total() <= room;
        }
    }.at;
    var lo: u64 = 0;
    var hi: u64 = if (cap > 0) cap else 1 << 21;
    if (fits(config, kv_bits, chunk, spec, hi, budget)) return hi;
    while (lo + 1 < hi) {
        const m = lo + (hi - lo) / 2;
        if (fits(config, kv_bits, chunk, spec, m, budget)) lo = m else hi = m;
    }
    return lo;
}

/// One decode KV grow: the capacity a slot's buffers grow to (`KVCache.capacityFor`), its price, and the part of it
/// that is the one old buffer standing beside the new ones until that layer or store evaluates.
pub const Grow = struct { cap: u64, bytes: u64, old: u64 = 0 };

/// What a grow is asked from: the slot's full-attention capacity and its written rows, its reservation and grow limit,
/// whether its spec path snapshots at a verify, and the largest engine layer's buffer when the engine holds the cache
/// (null = a plugin-owned cache, whose layer the price computes).
pub const GrowQuery = struct {
    kv_bits: u64,
    cap: u64,
    used: u64,
    reserve_tokens: u64 = 0,
    grow_limit: u64 = 0,
    snapshots: bool = false,
    engine_layer_bytes: ?u64 = null,
    /// The rows the next step writes (`decodeRows`).
    rows: u64 = verify_rows,
};

/// The KV buffers' growth to the new capacity, each at MLX's allocation size (twice on a spec path that snapshots: the
/// verify copies them too), each row group's new rows, and the one old buffer that stands beside the new ones while the engine or the plugin grows one
/// layer or store at a time. Null when the next step's rows still fit.
pub fn growPrice(config: *const ModelConfig, q: GrowQuery) ?Grow {
    const needed = q.used +| q.rows;
    if (needed <= q.cap) return null;
    const t = ratesOf(config, q.kv_bits, plugin_config.servedStreamKind(), 0);
    const next: u64 = KVCache.capacityFor(@intCast(q.reserve_tokens), @intCast(q.grow_limit), @intCast(q.cap), @intCast(needed));
    const copies: u64 = if (q.snapshots) 2 else 1;
    const groups = t.groupBytes(next) -| t.groupBytes(q.cap);
    const layer = q.engine_layer_bytes orelse t.oneLayerAt(false, q.cap);
    const old = @max(layer, if (groups > 0) t.largestStore(q.cap) else 0);
    return .{ .cap = next, .bytes = (t.kvAt(next) -| t.kvAt(q.cap)) *| copies +| groups +| old, .old = old };
}

/// What a plugin that keeps a slot's KV holds once the engine reserved it `cap` rows (`AuxHooks.reserve`, D3's mark):
/// the KV and row groups at `cap` and one state copy there.
pub fn moduleHeldBytes(config: *const ModelConfig, kv_bits: u64, cap: u64) u64 {
    if (!config.pricesRequest()) return 0;
    const t = ratesOf(config, servedKvBits(config, kv_bits), plugin_config.servedStreamKind(), cap);
    return t.kvAt(cap) +| t.groupBytes(cap) +| t.stateAt(cap);
}

/// An SSD restore's transient: its peak above the bytes it then holds. The read keeps every chunk array alive while it
/// builds the cache buffers (`restoreKvInto`), so the peak is about twice the matched KV plus one state copy; the
/// capacity and the live state then read as held. `per_token` is the unpriced estimate's KV rate.
pub fn restoreTransient(config: *const ModelConfig, kv_bits: u64, rows: u64, per_token: u64) u64 {
    if (rows == 0) return 0;
    if (!config.pricesRequest()) return rows *| per_token;
    const t = ratesOf(config, servedKvBits(config, kv_bits), plugin_config.servedStreamKind(), rows);
    return t.kvAt(rows) +| t.groupBytes(rows) +| t.stateAt(rows);
}

/// A vision job's claim: the tower's working set for its largest item plus every item's output rows, plus the embedding
/// cache's room up to its cap (`cache_room`). An item yields at most `ENGINE_MAX_PIXELS / patch^2` patch rows. A plugin
/// tower prices its forward with `Bill.media_tower_bytes`; an engine tower at one layer's f32 activations per row (a
/// first rate the GPU window's working-set bar checks, D8).
pub fn visionJobBytes(model: ?*const ModelConfig, vision: *const ModelConfig, items: u64, cache_room: u64) u64 {
    const patch: u64 = @max(vision.vision_patch_size, 1);
    const rows: u64 = @as(u64, @import("../../../sdk/vision/qwen_vision.zig").ENGINE_MAX_PIXELS) / (patch * patch);
    const out_row: u64 = @as(u64, vision.hidden_size) * 2;
    const tower: u64 = blk: {
        if (model) |m| if (m.plugin) |b| if (b.billTerms().media_tower_bytes) |f| break :blk f(&b.parsed, rows);
        break :blk rows *| 4 *| (6 * @as(u64, vision.vision_hidden_size) + 2 * @as(u64, vision.vision_intermediate_size));
    };
    return tower +| rows *| out_row *| items +| cache_room;
}

/// An embedding job's claim: one unchunked forward over its largest sub-batch of `rows` padded rows (at least the token
/// budget, or the longest input, which runs alone), the KV of those rows and the hidden output. The working set is one
/// layer's f32 activations per row (a first rate, checked like the vision rate).
pub fn embedJobBytes(config: *const ModelConfig, rows: u64) u64 {
    const hidden: u64 = config.hidden_size;
    const ws_row = 4 * (4 * hidden + 2 * @as(u64, config.intermediate_size));
    const kv: u64 = if (config.pricesRequest()) ratesOf(config, 16, plugin_config.servedStreamKind(), rows).kvAt(rows) else rows *| config.kvBytesPerToken();
    return rows *| (ws_row +| hidden * 4) +| kv;
}

/// The chunk the engine runs for a `seq`-token prompt (generate/init.zig's, at the prompt's final KV length): an explicit
/// `--prefill-chunk`, else the default, narrowed so one layer's score sheet stays within `PREFILL_SCORES_BUDGET_BYTES`
/// (`boundedPrefillChunk`). A model that forms no score sheet keeps the base chunk; a priced config takes no cap keyed
/// by its name (`prefillChunkMax`).
pub fn promptChunkAt(config: *const ModelConfig, seq: u64) u32 {
    return @intCast(prefill_plan.servedPrefillChunk(config, @intCast(seq), config.pinned_prefill_chunk));
}

/// The kv bits a cache scheme stores at (16 = dense).
pub fn kvBitsOf(scheme: KVQuantConfig) u64 {
    return if (scheme.scheme == .off) 16 else scheme.bits;
}

// ── tests ──

const testing = std.testing;

test "stepRace: a step's rows at the served store's element (f32 rows into an f32 store), affine at the activation dtype beside the codes, plus the retained buffers, each rounded" {
    var r: Rates = .{ .b = undefined, .bits = 32, .kind = .gpu, .reserved = 0, .kv_per_token = 0, .ring_row = 0, .sliding_layers = 1, .full_layers = 1, .prefill = null, .decode = null, .act = .bf16 };
    r.kv_shapes[0] = .{ .heads = 8, .k_dim = 128, .v_dim = 128, .ring = false, .activation = false, .layers = 2 };
    r.kv_shape_count = 1;
    // A bf16 pack served at f32: one row of 8 x 128 f32 a side, 4 KiB, its own size under a page.
    r.store = .atShapeBits(32, .bf16);
    try testing.expectEqual(@as(u64, 2 * 2 * 8 * 128 * 4), r.stepRace(1));
    try testing.expectEqual(2 * alloc.kvLayerBytes(8, 128, 128, 4, .{ .elem_bytes = 4 }), r.stepRace(4));
    // The activation dtype's rows: bf16.
    r.store = .atShapeBits(0, .bf16);
    try testing.expectEqual(@as(u64, 2 * 2 * 8 * 128 * 2), r.stepRace(1));
    // Affine 8-bit: the bf16 rows the quantizer read and the codes, scales and biases it wrote.
    r.store = .atShapeBits(8, .bf16);
    try testing.expectEqual(2 * (alloc.kvLayerBytes(8, 128, 128, 1, .{}) + alloc.kvLayerBytes(8, 128, 128, 1, .{ .bits = 8 })), r.stepRace(1));
    // An activation-width layer keeps activation-dtype rows; the retained buffers add each at the step's rows,
    // rounded: 16 of 10,000 B a row at 1 row (its own size, under a page) and at 2 rows (20,000 B, 2 pages).
    r.store = .atShapeBits(32, .bf16);
    r.kv_shapes[0].activation = true;
    r.retained[0] = .{ .count = 16, .row_bytes = 10_000 };
    r.retained_count = 1;
    try testing.expectEqual(@as(u64, 2 * 2 * 8 * 128 * 2 + 16 * 10_000), r.stepRace(1));
    try testing.expectEqual(@as(u64, 2 * 2 * 2 * 8 * 128 * 2 + 16 * 2 * 16384), r.stepRace(2));
}

test "ringRows: a ring regrows to a fresh buffer of its size once its rows pass it, the old one beside it" {
    // 2,560 kept rows written 4,096 at a time: 4,096, then 2,560 + 4,096 = 6,656, then a fresh 6,656 each chunk.
    const r = ringRows(2560, 16_384, 4096, 1024);
    try testing.expectEqual(@as(u64, 6656), r.cap);
    try testing.expectEqual(@as(u64, 6656), r.old);
    // A prompt inside its first buffer never regrows.
    const one = ringRows(2560, 300, 512, 10);
    try testing.expectEqual(@as(u64, 512), one.cap);
    try testing.expectEqual(@as(u64, 0), one.old);
    try testing.expectEqual(@as(u64, 0), ringRows(2560, 0, 512, 0).cap);
}

test "reservedRows: every prompt reserves its reply, held to 8,192 tokens and the context, and one chunk" {
    try testing.expectEqual(@as(u64, 100 + 1024 + 64), reservedRows(100, 1024, 64, 0));
    try testing.expectEqual(@as(u64, 4096 + 8192 + 512), reservedRows(4096, std.math.maxInt(u32) / 4, 512, 1 << 20));
    try testing.expectEqual(@as(u64, 4096 + 904 + 512), reservedRows(4096, 8192, 512, 5000));
    // The reservation's first write allocates it rounded to 256 rows, held to the context and the widest verify.
    try testing.expectEqual(@as(u64, 4864), reservedCapacity(4800, 0, 512));
    try testing.expectEqual(@as(u64, 4352), reservedCapacity(4800, 4100, 512));
}

/// A priced fixture for the price's own terms: `kv` bytes a row, `state` a copy, an `ws` working set.
const Probe = struct {
    var kv: u64 = 1000;
    var ring: u64 = 0;
    var state: u64 = 0;
    var ws: u64 = 0;
    var groups: []const abi.RowGroup = &.{};
    /// `decode_bytes` per row asked: 0 = a decode forward of no working set.
    var decode_row: u64 = 0;
    fn bill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
        out.* = .{ .kv_per_token = kv, .fixed_slot_bytes = ring, .ssm_checkpoint = state, .prefill_bytes = &prefill, .decode_bytes = &decode, .flags = .{ .prices_request = true }, .row_group_count = @intCast(groups.len) };
        @memcpy(out.row_groups[0..groups.len], groups);
    }
    fn prefill(_: *const abi.Parsed, _: u64, _: u32, _: u8, _: u64) callconv(.c) u64 {
        return ws;
    }
    fn decode(_: *const abi.Parsed, _: u64, rows: u32, _: u8) callconv(.c) u64 {
        return rows * decode_row;
    }
    fn config(table: *abi.ModelTable, b: *plugin_config.Binding) ModelConfig {
        table.* = undefined;
        table.bill = &bill;
        table.cache = &.{};
        b.* = .{ .table = table };
        return .{ .plugin = b };
    }
};

test "decodeRows: a native drafter's round of its token and every draft is priced before it passes the capacity" {
    var table: abi.ModelTable = undefined;
    var b: plugin_config.Binding = undefined;
    var cfg = Probe.config(&table, &b);
    try testing.expectEqual(verify_rows, decodeRows(&cfg));
    cfg.spec_facts.has_native_draft = true;
    const rows = decodeRows(&cfg);
    try testing.expect(rows >= abi.max_round_tokens + 1);
    // 1,024 rows held, `1024 - rows + 1` written: the round would pass the capacity, so the gate grows first.
    const used = 1024 - rows + 1;
    try testing.expect(growPrice(&cfg, .{ .kv_bits = 16, .cap = 1024, .used = used, .engine_layer_bytes = 5000, .rows = rows }) != null);
    try testing.expect(growPrice(&cfg, .{ .kv_bits = 16, .cap = 1024, .used = used - 1, .engine_layer_bytes = 5000, .rows = rows }) == null);
    // The round's working set is the plugin's decode_bytes at the round's rows, not at the engine's verify width.
    Probe.decode_row = 1 << 20;
    defer Probe.decode_row = 0;
    try testing.expectEqual(rows << 20, requestPrice(&cfg, .{ .seq = 4096, .max_tokens = 64, .chunk = 512 }).decode_ws);
    cfg.spec_facts.has_native_draft = false;
    try testing.expectEqual(verify_rows << 20, requestPrice(&cfg, .{ .seq = 4096, .max_tokens = 64, .chunk = 512 }).decode_ws);
}

test "growPrice: the new rows at kv_per_token and one layer's old buffer, twice the rows when the verify snapshots" {
    var table: abi.ModelTable = undefined;
    var b: plugin_config.Binding = undefined;
    const cfg = Probe.config(&table, &b);
    // The next step's rows still fit: no grow.
    try testing.expect(growPrice(&cfg, .{ .kv_bits = 16, .cap = 1024, .used = 1000, .engine_layer_bytes = 5000 }) == null);
    const g = growPrice(&cfg, .{ .kv_bits = 16, .cap = 1024, .used = 1020, .engine_layer_bytes = 5000 }).?;
    // +25% of 1,024, at least a 256-row step: 1,280 rows.
    try testing.expectEqual(@as(u64, 1280), g.cap);
    try testing.expectEqual(@as(u64, 256 * 1000 + 5000), g.bytes);
    // The old layer stands beside the new one only until it evaluates: the reserve ends it after the grow.
    try testing.expectEqual(@as(u64, 5000), g.old);
    try testing.expectEqual(@as(u64, 2 * 256 * 1000 + 5000), growPrice(&cfg, .{ .kv_bits = 16, .cap = 1024, .used = 1020, .engine_layer_bytes = 5000, .snapshots = true }).?.bytes);
    // Held to the context's limit (1,100 rows + the verify, rounded to 256).
    try testing.expectEqual(@as(u64, 1280), growPrice(&cfg, .{ .kv_bits = 16, .cap = 1024, .used = 1020, .grow_limit = 1100 }).?.cap);
    // A plugin-owned cache's old layer is the price's: one layer of the capacity (the fixture has one full layer).
    try testing.expectEqual(@as(u64, 256 * 1000 + 1024 * 1000), growPrice(&cfg, .{ .kv_bits = 16, .cap = 1024, .used = 1020 }).?.bytes);
}

test "requestPrice: a verify snapshot on the slot's spec path is one more copy of its KV buffers, in the decode class" {
    var table: abi.ModelTable = undefined;
    var b: plugin_config.Binding = undefined;
    const cfg = Probe.config(&table, &b);
    const l = http_server.launch();
    const saved = l.prefix_cache_capacity;
    defer l.prefix_cache_capacity = saved;
    l.prefix_cache_capacity = 0;
    const plain = requestPrice(&cfg, .{ .seq = 4096, .max_tokens = 1024, .chunk = 512 });
    const snap = requestPrice(&cfg, .{ .seq = 4096, .max_tokens = 1024, .chunk = 512, .spec = .{ .verify_snapshot = true } });
    try testing.expectEqual(@as(u64, 0), plain.verify_snapshot);
    try testing.expectEqual(plain.kv, snap.verify_snapshot);
    try testing.expectEqual(plain.decodeClass() + plain.kv, snap.decodeClass());
    try testing.expectEqual(plain.persistent(), snap.persistent());
}

test "requestPrice: a checkout's buffers stand beside their replacement in the prompt class; no restore is credited" {
    var table: abi.ModelTable = undefined;
    var b: plugin_config.Binding = undefined;
    const cfg = Probe.config(&table, &b);
    const l = http_server.launch();
    const saved = l.prefix_cache_capacity;
    defer l.prefix_cache_capacity = saved;
    l.prefix_cache_capacity = 0;
    const cold = requestPrice(&cfg, .{ .seq = 4096, .max_tokens = 0, .chunk = 512 });
    const grows = requestPrice(&cfg, .{ .seq = 4096, .max_tokens = 0, .chunk = 512, .matched = 3000, .checkout_capacity = 3072 });
    try testing.expectEqual(@as(u64, 3072 * 1000), grows.warm_grow);
    try testing.expectEqual(cold.kv, grows.kv);
    try testing.expectEqual(cold.promptClass() + 3072 * 1000, grows.promptClass());
    // A checkout whose buffers already hold the reservation grows nothing.
    try testing.expectEqual(@as(u64, 0), requestPrice(&cfg, .{ .seq = 4096, .max_tokens = 0, .chunk = 512, .matched = 3000, .checkout_capacity = 8192 }).warm_grow);
}

test "contextFor: the longest prompt whose price fits, the cap when every prompt does, 0 when none does" {
    var table: abi.ModelTable = undefined;
    var b: plugin_config.Binding = undefined;
    const cfg = Probe.config(&table, &b);
    const l = http_server.launch();
    const saved = l.prefix_cache_capacity;
    defer l.prefix_cache_capacity = saved;
    l.prefix_cache_capacity = 0;
    Probe.ws = 0;
    // 1 GiB at the 5/4 margin less the 512 MiB floor leaves about 322K rows of 1,000 B.
    const budget: u64 = 1 << 30;
    const ctx = contextFor(&cfg, 16, 512, budget, 1 << 20);
    try testing.expect(ctx > 300_000 and ctx < 1 << 20);
    try testing.expect(requestPrice(&cfg, .{ .seq = ctx, .max_tokens = 1, .chunk = 512 }).total() <= budget);
    try testing.expect(requestPrice(&cfg, .{ .seq = ctx + 1, .max_tokens = 1, .chunk = 512 }).total() > budget);
    try testing.expectEqual(@as(u64, 4096), contextFor(&cfg, 16, 512, 1 << 40, 4096));
    try testing.expectEqual(@as(u64, 0), contextFor(&cfg, 16, 512, 1 << 20, 4096));
}

test "price row sushi_ds41: row stores at ratios 1, 4 and 128 are priced by the kit's row count, not a truncated rate" {
    var table: abi.ModelTable = undefined;
    var b: plugin_config.Binding = undefined;
    const cfg = Probe.config(&table, &b);
    const l = http_server.launch();
    const saved = l.prefix_cache_capacity;
    defer l.prefix_cache_capacity = saved;
    l.prefix_cache_capacity = 0;
    const groups = [_]abi.RowGroup{ .{ .ratio = 1, .stores = 1, .row_bytes = 896 }, .{ .ratio = 4, .stores = 1, .row_bytes = 704 }, .{ .ratio = 128, .stores = 1, .row_bytes = 288 } };
    Probe.kv = 0;
    Probe.groups = &groups;
    defer {
        Probe.kv = 1000;
        Probe.groups = &.{};
    }
    const p = requestPrice(&cfg, .{ .seq = 16_384, .max_tokens = 1024, .chunk = 4096 });
    // 21,504 reserved tokens: 21,504 rows at ratio 1, 5,376 at 4, and ceil(168) rounded to one 256-row step at 128,
    // each store at MLX's allocation size (the first two are whole pages; 73,728 B is 4.5 pages, so 5).
    const want: u64 = 21_504 * 896 + 5376 * 704 + 5 * 16_384;
    try testing.expectEqual(want, p.kv);
    // One kv_per_token of 896 + 704 / 4 + 288 / 128 (2.25 truncated to 2) under-bills these rows.
    try testing.expect(21_504 * (896 + 704 / 4 + 288 / 128) < want);
    // A grow past 21,504 tokens to 26,880: each group's new rows, and the largest one store's old buffer beside them.
    const g = growPrice(&cfg, .{ .kv_bits = 16, .cap = 21_504, .used = 21_504, .engine_layer_bytes = 0 }).?;
    try testing.expectEqual(@as(u64, 26_880), g.cap);
    try testing.expectEqual(@as(u64, 5376 * 896 + 1536 * 704 + 0 * 288 + 21_504 * 896), g.bytes);
}

test "price row: the KV, ring and grow terms are each layout layer's K and V buffers at MLX's allocation size" {
    const Layout = struct {
        /// Two full layers of one 72-wide head and one sliding layer of two, bf16: 144 B a row a side on a full layer.
        fn layout(_: *const abi.Parsed, _: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
            const ls = [_]abi.LayerCache{
                .{ .kind = .full, .kv_heads = 1, .k_dim = 72, .v_dim = 72 },
                .{ .kind = .sliding, .kv_heads = 2, .k_dim = 72, .v_dim = 72 },
                .{ .kind = .full, .kv_heads = 1, .k_dim = 72, .v_dim = 72 },
            };
            for (ls[0..@min(cap, ls.len)], 0..) |l, i| out[i] = l;
            return ls.len;
        }
    };
    var table: abi.ModelTable = undefined;
    var b: plugin_config.Binding = undefined;
    var cfg = Probe.config(&table, &b);
    table.cache = &.{ .layout = &Layout.layout };
    b.parsed.cache.sliding_ring = 1024;
    const l = http_server.launch();
    const saved = l.prefix_cache_capacity;
    defer l.prefix_cache_capacity = saved;
    l.prefix_cache_capacity = 0;
    // The rates the layout sums to, as conformance checks them; 100 B a row more names a store the layout does not.
    Probe.kv = 2 * 2 * 144 + 100;
    Probe.ring = 2 * 2 * 144;
    defer {
        Probe.kv = 1000;
        Probe.ring = 0;
    }
    const p = requestPrice(&cfg, .{ .seq = 700, .max_tokens = 64, .chunk = 512, .spec = .{ .verify_snapshot = true } });
    // 1,280 rows: each 184,320 B buffer is 11.25 pages, so 12; the unnamed 100 B a row stay at the rate.
    try testing.expectEqual(@as(u64, 1280), p.cap);
    const full: u64 = 4 * 12 * 16_384 + 1280 * 100;
    try testing.expectEqual(full, p.kv);
    try testing.expect(full > 1280 * Probe.kv);
    // The ring's buffers at the ring's capacity, the same way, and one ring layer's old buffers beside its regrow.
    const ring = ringRows(1024, 700, 512, p.rows -| 700 -| 512);
    try testing.expectEqual(alloc.kvLayerBytes(2, 72, 72, ring.cap, .{}), p.rings);
    try testing.expectEqual(alloc.kvLayerBytes(2, 72, 72, ring.old, .{}), p.ring_old);
    // A verify's copy is every buffer once more, at the same sizes.
    try testing.expectEqual(full + p.rings, p.verify_snapshot);
    // A grow to 1,792 rows: each buffer's growth (15.75 pages, so 16, past 12) and one full layer's old buffers with
    // its share of the unnamed rows.
    const g = growPrice(&cfg, .{ .kv_bits = 16, .cap = 1280, .used = 1278 }).?;
    try testing.expectEqual(@as(u64, 1792), g.cap);
    const one_layer: u64 = 2 * 12 * 16_384 + 1280 * 100 / 2;
    try testing.expectEqual(one_layer, g.old);
    try testing.expectEqual(4 * 4 * 16_384 + 512 * 100 + one_layer, g.bytes);
    // At 8 bits the store is the engine's affine scheme: packed, scale and bias buffers a side.
    const q = requestPrice(&cfg, .{ .seq = 700, .max_tokens = 64, .chunk = 512, .kv_bits = 8 });
    const q_rest = Probe.kv - 2 * alloc.kvLayerRowBytes(1, 72, 72, .{ .bits = 8 });
    try testing.expectEqual(2 * alloc.kvLayerBytes(1, 72, 72, 1280, .{ .bits = 8 }) + 1280 * q_rest, q.kv);
}

test "price row sushi_ds41: its real layout names no heads where the rows live in row groups, so they are billed once" {
    // The STQ pack's geometry (sushi_ds41 `tests/stq.json`): 40 layers, head_dim 512, a 128-row window, compress ratios
    // 0 (window only), 2 and 1, KV sources at 2, 8, 14, 20, each also an index source. A source keeps one KV row a
    // `ratio` positions (FP4, 288 B at 512 wide) and one index key (68 B at 128 wide), in the Bill's row groups.
    const Sushi = struct {
        const ratios: [40]u8 = blk: {
            var r: [40]u8 = @splat(1);
            r[0] = 0;
            r[1] = 0;
            for (r[2..20]) |*x| x.* = 2;
            break :blk r;
        };
        fn source(l: usize) bool {
            return l == 2 or l == 8 or l == 14 or l == 20;
        }
        /// The plugin's layout as amendment A3 has it: the window and compressed layers name no heads.
        fn layout(_: *const abi.Parsed, _: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
            var src: i16 = -1;
            for (out[0..@min(cap, ratios.len)], 0..) |*l, li| {
                if (source(li)) src = @intCast(li);
                l.* = if (ratios[li] == 0)
                    .{ .kind = .sliding, .window = 128 }
                else
                    .{ .kind = .full, .kv_source = if (source(li)) -1 else src };
            }
            return ratios.len;
        }
    };
    var table: abi.ModelTable = undefined;
    var b: plugin_config.Binding = undefined;
    var cfg = Probe.config(&table, &b);
    table.cache = &.{ .layout = &Sushi.layout };
    b.parsed.caps.owns_decode_state = true;
    const l = http_server.launch();
    const saved = l.prefix_cache_capacity;
    defer l.prefix_cache_capacity = saved;
    l.prefix_cache_capacity = 0;
    // The plugin's groups (`rowGroups`): KV rows and index keys apart, by ratio.
    const groups = [_]abi.RowGroup{
        .{ .ratio = 2, .stores = 3, .row_bytes = 3 * 288 },
        .{ .ratio = 2, .stores = 3, .row_bytes = 3 * 68 },
        .{ .ratio = 1, .stores = 1, .row_bytes = 288 },
        .{ .ratio = 1, .stores = 1, .row_bytes = 68 },
    };
    Probe.kv = 0;
    Probe.groups = &groups;
    defer {
        Probe.kv = 1000;
        Probe.groups = &.{};
    }
    try testing.expectEqual(@as(usize, 0), b.billTerms().kv_shape_count);
    const p = requestPrice(&cfg, .{ .seq = 16_384, .max_tokens = 1024, .chunk = 4096 });
    // Only the row groups, each store one buffer at MLX's allocation size: no layer KV beside them.
    var want: u64 = 0;
    for (groups) |g| want += g.stores * mlxAllocBytes(groupRows(g, p.cap) * (g.row_bytes / g.stores));
    try testing.expectEqual(want, p.kv);
}

test "price row turboexl3_qwen38: a layer at the activation width keeps its bf16 rows when the trunk serves affine" {
    // Two trunk layers of one 128-wide head, and an MTP head layer that keeps bf16 rows at every width.
    const Head = struct {
        fn layout(_: *const abi.Parsed, _: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
            const ls = [_]abi.LayerCache{
                .{ .kv_heads = 1, .k_dim = 128, .v_dim = 128 },
                .{ .kv_heads = 1, .k_dim = 128, .v_dim = 128 },
                .{ .kv_heads = 1, .k_dim = 128, .v_dim = 128, .activation_width = true },
            };
            for (ls[0..@min(cap, ls.len)], 0..) |x, i| out[i] = x;
            return ls.len;
        }
    };
    var table: abi.ModelTable = undefined;
    var b: plugin_config.Binding = undefined;
    var cfg = Probe.config(&table, &b);
    table.cache = &.{ .layout = &Head.layout };
    const l = http_server.launch();
    const saved = l.prefix_cache_capacity;
    defer l.prefix_cache_capacity = saved;
    l.prefix_cache_capacity = 0;
    const q8: alloc.KvStore = .{ .bits = 8 };
    // The plugin's rate at 8 bits: the two trunk layers affine, the head layer bf16.
    Probe.kv = 2 * alloc.kvLayerRowBytes(1, 128, 128, q8) + alloc.kvLayerRowBytes(1, 128, 128, .{});
    defer Probe.kv = 1000;
    const p = requestPrice(&cfg, .{ .seq = 700, .max_tokens = 64, .chunk = 512, .kv_bits = 8 });
    try testing.expectEqual(2 * alloc.kvLayerBytes(1, 128, 128, p.cap, q8) + alloc.kvLayerBytes(1, 128, 128, p.cap, .{}), p.kv);
}
