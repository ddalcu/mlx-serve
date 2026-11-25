//! The one price of a request on a model whose plugin sets `BillFlags.prices_request`: the engine's counts (KV rows,
//! ring rows, checkpoint positions, copies) times the plugin's byte rates (`abi.Bill`), plus the plugin's working set
//! and the engine's own terms (runtime floor, pool room, its drafter, the warm-prefix credit, the 5/4 margin).
//! Admission, the promise ledger, the auto-context sizer, the load-time chunk pin and the streamed room call it, and no
//! other code computes request bytes for such a model. Nothing here reads the shell's `model_type`.

const std = @import("std");
const abi = @import("../../../abi/plugin.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const KVCache = @import("../../../sdk/kv/cache.zig").KVCache;
const sdk_bill = @import("../../../sdk/bill/prefill.zig");
const generate_mod = @import("../generate.zig");
const prefill_plan = @import("../generate/prefill_chunk.zig");
const http_server = @import("../../../host/http/server.zig");
const WarmPrefix = @import("bills.zig").WarmPrefix;

const ModelConfig = model_mod.ModelConfig;

/// The most rows one decode step writes past its last token: a verify's (`verify_rows_max`).
pub const verify_rows: u64 = @import("../generate/init.zig").verify_rows_max;

/// Whether `config`'s plugin prices its requests (`BillFlags.prices_request`).
pub fn priced(config: *const ModelConfig) bool {
    return config.pricesRequest();
}

/// One request as the price reads it. `chunk` is the width the forward runs (`effectivePrefillChunk`'s); `ctx` is
/// the server's context, 0 = unknown (no clamp, the sizer's case).
pub const Request = struct {
    seq: u64,
    max_tokens: u64,
    kv_bits: u64 = 16,
    chunk: u64,
    ctx: u64 = 0,
    warm: WarmPrefix = .{},
    /// The base pool's room to grow, billed only while free RAM binds the ceiling (`memory_ceiling.poolRoomNow`).
    pool_room: u64 = 0,
};

/// The price's terms, in bytes before the 5/4 margin.
pub const Price = struct {
    kv: u64 = 0,
    rings: u64 = 0,
    /// The live copy of the slot's state, at its reserved rows.
    state: u64 = 0,
    checkpoints: u64 = 0,
    snapshot: u64 = 0,
    /// The copy a verify's KV snapshot forces of every buffer it appends to, on a spec path that snapshots
    /// (`WarmPrefix.verify_snapshot`).
    verify_snapshot: u64 = 0,
    working_set: u64 = 0,
    /// The engine's own drafter context (`ModelConfig.drafter_ctx_bytes_per_token`).
    drafter: u64 = 0,
    pool_room: u64 = 0,
    floor: u64 = sdk_bill.PREFILL_RUNTIME_FLOOR_BYTES,
    /// A warm append that grows its restored buffers holds the old ones beside the new until the forward evaluates.
    warm_grow: u64 = 0,
    warm_credit: u64 = 0,
    /// The KV rows the request reserves (`reservedRows`), which the allocator reserves too.
    rows: u64 = 0,

    pub fn gross(p: Price) u64 {
        return (p.kv +| p.rings +| p.state +| p.checkpoints +| p.snapshot +| p.verify_snapshot +| p.working_set +| p.drafter +| p.pool_room +|
            p.floor +| p.warm_grow) -| p.warm_credit;
    }

    pub fn total(p: Price) u64 {
        return p.gross() *| 5 / 4;
    }

    /// What one forward needs beside the persistent terms, at the 5/4 margin: the load-time chunk pin's reserve.
    pub fn transient(p: Price) u64 {
        return (p.rings +| p.working_set +| p.pool_room +| p.floor) *| 5 / 4;
    }

    /// What a session holds once its prompt is in, unmargined: the hot cache's and the context bar's session bytes.
    pub fn persistent(p: Price) u64 {
        return p.kv +| p.rings +| p.state +| p.checkpoints +| p.snapshot;
    }
};

/// The plugin's rates at one KV width, and the layers its rings span.
const Rates = struct {
    b: *const @import("../plugin/config.zig").Binding,
    bits: u8,
    kv_per_token: u64,
    ring_row: u64,
    sliding_layers: u64,
    prefill: @FieldType(abi.Bill, "prefill_bytes"),
    groups: [abi.max_row_groups]abi.RowGroup = @splat(.{}),
    group_count: usize = 0,

    /// The plugin's own row stores at `tokens` reserved tokens: each group's `capacityFor(ceil(tokens / ratio))` rows
    /// times its row bytes (`Bill.row_groups`).
    fn groupBytes(r: Rates, tokens: u64) u64 {
        var sum: u64 = 0;
        for (r.groups[0..r.group_count]) |g| sum +|= groupRows(g, tokens) *| g.row_bytes;
        return sum;
    }

    /// The largest one store's buffer of any group at `tokens`: what stands beside a store's grow.
    fn largestStore(r: Rates, tokens: u64) u64 {
        var most: u64 = 0;
        for (r.groups[0..r.group_count]) |g| most = @max(most, groupRows(g, tokens) *| g.row_bytes / @max(g.stores, 1));
        return most;
    }

    /// One copy of the slot's state at position `p` (`Bill.ssm_checkpoint` at `Shape.context` = p).
    fn stateAt(r: Rates, p: u64) u64 {
        var bill: abi.Bill = .{};
        r.b.table.bill(&r.b.parsed, &.{ .context = p, .kv_bits = r.bits }, &bill);
        return bill.ssm_checkpoint;
    }

    /// One forward of `chunk` rows whose keys end at `seq`; a bill without the hook has none beyond the floor.
    fn workingSet(r: Rates, seq: u64, chunk: u64) u64 {
        const f = r.prefill orelse return 0;
        return f(&r.b.parsed, seq, @intCast(@min(chunk, std.math.maxInt(u32))), r.bits, 0);
    }
};

/// `Shape.kv_bits` for the engine's KV width (16 = the activation dtype, 0 in the ABI).
fn shapeBits(kv_bits: u64) u8 {
    return if (kv_bits >= 16) 0 else @intCast(kv_bits);
}

fn ratesOf(config: *const ModelConfig, kv_bits: u64) Rates {
    const b = config.plugin.?;
    const t = b.billTerms();
    var r: Rates = .{ .b = b, .bits = shapeBits(kv_bits), .kv_per_token = t.kv_per_token, .ring_row = t.ring_row_bytes, .sliding_layers = @max(t.sliding_layers, 1), .prefill = t.prefill_bytes, .groups = t.row_groups, .group_count = t.row_group_count };
    if (r.bits != 0) {
        // A quantized cache's rates are the plugin's at that width: the engine never rescales a plugin rate.
        var bill: abi.Bill = .{};
        b.table.bill(&b.parsed, &.{ .context = abi.stream_room_cell, .kv_bits = r.bits }, &bill);
        r.kv_per_token = bill.kv_per_token;
        r.ring_row = bill.fixed_slot_bytes;
        const groups = bill.rowGroups();
        @memcpy(r.groups[0..groups.len], groups);
        r.group_count = groups.len;
    }
    return r;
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

/// The KV capacity a priced request of `seq` prompt tokens and a `max_tokens` reply holds after its prompt, on the
/// server's live context: what a plugin that keeps its own KV is asked to reserve (`AuxHooks.reserve`).
pub fn promptCapacity(config: *const ModelConfig, seq: u64, max_tokens: u64) u64 {
    const ctx = @import("context.zig").getEffectiveContextLength(config);
    const fwd: u64 = @min(promptChunkAt(config, seq), @max(seq, 1));
    return reservedCapacity(reservedRows(seq, max_tokens, fwd, ctx), ctx, fwd);
}

/// The grow limit every request's cache holds (`ForwardCtx.cache.limitGrowth`): the context plus the widest verify.
fn growLimit(ctx: u64) u64 {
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

/// Test seam for `poolRoomNow`: a fixed pool room instead of the machine's reading.
pub var pool_room_override: ?u64 = null;

/// The base pool's room the price bills now (`memory_ceiling.poolRoomNow`).
pub fn poolRoomNow(config: *const ModelConfig) u64 {
    if (pool_room_override) |v| return v;
    var active: usize = 0;
    _ = @import("../../../mlx/ffi.zig").mlx_get_active_memory(&active);
    return @import("../../../host/registry/memory_ceiling.zig").poolRoomNow(config, active);
}

/// The price of `seq` prompt tokens and a `max_tokens` reply at width `chunk` on a server's live memory: admission's
/// and the promise ledger's.
pub fn admissionPrice(config: *const ModelConfig, seq: u64, max_tokens: u64, kv_bits: u64, chunk: u64, warm: WarmPrefix) u64 {
    const ctx = @import("context.zig").getEffectiveContextLength(config);
    return requestPrice(config, .{ .seq = seq, .max_tokens = max_tokens, .kv_bits = kv_bits, .chunk = chunk, .ctx = ctx, .warm = warm, .pool_room = poolRoomNow(config) }).total();
}

/// The price of request `r` on a priced model.
pub fn requestPrice(config: *const ModelConfig, r: Request) Price {
    const t = ratesOf(config, r.kv_bits);
    const fwd: u64 = @min(r.chunk, @max(r.seq, 1));
    const rows = reservedRows(r.seq, r.max_tokens, fwd, r.ctx);
    const cap = reservedCapacity(rows, r.ctx, fwd);
    const reply = rows -| r.seq -| fwd;
    var p: Price = .{ .rows = rows, .pool_room = r.pool_room };
    p.kv = cap *| t.kv_per_token +| t.groupBytes(cap);
    var ring_cap: u64 = 0;
    if (t.ring_row > 0) {
        const keep: u64 = config.plugin.?.parsed.cache.sliding_ring;
        const ring = ringRows(keep, r.seq, fwd, reply);
        ring_cap = ring.cap;
        p.rings = ring.cap *| t.ring_row +| ring.old *| t.ring_row / t.sliding_layers;
    }
    if (r.warm.verify_snapshot) p.verify_snapshot = cap *| t.kv_per_token +| ring_cap *| t.ring_row;
    p.state = t.stateAt(rows);
    p.checkpoints = checkpointBytes(config, t, r.seq, r.warm.matched_tokens, fwd);
    if (keepsSnapshot(config)) p.snapshot = r.seq *| t.kv_per_token +| t.groupBytes(r.seq) +| t.stateAt(r.seq);
    p.working_set = @max(t.workingSet(r.seq, fwd), t.workingSet(r.seq +| reply, verify_rows));
    p.drafter = (r.seq +| @min(r.max_tokens, KVCache.RESERVE_GEN_HEADROOM)) *| config.drafter_ctx_bytes_per_token;
    p.warm_credit = r.warm.creditedRows(rows) *| t.kv_per_token;
    if (r.warm.grows(r.seq)) p.warm_grow = r.warm.capacity_tokens *| t.kv_per_token;
    return p;
}

/// One forward's reserve at width `chunk` over `kv_len` keys (`bills.prefillTransientReserveAtKv` for a priced model).
pub fn transientReserve(config: *const ModelConfig, kv_bits: u64, chunk: u64, kv_len: u64) u64 {
    return requestPrice(config, .{ .seq = @max(kv_len, chunk), .max_tokens = 0, .kv_bits = kv_bits, .chunk = chunk }).transient();
}

/// What a session of `ctx` tokens holds once its prompt is in (`Price.persistent`).
pub fn sessionBytes(config: *const ModelConfig, kv_bits: u64, ctx: u64, chunk: u64) u64 {
    return requestPrice(config, .{ .seq = ctx, .max_tokens = 0, .kv_bits = kv_bits, .chunk = chunk }).persistent();
}

/// What the next prompt chunk of `width` rows at `kv_len` keys costs beyond what is resident: its forward's reserve
/// and the state it adds (the KV is reserved at admission).
pub fn chunkCost(config: *const ModelConfig, kv_bits: u64, width: u64, kv_len: u64) u64 {
    const t = ratesOf(config, kv_bits);
    return transientReserve(config, kv_bits, width, kv_len) +| (t.stateAt(kv_len +| width) -| t.stateAt(kv_len));
}

/// The largest prompt whose price at a reply of one token fits `budget`, at the width `chunk` the sizer bills; 0 when
/// none does. The price grows with the prompt, so a bisection finds it.
pub fn contextFor(config: *const ModelConfig, kv_bits: u64, chunk: u64, budget: u64, cap: u64) u64 {
    const fits = struct {
        fn at(c: *const ModelConfig, bits: u64, w: u64, seq: u64, room: u64) bool {
            return requestPrice(c, .{ .seq = seq, .max_tokens = 1, .kv_bits = bits, .chunk = w }).total() <= room;
        }
    }.at;
    var lo: u64 = 0;
    var hi: u64 = if (cap > 0) cap else 1 << 21;
    if (fits(config, kv_bits, chunk, hi, budget)) return hi;
    while (lo + 1 < hi) {
        const m = lo + (hi - lo) / 2;
        if (fits(config, kv_bits, chunk, m, budget)) lo = m else hi = m;
    }
    return lo;
}

/// One decode KV grow of a slot whose full-attention buffers hold `cap` rows, `used` of them written: the capacity
/// it grows to (`KVCache.capacityFor`) and its price, the new rows times `kv_per_token` plus one layer's old buffer
/// (`layer_old_bytes`), which stands beside the new ones while the engine grows a layer at a time, and on a spec path
/// that snapshots (`snapshots`) the new rows once more for the verify's copy. Null when the next step's rows still fit.
pub const Grow = struct { cap: u64, bytes: u64 };

pub fn growPrice(config: *const ModelConfig, kv_bits: u64, cap: u64, used: u64, reserve_tokens: u64, grow_limit: u64, layer_old_bytes: u64, snapshots: bool) ?Grow {
    const needed = used +| verify_rows;
    if (needed <= cap) return null;
    const t = ratesOf(config, kv_bits);
    const next: u64 = KVCache.capacityFor(@intCast(reserve_tokens), @intCast(grow_limit), @intCast(cap), @intCast(needed));
    const copies: u64 = if (snapshots) 2 else 1;
    // A plugin's own row stores grow by their own counts, one store at a time beside the rest.
    const groups = t.groupBytes(next) -| t.groupBytes(cap);
    const old = @max(layer_old_bytes, if (groups > 0) t.largestStore(cap) else 0);
    return .{ .cap = next, .bytes = (next -| cap) *| t.kv_per_token *| copies +| groups +| old };
}

/// The chunk the engine runs for a `seq`-token prompt (generate/init.zig's, at the prompt's final KV length): an explicit
/// `--prefill-chunk`, else the default, never past `prefillChunkMax`, narrowed so one layer's score sheet stays within
/// `PREFILL_SCORES_BUDGET_BYTES` (`boundedPrefillChunk`). A model that forms no score sheet keeps the base chunk.
pub fn promptChunkAt(config: *const ModelConfig, seq: u64) u32 {
    return @intCast(config.cappedPrefillChunk(prefill_plan.effectivePrefillChunk(
        config.prefillScoreHeadDim(),
        config.num_attention_heads,
        @intCast(seq),
        config.has_sliding_window,
        config.isMoe(),
        config.longCtxGated(),
        config.pinned_prefill_chunk,
    )));
}

/// The kv bits a priced model's own decode KV rows cost at, from its slot's scheme.
pub fn kvBitsOf(scheme: @import("../transformer.zig").KVQuantConfig) u64 {
    return if (scheme.scheme == .off) 16 else scheme.bits;
}

// ── tests ──

const testing = std.testing;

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
    var state: u64 = 0;
    var ws: u64 = 0;
    var groups: []const abi.RowGroup = &.{};
    fn bill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
        out.* = .{ .kv_per_token = kv, .ssm_checkpoint = state, .prefill_bytes = &prefill, .flags = .{ .prices_request = true }, .row_group_count = @intCast(groups.len) };
        @memcpy(out.row_groups[0..groups.len], groups);
    }
    fn prefill(_: *const abi.Parsed, _: u64, _: u32, _: u8, _: u64) callconv(.c) u64 {
        return ws;
    }
    fn config(table: *abi.ModelTable, b: *@import("../plugin/config.zig").Binding) ModelConfig {
        table.* = undefined;
        table.bill = &bill;
        table.cache = &.{};
        b.* = .{ .table = table };
        return .{ .plugin = b };
    }
};

test "growPrice: the new rows at kv_per_token and one layer's old buffer, twice the rows when the verify snapshots" {
    var table: abi.ModelTable = undefined;
    var b: @import("../plugin/config.zig").Binding = undefined;
    const cfg = Probe.config(&table, &b);
    // The next step's rows still fit: no grow.
    try testing.expect(growPrice(&cfg, 16, 1024, 1000, 0, 0, 5000, false) == null);
    const g = growPrice(&cfg, 16, 1024, 1020, 0, 0, 5000, false).?;
    // +25% of 1,024, at least a 256-row step: 1,280 rows.
    try testing.expectEqual(@as(u64, 1280), g.cap);
    try testing.expectEqual(@as(u64, 256 * 1000 + 5000), g.bytes);
    try testing.expectEqual(@as(u64, 2 * 256 * 1000 + 5000), growPrice(&cfg, 16, 1024, 1020, 0, 0, 5000, true).?.bytes);
    // Held to the context's limit (1,100 rows + the verify, rounded to 256).
    try testing.expectEqual(@as(u64, 1280), growPrice(&cfg, 16, 1024, 1020, 0, 1100, 5000, false).?.cap);
}

test "requestPrice: a verify snapshot on the slot's spec path is one more copy of its KV buffers" {
    var table: abi.ModelTable = undefined;
    var b: @import("../plugin/config.zig").Binding = undefined;
    const cfg = Probe.config(&table, &b);
    const l = http_server.launch();
    const saved = l.prefix_cache_capacity;
    defer l.prefix_cache_capacity = saved;
    l.prefix_cache_capacity = 0;
    const plain = requestPrice(&cfg, .{ .seq = 4096, .max_tokens = 1024, .chunk = 512 });
    const snap = requestPrice(&cfg, .{ .seq = 4096, .max_tokens = 1024, .chunk = 512, .warm = .{ .verify_snapshot = true } });
    try testing.expectEqual(@as(u64, 0), plain.verify_snapshot);
    try testing.expectEqual(plain.kv, snap.verify_snapshot);
    try testing.expectEqual(plain.gross() + plain.kv, snap.gross());
}

test "requestPrice: a warm restore credits its resident rows and a warm grow holds its old buffer" {
    var table: abi.ModelTable = undefined;
    var b: @import("../plugin/config.zig").Binding = undefined;
    const cfg = Probe.config(&table, &b);
    const l = http_server.launch();
    const saved = l.prefix_cache_capacity;
    defer l.prefix_cache_capacity = saved;
    l.prefix_cache_capacity = 0;
    const fits = requestPrice(&cfg, .{ .seq = 4096, .max_tokens = 0, .chunk = 512, .warm = .{ .matched_tokens = 3000, .capacity_tokens = 8192, .will_donate = true } });
    try testing.expectEqual(@as(u64, 3000 * 1000), fits.warm_credit);
    try testing.expectEqual(@as(u64, 0), fits.warm_grow);
    const grows = requestPrice(&cfg, .{ .seq = 4096, .max_tokens = 0, .chunk = 512, .warm = .{ .matched_tokens = 3000, .capacity_tokens = 3072, .will_donate = true } });
    try testing.expectEqual(@as(u64, 3072 * 1000), grows.warm_grow);
    // A shared restore is copied whole by its first append: no credit.
    try testing.expectEqual(@as(u64, 0), requestPrice(&cfg, .{ .seq = 4096, .max_tokens = 0, .chunk = 512, .warm = .{ .matched_tokens = 3000, .capacity_tokens = 8192 } }).warm_credit);
}

test "contextFor: the longest prompt whose price fits, the cap when every prompt does, 0 when none does" {
    var table: abi.ModelTable = undefined;
    var b: @import("../plugin/config.zig").Binding = undefined;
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
    var b: @import("../plugin/config.zig").Binding = undefined;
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
    // 21,504 reserved tokens: 21,504 rows at ratio 1, 5,376 at 4, and ceil(168) rounded to one 256-row step at 128.
    const want: u64 = 21_504 * 896 + 5376 * 704 + 256 * 288;
    try testing.expectEqual(want, p.kv);
    // One kv_per_token of 896 + 704 / 4 + 288 / 128 (2.25 truncated to 2) under-bills these rows.
    try testing.expect(21_504 * (896 + 704 / 4 + 288 / 128) < want);
    // A grow past 21,504 tokens to 26,880: each group's new rows, and the largest one store's old buffer beside them.
    const g = growPrice(&cfg, 16, 21_504, 21_504, 0, 0, 0, false).?;
    try testing.expectEqual(@as(u64, 26_880), g.cap);
    try testing.expectEqual(@as(u64, 5376 * 896 + 1536 * 704 + 0 * 288 + 21_504 * 896), g.bytes);
}
