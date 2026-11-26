//! The request price's contract, one test per way a price went wrong: a fixture plugin whose Bill sets
//! `BillFlags.prices_request`, priced through the entry points admission, the reserve, the sizer and the chunk pin
//! call. Each moves one Bill rate and asserts what the price does with it.

const std = @import("std");
const testing = std.testing;
const abi = @import("../../../abi/plugin.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const plugin_config = @import("../plugin/config.zig");
const http_server = @import("../../../host/http/server.zig");
const memory_ceiling = @import("../../../host/registry/memory_ceiling.zig");
const bills = @import("bills.zig");
const admission_chunk = @import("prefill_chunk.zig");
const generate_chunk = @import("../generate/prefill_chunk.zig");
const context = @import("context.zig");
const admit = @import("admit.zig");

const WarmPrefix = bills.WarmPrefix;
const verify_rows: u64 = @import("../generate/init.zig").verify_rows_max;
const gb: u64 = 1 << 30;

/// The rates the fixture's Bill gives; 0 = none.
const Fx = struct {
    kv: u64 = 0,
    /// `kv_per_token` at `Shape.kv_bits` 8.
    kv8: u64 = 0,
    ring: u64 = 0,
    state: u64 = 0,
    ws: u64 = 0,
    verify_ws: u64 = 0,
    /// The first `sliding` layers are sliding, the rest full.
    sliding: u32 = 0,
    /// `Bill.prefill_chunk`: the width the plugin serves at (0 = the engine's rule).
    chunk: u32 = 0,
};

fn fxOf(p: *const abi.Parsed) *const Fx {
    return @ptrCast(@alignCast(p.private.?));
}

fn bill(p: *const abi.Parsed, shape: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    const f = fxOf(p);
    out.* = .{
        .kv_per_token = if (shape.kv_bits == 8) f.kv8 else f.kv,
        .fixed_slot_bytes = f.ring,
        .ssm_checkpoint = f.state,
        .prefill_chunk = f.chunk,
        .prefill_bytes = if (f.ws > 0) &prefill else null,
        // `BillFlags.prices_request`, bit 5 of the flag word.
        .flags = @bitCast(@as(u32, 1 << 5)),
    };
    // A decode or verify forward's working set (`Bill.decode_bytes`); a Bill from before it has no such field.
    if (comptime @hasField(abi.Bill, "decode_bytes")) {
        if (f.verify_ws > 0) out.decode_bytes = &decode;
    }
}

fn prefill(p: *const abi.Parsed, _: u64, _: u32, _: u8, _: u64) callconv(.c) u64 {
    return fxOf(p).ws;
}

fn decode(p: *const abi.Parsed, _: u64, rows: u32, _: u8) callconv(.c) u64 {
    return if (rows == verify_rows) fxOf(p).verify_ws else 0;
}

/// The fixture's layers, each one bf16 KV head as wide as its rate makes it: the full layers' rows sum to `kv`, the
/// ring layers' to `ring`, as conformance checks a priced plugin's layout (no head where the rate is 0).
fn layout(p: *const abi.Parsed, _: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    const f = fxOf(p);
    const n = @min(p.shell.num_hidden_layers, cap);
    const rings: u32 = if (p.cache.sliding_ring > 0) f.sliding else 0;
    const full_dim: u32 = @intCast(f.kv / (@as(u64, n - rings) * 4));
    const ring_dim: u32 = if (rings > 0) @intCast(f.ring / (@as(u64, rings) * 4)) else 0;
    for (out[0..n], 0..) |*o, i| {
        const sliding = i < f.sliding;
        const dim = if (sliding and rings > 0) ring_dim else full_dim;
        o.* = .{ .kind = if (sliding) .sliding else .full, .window = if (sliding) 128 else 0, .kv_heads = @intFromBool(dim > 0), .k_dim = dim, .v_dim = dim };
    }
    return n;
}

const hooks: abi.CacheHooks = .{ .layout = &layout };
const aux_fake: abi.AuxHooks = undefined;
const hooks_aux: abi.CacheHooks = .{ .layout = &layout, .aux = &aux_fake };

/// What the fixture's shell and caps say beside its rates.
const Shape = struct {
    model_type: []const u8 = "row_fixture",
    long_ctx: bool = false,
    ssm_entries: u32 = 0,
    sliding_ring: u32 = 0,
    aux: bool = false,
    top_k: u32 = 0,
    moe_intermediate: u32 = 0,
};

/// One fixture model: its table, binding and the adapted config admission reads.
const Rig = struct {
    fx: Fx,
    table: abi.ModelTable,
    b: plugin_config.Binding,
    cfg: model_mod.ModelConfig,

    fn init(r: *Rig, fx: Fx, sh: Shape) void {
        r.fx = fx;
        r.table = .{ .name = .of("row_fixture"), .claims = undefined, .parse = undefined, .free_parsed = undefined, .bill = &bill, .load = undefined, .unload = undefined, .forward = undefined, .cache = if (sh.aux) &hooks_aux else &hooks, .weights = undefined };
        var p: abi.Parsed = .{};
        p.caps.long_ctx = sh.long_ctx;
        p.shell = .{ .vocab_size = 64, .hidden_size = 512, .intermediate_size = 1024, .num_hidden_layers = 8, .num_attention_heads = 8, .num_key_value_heads = 1, .head_dim = 256, .num_experts_per_tok = sh.top_k, .moe_intermediate_size = sh.moe_intermediate, .max_position_embeddings = 1 << 20, .context_cap = 1 << 20, .model_type = .of(sh.model_type) };
        p.cache.sliding_ring = sh.sliding_ring;
        p.cache.ssm_state.entries = sh.ssm_entries;
        p.private = &r.fx;
        r.b = .{ .table = &r.table, .parsed = p, .outside = true };
        r.cfg = plugin_config.adapted(&r.b);
        // A pinned context and chunk: no request here re-sizes the model.
        r.cfg.pinned_context = 1 << 20;
        r.cfg.pinned_prefill_chunk = 512;
    }

    fn need(r: *const Rig, seq: u64, max_tokens: u32, kv_bits: u64, chunk: u64, warm: WarmPrefix) u64 {
        return admission_chunk.prefillNeededAtChunk(&r.cfg, seq, max_tokens, kv_bits, chunk, warm);
    }
};

/// The launch and machine the rows run on: no prefix cache unless asked (no checkpoint, no snapshot), and a working-set
/// limit that binds, so the base pool's room is never priced and the ceiling is fixed.
const Quiet = struct {
    launch: struct { cap: u32, stride: u32, max: u32, ram: bool },
    machine: memory_ceiling.Overrides,

    fn on(cache: bool) Quiet {
        const l = http_server.launch();
        const o = memory_ceiling.overrides();
        const q: Quiet = .{ .launch = .{ .cap = l.prefix_cache_capacity, .stride = l.ssm_checkpoint_stride, .max = l.ssm_checkpoint_max, .ram = l.prefix_cache_ram_enabled }, .machine = o.* };
        l.prefix_cache_capacity = if (cache) 32 else 0;
        l.ssm_checkpoint_stride = 256;
        l.ssm_checkpoint_max = 16;
        l.prefix_cache_ram_enabled = true;
        o.static_ceiling = 100 * gb;
        o.machine_free = .{ .idle = 400 * gb, .request = 400 * gb };
        return q;
    }
    fn off(q: Quiet) void {
        const l = http_server.launch();
        l.prefix_cache_capacity = q.launch.cap;
        l.ssm_checkpoint_stride = q.launch.stride;
        l.ssm_checkpoint_max = q.launch.max;
        l.prefix_cache_ram_enabled = q.launch.ram;
        memory_ceiling.overrides().* = q.machine;
    }
};

/// `a` and `b` agree to the 5/4 margin's rounding.
fn expectNear(want: u64, got: u64) !void {
    const d = if (want > got) want - got else got - want;
    if (d > 2) {
        std.debug.print("want {d}, got {d}\n", .{ want, got });
        return error.TestExpectedEqual;
    }
}

/// The engine's write-input term (`Price.write_inputs`) for the fixture's 8 layers of one bf16 head whose rate is
/// `kv`, a forward of `fwd` rows, and `bits` (0 = dense) for the store.
fn writeInputs(kv: u64, fwd: u64, bits: u8) u64 {
    const kit = @import("../../../sdk/bill/alloc.zig");
    const dim = kv / 32;
    var per = kit.kvLayerBytes(1, dim, dim, fwd, .{});
    if (bits != 0) per += kit.kvLayerBytes(1, dim, dim, fwd, .{ .bits = bits });
    return 8 * per;
}

const seq_256k: u64 = 262_144;
const reply_1k: u32 = 1024;

/// The KV capacity rows a request of `seq` tokens and `reply` reserves at width `fwd` under a 1M context: prompt,
/// reply and one chunk, rounded up to 256 rows.
fn reservedCap(seq: u64, reply: u64, fwd: u64) u64 {
    const rows = seq + @min(reply, 8192) + fwd;
    return (rows + 255) / 256 * 256;
}

test "price: a priced plugin's kv_per_token, not the shell's generic width, prices its KV rows" {
    const q = Quiet.on(false);
    defer q.off();
    var a: Rig = undefined;
    a.init(.{}, .{});
    var b: Rig = undefined;
    b.init(.{ .kv = 33_792 }, .{});
    const d = b.need(seq_256k, reply_1k, 16, 512, .{}) -| a.need(seq_256k, reply_1k, 16, 512, .{});
    // The KV rows, and the write inputs a forward of 512 rows leaves alive (none on the fixture without KV).
    try expectNear((reservedCap(seq_256k, reply_1k, 512) * 33_792 + writeInputs(33_792, 512, 0)) * 5 / 4, d);
}

test "price: the slot's live state is one ssm_checkpoint copy" {
    const q = Quiet.on(false);
    defer q.off();
    var a: Rig = undefined;
    a.init(.{ .kv = 1024 }, .{});
    var b: Rig = undefined;
    b.init(.{ .kv = 1024, .state = 400 << 20 }, .{});
    try expectNear((400 << 20) * 5 / 4, b.need(seq_256k, reply_1k, 16, 512, .{}) -| a.need(seq_256k, reply_1k, 16, 512, .{}));
}

test "price: the prompt's checkpoints are each one more state copy" {
    const q = Quiet.on(true);
    defer q.off();
    var a: Rig = undefined;
    a.init(.{ .kv = 1024 }, .{ .ssm_entries = 8 });
    var b: Rig = undefined;
    b.init(.{ .kv = 1024, .state = 64 << 20 }, .{ .ssm_entries = 8 });
    const d = b.need(seq_256k, reply_1k, 16, 512, .{}) -| a.need(seq_256k, reply_1k, 16, 512, .{});
    // The live copy and the 16 checkpoints a 256K prompt keeps.
    try expectNear(17 * (64 << 20) * 5 / 4, d);
}

test "price: ring rows are the engine's, keep plus a chunk at least, times the ring row bytes" {
    const q = Quiet.on(false);
    defer q.off();
    var a: Rig = undefined;
    a.init(.{ .kv = 1024 }, .{ .sliding_ring = 2560 });
    var b: Rig = undefined;
    b.init(.{ .kv = 1024, .ring = 69_120, .sliding = 4 }, .{ .sliding_ring = 2560 });
    const d = b.need(16_384, reply_1k, 16, 4096, .{}) -| a.need(16_384, reply_1k, 16, 4096, .{});
    try testing.expect(d >= (2560 + 4096) * 69_120 * 5 / 4);
    // One old ring stands beside the new rings while they grow: more than the rings alone, less than twice.
    try testing.expect(d < 2 * (2560 + 4096 + 8192) * 69_120 * 5 / 4);
}

test "price: one forward's working set is the plugin's prefill_bytes" {
    const q = Quiet.on(false);
    defer q.off();
    var a: Rig = undefined;
    a.init(.{ .kv = 1024 }, .{});
    var b: Rig = undefined;
    b.init(.{ .kv = 1024, .ws = 3 * gb }, .{});
    try expectNear(3 * gb * 5 / 4, b.need(seq_256k, reply_1k, 16, 512, .{}) -| a.need(seq_256k, reply_1k, 16, 512, .{}));
}

test "price: the decode-time copies at the verify rows are priced, the larger of the two forwards" {
    const q = Quiet.on(false);
    defer q.off();
    var a: Rig = undefined;
    a.init(.{ .kv = 1024, .ws = gb }, .{});
    var b: Rig = undefined;
    b.init(.{ .kv = 1024, .ws = gb, .verify_ws = 2 * gb }, .{});
    // The decode class (2 GiB at the verify rows) passes the prompt class (1 GiB and the runtime floor): the price holds
    // the larger.
    try expectNear((2 * gb - gb - bills.PREFILL_RUNTIME_FLOOR_BYTES - writeInputs(1024, 512, 0)) * 5 / 4, b.need(seq_256k, reply_1k, 16, 512, .{}) -| a.need(seq_256k, reply_1k, 16, 512, .{}));
}

test "price: the shell's generic MoE and dequant widths do not move a priced request" {
    const q = Quiet.on(false);
    defer q.off();
    var a: Rig = undefined;
    a.init(.{ .kv = 33_792, .ws = gb }, .{});
    var b: Rig = undefined;
    b.init(.{ .kv = 33_792, .ws = gb }, .{ .top_k = 16, .moe_intermediate = 4096 });
    try testing.expectEqual(a.need(16_384, reply_1k, 16, 4096, .{}), b.need(16_384, reply_1k, 16, 4096, .{}));
}

test "price: the price does not depend on the shell's model_type" {
    const q = Quiet.on(false);
    defer q.off();
    var neutral: Rig = undefined;
    neutral.init(.{ .kv = 26_624, .state = 1 << 20, .ws = gb }, .{ .long_ctx = true });
    const want = neutral.need(131_072, reply_1k, 16, 8192, .{});
    // arch-scan-exempt: names whose engine branches a priced config must not take.
    for ([_][]const u8{ "qwen4_exp", "glm5_next", "deepseek_v4", "deepseek_v41", "mimo_v2" }) |name| {
        var named: Rig = undefined;
        named.init(.{ .kv = 26_624, .state = 1 << 20, .ws = gb }, .{ .long_ctx = true, .model_type = name });
        try testing.expectEqual(want, named.need(131_072, reply_1k, 16, 8192, .{}));
    }
}

test "price: prefill_score_width 0 means no score sheet, so the chunk is never narrowed for one" {
    var r: Rig = undefined;
    r.init(.{ .kv = 33_792 }, .{});
    try testing.expectEqual(@as(u32, 0), r.cfg.prefillScoreHeadDim());
}

test "price: the load-time chunk pin's reserve is the price's transient terms" {
    const q = Quiet.on(false);
    defer q.off();
    var a: Rig = undefined;
    a.init(.{ .kv = 33_792, .ws = gb }, .{});
    var b: Rig = undefined;
    b.init(.{ .kv = 33_792, .ws = gb }, .{ .top_k = 16, .moe_intermediate = 4096 });
    // The working set, the runtime floor and the write inputs of a 4,096-row forward, at the 5/4 margin: no KV, no
    // generic envelope over the shell.
    try expectNear((gb + bills.PREFILL_RUNTIME_FLOOR_BYTES + writeInputs(33_792, 4096, 0)) * 5 / 4, bills.prefillTransientReserve(&a.cfg, 16, 4096));
    try testing.expectEqual(bills.prefillTransientReserve(&a.cfg, 16, 4096), bills.prefillTransientReserve(&b.cfg, 16, 4096));
}

test "price: a priced request reserves its reply headroom at every prompt length" {
    var r: Rig = undefined;
    r.init(.{ .kv = 33_792 }, .{});
    try testing.expectEqual(@as(u64, seq_256k + reply_1k + 512), generate_chunk.reservedPrefillTokens(&r.cfg, seq_256k, reply_1k, 512));
    // Under 32,768 tokens and without max_tokens: the bounded 8,192-token headroom.
    try testing.expectEqual(@as(u64, 4096 + 8192 + 4096), generate_chunk.reservedPrefillTokens(&r.cfg, 4096, std.math.maxInt(u32) / 4, 4096));
}

test "price: a plugin that keeps its own prefix-cache snapshot is priced one KV copy and one state copy at the prompt" {
    const q = Quiet.on(true);
    defer q.off();
    var a: Rig = undefined;
    a.init(.{ .kv = 24_576, .state = 1 << 20 }, .{});
    var b: Rig = undefined;
    b.init(.{ .kv = 24_576, .state = 1 << 20 }, .{ .aux = true });
    const d = b.need(seq_256k, reply_1k, 16, 8192, .{}) -| a.need(seq_256k, reply_1k, 16, 8192, .{});
    try expectNear((seq_256k * 24_576 + (1 << 20)) * 5 / 4, d);
}

test "price: a quantized cache is priced from the layout at the engine's affine scheme for that width, never a rescaled rate" {
    const q = Quiet.on(false);
    defer q.off();
    const alloc = @import("../../../sdk/bill/alloc.zig");
    var a: Rig = undefined;
    a.init(.{}, .{});
    // 8 layers of one 1,056-wide head: packed rows and a scale and a bias every 64, the plugin's rate at 8 bits.
    const q8: alloc.KvStore = .{ .bits = 8 };
    var b: Rig = undefined;
    b.init(.{ .kv = 33_792, .kv8 = 8 * alloc.kvLayerRowBytes(1, 1056, 1056, q8) }, .{});
    const cap = reservedCap(seq_256k, reply_1k, 512);
    // Each scale and bias buffer is 547.2 pages at this capacity, so 548: the rate alone under-prices it.
    const want = 8 * alloc.kvLayerBytes(1, 1056, 1056, cap, q8);
    try testing.expect(want > cap * b.fx.kv8);
    // And the write inputs: the bf16 rows and the quantized rows of a 512-row forward.
    try expectNear((want + writeInputs(33_792, 512, 8)) * 5 / 4, b.need(seq_256k, reply_1k, 8, 512, .{}) -| a.need(seq_256k, reply_1k, 8, 512, .{}));
}

test "price: the per-request ladder prices each rung with the price" {
    const q = Quiet.on(false);
    defer q.off();
    const saved = admission_chunk.per_request_chunk_override;
    defer admission_chunk.per_request_chunk_override = saved;
    admission_chunk.per_request_chunk_override = true;
    var r: Rig = undefined;
    r.init(.{ .kv = 24_576, .ws = gb }, .{ .long_ctx = true, .top_k = 16, .moe_intermediate = 4096 });
    // The price at the 8192 rung: its KV rows, its working set and the floor. The shell's MoE width is not in it.
    const price = (reservedCap(131_072, reply_1k, 8192) * 24_576 + gb + bills.PREFILL_RUNTIME_FLOOR_BYTES) * 5 / 4;
    const chosen = admission_chunk.chooseRequestPrefillChunk(&r.cfg, 131_072, reply_1k, 16, price * (100 + admission_chunk.PREFILL_WIDE_RUNG_MARGIN_PCT) / 100, 512, 0, .{});
    try testing.expect(chosen >= 8192);
}

test "price: the bill the connection thread checks is the price" {
    const q = Quiet.on(false);
    defer q.off();
    var a: Rig = undefined;
    a.init(.{}, .{});
    var b: Rig = undefined;
    b.init(.{ .kv = 33_792 }, .{});
    const da = admit.prefillAdmissionBill(&a.cfg, seq_256k, reply_1k, null, null, .{}).needed;
    const db = admit.prefillAdmissionBill(&b.cfg, seq_256k, reply_1k, null, null, .{}).needed;
    try testing.expect(db -| da >= seq_256k * 33_792 * 5 / 4);
}

test "price: the auto-context sizer never advertises a prompt whose price passes the ceiling" {
    const q = Quiet.on(false);
    defer q.off();
    // The working set binds (free RAM is plenty), so the ceiling is this limit.
    memory_ceiling.overrides().static_ceiling = 20 * gb;
    var r: Rig = undefined;
    r.init(.{ .kv = 65_536 }, .{});
    r.cfg.pinned_context = 0;
    const ctx: u64 = context.computeMemoryContext(&r.cfg);
    // KV and the runtime floor are the fixture's whole price.
    const price = (reservedCap(ctx, 1, 512) * 65_536 + bills.PREFILL_RUNTIME_FLOOR_BYTES) * 5 / 4;
    try testing.expect(price <= 20 * gb);
}

test "price: a declared chunk width is served whenever its price fits, stepped down only when it does not, never above" {
    const q = Quiet.on(false);
    defer q.off();
    var r: Rig = undefined;
    r.init(.{ .kv = 1024, .ws = gb, .chunk = 2048 }, .{});
    const seq: u64 = 100_000;
    const at2048 = r.need(seq, reply_1k, 16, 2048, .{});
    const at1024 = r.need(seq, reply_1k, 16, 1024, .{});
    try testing.expect(at1024 < at2048);
    // Fits at the declared width: that width, not a wider rung however much room there is.
    try testing.expectEqual(@as(u32, 2048), admission_chunk.chooseRequestPrefillChunk(&r.cfg, seq, reply_1k, 16, at2048, 512, 0, .{}));
    try testing.expectEqual(@as(u32, 2048), admission_chunk.chooseRequestPrefillChunk(&r.cfg, seq, reply_1k, 16, 1 << 50, 512, 0, .{}));
    // One byte short at 2048: the widest rung below it that fits.
    try testing.expectEqual(@as(u32, 1024), admission_chunk.chooseRequestPrefillChunk(&r.cfg, seq, reply_1k, 16, at2048 - 1, 512, 0, .{}));
    try testing.expect(at1024 <= at2048 - 1);
    // An operator's width never raises it.
    try testing.expectEqual(@as(u32, 2048), admission_chunk.chooseRequestPrefillChunk(&r.cfg, seq, reply_1k, 16, 1 << 50, 512, 8192, .{}));
    // The forward runs the chosen width verbatim.
    try testing.expectEqual(@as(usize, 2048), @import("../generate/prefill_chunk.zig").servedPrefillChunk(&r.cfg, seq, 2048));
}

test "price: the load pin takes a declared width without the quarter-of-remaining cap, and steps down only when it does not fit" {
    const q = Quiet.on(false);
    defer q.off();
    var r: Rig = undefined;
    r.init(.{ .kv = 1024, .ws = gb, .chunk = 2048 }, .{});
    const reserve2048 = bills.prefillTransientReserve(&r.cfg, 16, 2048);
    const reserve1024 = bills.prefillTransientReserve(&r.cfg, 16, 1024);
    try testing.expect(reserve1024 < reserve2048);
    // Room for the declared width, though far more than a quarter of it: the declared width.
    try testing.expectEqual(@as(u32, 2048), admission_chunk.resolvePrefillChunk(&r.cfg, 16, reserve2048, 0, 0, 0));
    try testing.expectEqual(@as(u32, 1024), admission_chunk.resolvePrefillChunk(&r.cfg, 16, reserve2048 - 1, 0, 0, 0));
    // Without a declared width the engine's rule holds: a quarter of the room caps the reserve.
    var plain: Rig = undefined;
    plain.init(.{ .kv = 1024, .ws = gb }, .{});
    const got = admission_chunk.resolvePrefillChunk(&plain.cfg, 16, reserve2048, 0, 0, 0);
    try testing.expect(bills.prefillTransientReserve(&plain.cfg, 16, got) <= reserve2048 / 4 or got == admission_chunk.PREFILL_CHUNK_LADDER[admission_chunk.PREFILL_CHUNK_LADDER.len - 1]);
    try testing.expect(got < 2048);
}
