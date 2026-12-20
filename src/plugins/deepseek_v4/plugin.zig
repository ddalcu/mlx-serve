//! DeepSeek-V4-Flash: the module-owned native arch (`deepseek_v4.zig`) behind the model table. Serial, single-flight,
//! the request's state lives on the model, position 0 starts a new one, and the auxiliary snapshot/restore
//! hooks carry prefix reuse through the hot cache (CacheHooks.aux).

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const sdk = @import("../../sdk/root.zig");
const mlx = @import("../../mlx/ffi.zig");
const dsv4 = @import("deepseek_v4.zig");
const bill_mod = @import("bill.zig");
const fixture = @import("fixture.zig");
const Resident = @import("../../sdk/weights/resident.zig").Resident;
const Weights = @import("../../sdk/weights/resident.zig").Weights;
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
    .release_slot = &releaseSlot,
    .activate_slot = &activateSlot,
    .cache = &.{ .layout = &layout, .resume_prompt = &resumePrompt, .state_bytes = &stateBytes, .aux = &aux_hooks },
    .weights = &.{},
};

const Verdict = abi.Verdict;
const gpa = std.heap.c_allocator;

/// Ratio-0 layers keep a sliding window of latents; compressed layers grow their compressed history. Every layer is
/// one shared KV latent of `head_dim`, held by the module, never by the engine's cache.
pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    const c = config.of(p);
    const first: u32 = if (span) |s| s.first else 0;
    const n = @min(if (span) |s| s.count else c.num_hidden_layers, cap);
    for (out[0..n], first..) |*l, li| {
        const ratio = if (li < c.dsv4_n_compress_ratios) c.dsv4_compress_ratios[li] else 0;
        l.* = .{ .kind = if (ratio == 0) .sliding else .full, .window = if (ratio == 0) c.sliding_window else 0, .kv_heads = c.num_key_value_heads, .k_dim = c.head_dim };
    }
    return n;
}

pub const Module = dsv4.Dsv4Model;

/// The module a loaded model runs on (`engines/mlx/plugin/intree.zig`).
pub fn moduleOf(mp: *anyopaque) *Module {
    const m: *Model = @ptrCast(@alignCast(mp));
    return m.mdl;
}

pub const Model = struct {
    cfg: config.Config,
    weights: Weights,
    mdl: *dsv4.Dsv4Model,
    caps: abi.Caps,
    s: mlx.mlx_stream,
    /// The slot whose state is `mdl.dec_state` (0: none claimed it); every
    /// other live slot's waits in `parked`.
    owner: u32 = 0,
    parked: std.AutoHashMapUnmanaged(u32, dsv4.Dsv4DecodeState) = .empty,
    /// Armed prompts whose boundary capture waits for that slot's state to
    /// exist (`auxBeginPrompt` before the position-0 forward creating it).
    /// Kept per slot: an arm for a stateless slot is not another slot's to
    /// consume or lose.
    armed: std.AutoHashMapUnmanaged(u32, []u32) = .empty,
};

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    return loadModel(ctx) catch |e| {
        out.* = switch (e) {
            error.OutOfMemory => Verdict.refuse(.failed, "deepseek_v4: out of memory"),
            error.MissingWeight => Verdict.refuse(.failed, "deepseek_v4: a weight is missing"),
            else => Verdict.refuse(.failed, "deepseek_v4: the pack does not load"),
        };
        return null;
    };
}

fn loadModel(ctx: *const abi.LoadCtx) !*Model {
    const m = try gpa.create(Model);
    errdefer gpa.destroy(m);
    m.cfg = config.of(ctx.parsed).*;
    m.weights = (if (ctx.weights) |w| Resident.take(w) else null) orelse
        try @import("../../sdk/weights/load.zig").loadWeights(std.Io.Threaded.global_single_threaded.io(), gpa, ctx.model_dir.slice());
    errdefer m.weights.deinit();
    m.s = .{ .ctx = ctx.stream.ctx };
    m.caps = ctx.parsed.caps;
    m.owner = 0;
    m.parked = .empty;
    m.armed = .empty;
    var dw = try dsv4.loadDsv4Weights(gpa, &m.cfg, &m.weights);
    errdefer dw.deinit();
    m.mdl = try gpa.create(dsv4.Dsv4Model);
    errdefer gpa.destroy(m.mdl);
    m.mdl.* = try dsv4.initModel(gpa, &m.cfg, dw, m.s);
    return m;
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    var it = m.parked.valueIterator();
    while (it.next()) |st| dsv4.deinitDecodeState(st);
    m.parked.deinit(gpa);
    var arms = m.armed.valueIterator();
    while (arms.next()) |p| gpa.free(p.*);
    m.armed.deinit(gpa);
    m.mdl.deinit();
    gpa.destroy(m.mdl);
    m.weights.deinit();
    gpa.destroy(m);
}

pub fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (!abi.declaresMode(m.caps, f.mode)) return Verdict.refuse(.unsupported, "deepseek_v4: forward mode not declared");
    if (f.capture_layers.len > 0) return Verdict.refuse(.unsupported, "deepseek_v4: no layer capture");
    // Before any forward: a position-0 run would reset the live state for rows nobody reads.
    if (f.want_hidden) return Verdict.refuse(.unsupported, "deepseek_v4: no hidden-state output (embeddings)");
    if (f.slots.len > 1 or f.rows == 0) return Verdict.refuse(.unsupported, "deepseek_v4: one slot's rows at a time");
    if (f.slots.len == 1) activate(m, f.slots.slice()[0]) catch return Verdict.refuse(.failed, "deepseek_v4: out of memory parking a slot state");
    const in = Ids.of(f) catch return Verdict.refuse(.failed, "deepseek_v4: the token ids do not read back");
    defer in.deinit();
    const pos: usize = if (f.positions.len > 0) f.positions.slice()[0] else 0;
    if (pos != 0 and (m.mdl.dec_state == null or m.mdl.dec_state.?.n != pos)) return Verdict.refuse(.failed, "deepseek_v4: the position does not follow the model's state");
    if (f.logits == .all_rows and f.rows > dsv4.prefillSub()) return Verdict.refuse(.too_large, "deepseek_v4: every row's logits past one prefill sub-chunk");
    for (in.host) |t| if (t >= m.cfg.vocab_size) return Verdict.refuse(.failed, "deepseek_v4: token id past the vocabulary");
    // An armed prompt boundary inside this span freezes the state right at
    // it: the run splits there, snapshots, and continues.
    const arm_at: ?usize = blk: {
        if (m.mdl.dec_state) |*st| break :blk st.snap_at;
        break :blk if (m.armed.get(m.owner)) |p| p.len - 1 else null;
    };
    const split_logits: ?mlx.mlx_array = if (arm_at) |at| blk: {
        if (in.host.len == 0 or pos >= at or at >= pos + in.host.len) break :blk null;
        const cut = at - pos;
        const want = f.logits == .all_rows;
        const l1 = run(m, in.host[0..cut], pos, want, in.dev) catch return Verdict.refuse(.failed, "deepseek_v4: the forward failed");
        if (!want) _ = mlx.mlx_array_free(l1);
        const l2 = tail: {
            dsv4.auxSnapshotIfDue(m.mdl, &m.mdl.dec_state.?) catch {
                if (want) _ = mlx.mlx_array_free(l1);
                return Verdict.refuse(.failed, "deepseek_v4: the boundary capture failed");
            };
            const t = run(m, in.host[cut..], at, want, .{}) catch {
                if (want) _ = mlx.mlx_array_free(l1);
                return Verdict.refuse(.failed, "deepseek_v4: the forward failed");
            };
            break :tail t;
        };
        if (!want) break :blk l2;
        defer _ = mlx.mlx_array_free(l1);
        defer _ = mlx.mlx_array_free(l2);
        const parts = [_]mlx.mlx_array{ l1, l2 };
        const vec = mlx.mlx_vector_array_new_data(&parts, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        var cat = mlx.mlx_array_new();
        mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 0, m.s)) catch return Verdict.refuse(.failed, "deepseek_v4: the logits join failed");
        break :blk cat;
    } else null;
    const logits = split_logits orelse run(m, in.host, pos, f.logits == .all_rows, in.dev) catch return Verdict.refuse(.failed, "deepseek_v4: the forward failed");
    if (m.mdl.dec_state) |*st| dsv4.auxSnapshotIfDue(m.mdl, st) catch return Verdict.refuse(.failed, "deepseek_v4: the boundary capture failed");
    if (f.logits == .none) _ = mlx.mlx_array_free(logits) else out.logits = .{ .ctx = logits.ctx };
    return .ok;
}

/// The legacy seam's arms: a new request at position 0; a decode token lazily on the GPU when the state allows it,
/// else on the host; a later chunk extends the state. `all` returns every row's logits (a verify block); `dev` is a
/// device token (one decode row) that stays on the GPU where the lazy arm takes it.
fn run(m: *Model, host_ids: []const u32, pos: usize, all: bool, dev: mlx.mlx_array) !mlx.mlx_array {
    const mdl = m.mdl;
    const vocab: c_int = @intCast(m.cfg.vocab_size);
    if (pos == 0) {
        if (mdl.dec_state) |*ds| dsv4.deinitDecodeState(ds);
        mdl.dec_state = null;
        mdl.dec_state = try dsv4.initDecodeState(mdl, gpa);
        try attachArm(m);
    }
    const st = &mdl.dec_state.?;
    var one: [1]u32 = undefined;
    const lazy = !all and pos != 0 and (dev.ctx != null or host_ids.len == 1) and dsv4.lazyDecodeReady(mdl, st);
    if (lazy) {
        const arr = if (dev.ctx != null) try deviceToken(dev, &.{1}, m.s) else blk: {
            const id: i32 = @intCast(host_ids[0]);
            break :blk mlx.mlx_array_new_data(&id, &[_]c_int{1}, 1, .int32);
        };
        defer _ = mlx.mlx_array_free(arr);
        const lz = try dsv4.decodeStepLazy(mdl, gpa, st, arr);
        defer _ = mlx.mlx_array_free(lz);
        var o = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(o);
        try mlx.check(mlx.mlx_reshape(&o, lz, &[_]c_int{ 1, vocab }, 2, m.s));
        return o;
    }
    const ids = if (dev.ctx != null) blk: {
        one[0] = try hostToken(dev);
        if (one[0] >= m.cfg.vocab_size) return error.TokenPastVocabulary;
        break :blk one[0..];
    } else host_ids;
    const host = if (all)
        try dsv4.extendStateAllLogits(mdl, gpa, st, ids)
    else if (pos == 0)
        try dsv4.prefillIntoState(mdl, gpa, st, ids)
    else if (ids.len == 1)
        try dsv4.decodeStep(mdl, gpa, st, ids[0])
    else
        try dsv4.extendState(mdl, gpa, st, ids);
    defer gpa.free(host);
    const rows: c_int = @intCast(host.len / m.cfg.vocab_size);
    return mlx.mlx_array_new_data(host.ptr, &[_]c_int{ rows, vocab }, 2, .float32);
}

/// A device token id as an int32 array of `shape` (lazy: nothing is evaluated).
pub fn deviceToken(dev: mlx.mlx_array, shape: []const c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r);
    try mlx.check(mlx.mlx_reshape(&r, dev, shape.ptr, shape.len, s));
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_astype(&o, r, .int32, s));
    return o;
}

/// A forward's token ids: one decode row's device token stays on the GPU (`dev`, the pipelined decode's still-lazy
/// sample); any other device ids are read back to the host, as the legacy seam reads them.
pub const Ids = struct {
    host: []const u32,
    dev: mlx.mlx_array = .{ .ctx = null },
    owned: bool = false,

    pub fn of(f: *const abi.Forward) !Ids {
        if (f.ids.ctx == null) return if (f.tokens.len == f.rows) .{ .host = f.tokens.slice() } else error.RowsMismatch;
        const dev: mlx.mlx_array = .{ .ctx = f.ids.ctx };
        if (f.rows == 1 and f.logits != .all_rows) return .{ .host = &.{}, .dev = dev };
        var i32s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(i32s);
        try mlx.check(mlx.mlx_astype(&i32s, dev, .int32, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(i32s));
        const n = mlx.mlx_array_size(i32s);
        if (n != f.rows) return error.RowsMismatch;
        const data = mlx.mlx_array_data_int32(i32s) orelse return error.NoData;
        const host = try gpa.alloc(u32, n);
        for (host, data[0..n]) |*o, id| o.* = @intCast(id);
        return .{ .host = host, .owned = true };
    }

    pub fn deinit(in: Ids) void {
        if (in.owned) gpa.free(in.host);
    }
};

/// A device token id read back to the host (an eval: the arms that need it on the host).
pub fn hostToken(dev: mlx.mlx_array) !u32 {
    var v: i32 = 0;
    try mlx.check(mlx.mlx_array_eval(dev));
    try mlx.check(mlx.mlx_array_item_int32(&v, dev));
    return @intCast(v);
}

/// The tiny pack the conformance suite runs: the oracle's four-layer miniature (every attention arm), trunk only.
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    return .{ .files = try fixture.v4Files(a, 11) };
}

// ── slots (owns_decode_state, one live at a time) ────────────────

fn deinitState(st: *dsv4.Dsv4DecodeState) void {
    dsv4.deinitDecodeState(st);
}

/// Parks the live slot's state; a slot-0 activation leaves the module empty
/// for the next begin_prompt.
fn park(m: *Model) !void {
    var st = m.mdl.dec_state orelse return;
    if (m.owner != 0) {
        try m.parked.put(gpa, m.owner, st);
    } else deinitState(&st);
    m.mdl.dec_state = null;
    m.owner = 0;
}

/// Makes `slot`'s state the module's. A slot new here claims the seat with no
/// state: its prompt at position 0 builds one.
fn activate(m: *Model, slot: u32) !void {
    if (slot == m.owner) return;
    if (slot == 0) {
        try park(m);
        return;
    }
    const mine = m.parked.fetchRemove(slot);
    if (mine == null and m.owner == 0) {
        m.owner = slot;
        return;
    }
    park(m) catch |e| {
        if (mine) |kv| m.parked.putAssumeCapacity(slot, kv.value);
        return e;
    };
    if (mine) |kv| m.mdl.dec_state = kv.value;
    m.owner = slot;
}

fn releaseSlot(mp: *anyopaque, slot: u32) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (slot == m.owner) {
        m.owner = 0;
        if (m.mdl.dec_state) |*st| deinitState(st);
        m.mdl.dec_state = null;
    } else if (m.parked.fetchRemove(slot)) |kv| {
        var st = kv.value;
        deinitState(&st);
    }
    if (m.armed.fetchRemove(slot)) |kv| gpa.free(kv.value);
}

fn activateSlot(mp: *anyopaque, slot: u32) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    activate(m, slot) catch return Verdict.refuse(.failed, "deepseek_v4: out of memory parking a slot's state");
    return .ok;
}

fn liveState(m: *Model, slot: u32) ?*dsv4.Dsv4DecodeState {
    if (slot == m.owner) return if (m.mdl.dec_state) |*st| st else null;
    return m.parked.getPtr(slot);
}

/// Moves the live slot's pending arm onto its state (position-0 creation or
/// a restored one) and fires the capture immediately when the state already
/// stands at the boundary. With no state the arm stays parked by its slot.
fn attachArm(m: *Model) !void {
    const st = &(m.mdl.dec_state orelse return);
    const kv = m.armed.fetchRemove(m.owner) orelse return;
    dsv4.auxArmPrompt(m.mdl, st, kv.value, true) catch |e| {
        m.armed.put(gpa, m.owner, kv.value) catch gpa.free(kv.value);
        return e;
    };
    gpa.free(kv.value);
}

/// `CacheHooks.resume_prompt`: with the auxiliary table on, prefix reuse runs
/// through snapshots (`begin_prompt`/`restore_at`), so this always reports a
/// cold start.
fn resumePrompt(_: *anyopaque, _: u32, _: abi.Span(u32), _: abi.Array) callconv(.c) u64 {
    return 0;
}

/// `CacheHooks.state_bytes`: live and parked states' resident bytes.
fn stateBytes(mp: *anyopaque) callconv(.c) u64 {
    const m: *Model = @ptrCast(@alignCast(mp));
    var bytes: u64 = if (m.mdl.dec_state) |*st| dsv4.auxStateBytes(st) else 0;
    var it = m.parked.valueIterator();
    while (it.next()) |st| bytes += dsv4.auxStateBytes(st);
    return bytes;
}

// ── aux hooks (hot prefix cache) ─────────────────────────────────

const aux_hooks = abi.AuxHooks{
    .enabled = &auxEnabled,
    .describe = &auxDescribe,
    .prefix_key = &auxPrefixKey,
    .begin_prompt = &auxBeginPrompt,
    .import_plan = &auxImportPlan,
    .export_arrays = &auxExportArrays,
    .import_arrays = &auxImportArrays,
    .reserve = &auxReserve,
    .commit = &auxCommit,
    .snapshot = &auxSnapshot,
    .restore_at = &auxRestoreAt,
    .slice = &auxSlice,
    .handoff = &auxHandoff,
    .free = &auxFree,
    .bytes = &auxBytes,
};

/// deepseek_v4 is serial and single-instance: auxiliary caching is on for
/// every loaded instance.
fn auxEnabled(_: *anyopaque) callconv(.c) bool {
    return true;
}

fn snapOf(handle: abi.Handle) ?*dsv4.AuxSnap {
    return @ptrCast(@alignCast(handle));
}

fn auxDescribe(_: *anyopaque, handle: abi.Handle, out: *abi.AuxSnapshotInfo) callconv(.c) Verdict {
    const sn = snapOf(handle) orelse return Verdict.refuse(.unsupported, "deepseek_v4: no snapshot to describe");
    if (out.size < @sizeOf(abi.AuxSnapshotInfo)) return Verdict.refuse(.unsupported, "deepseek_v4: snapshot metadata is too short");
    if (sn.n != sn.ids.len) return Verdict.refuse(.failed, "deepseek_v4: snapshot boundary differs from its ids");
    out.* = .{ .n = sn.n, .ids = .of(sn.ids), .prefix_key = dsv4.auxPrefixKey(sn.ids) };
    return .ok;
}

fn auxPrefixKey(_: *anyopaque, ids: abi.Span(u32), _: abi.Array, out: *u64) callconv(.c) Verdict {
    out.* = dsv4.auxPrefixKey(ids.slice());
    return .ok;
}

fn auxBeginPrompt(mp: *anyopaque, slot: u32, prompt: abi.Span(u32), _: abi.Array, restored_at: u64, capture: bool) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (restored_at != 0) {
        const st = liveState(m, slot) orelse return Verdict.refuse(.failed, "deepseek_v4: restored slot has no state");
        if (st.n != restored_at or restored_at >= prompt.len) return Verdict.refuse(.failed, "deepseek_v4: restored position differs from the prompt boundary");
    }
    activate(m, slot) catch |e| return Verdict.named(.failed, @errorName(e));
    if (restored_at == 0) {
        if (m.mdl.dec_state) |*st| deinitState(st);
        m.mdl.dec_state = null;
    }
    if (m.armed.fetchRemove(slot)) |kv| gpa.free(kv.value);
    if (capture and prompt.len >= 2) {
        const p = gpa.dupe(u32, prompt.slice()) catch |e| return Verdict.named(.failed, @errorName(e));
        m.armed.put(gpa, slot, p) catch |e| {
            gpa.free(p);
            return Verdict.named(.failed, @errorName(e));
        };
        attachArm(m) catch |e| return Verdict.named(.failed, @errorName(e));
    }
    return .ok;
}

fn auxReserve(_: *anyopaque, _: u32, _: u64) callconv(.c) Verdict {
    return .ok;
}

fn auxCommit(mp: *anyopaque, slot: u32, len: u64) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    const st = liveState(m, slot) orelse return Verdict.refuse(.failed, "deepseek_v4: no live slot to commit");
    if (len != st.n and (st.snap == null or st.snap.?.n != len)) return Verdict.refuse(.unsupported, "deepseek_v4: commit requires a completed boundary");
    return .ok;
}

fn auxSnapshot(mp: *anyopaque, slot: u32, out: *abi.Handle) callconv(.c) Verdict {
    out.* = null;
    const m: *Model = @ptrCast(@alignCast(mp));
    const st = liveState(m, slot) orelse return .ok;
    if (st.snap) |sn| {
        st.snap = null;
        out.* = sn;
        return .ok;
    }
    // An armed prompt that stopped before its boundary hands over where it
    // got to, keyed by the armed ids up to that point.
    const at = st.snap_at orelse return .ok;
    if (st.n == 0 or st.n >= at) return .ok;
    const sn = dsv4.snapAux(m.mdl, st, st.snap_ids[0..st.n], st.alloc) catch |e| return Verdict.named(.failed, @errorName(e));
    out.* = sn;
    return .ok;
}

fn auxRestoreAt(mp: *anyopaque, slot: u32, handle: abi.Handle, pos: u64) callconv(.c) Verdict {
    const sn = snapOf(handle) orelse return Verdict.refuse(.unsupported, "deepseek_v4: no snapshot to restore");
    if (pos != sn.n or sn.n != sn.ids.len) return Verdict.refuse(.unsupported, "deepseek_v4: restore requires the snapshot's exact position");
    const m: *Model = @ptrCast(@alignCast(mp));
    var fresh = dsv4.stateFromAux(m.mdl, sn, gpa) catch |e| return Verdict.named(.failed, @errorName(e));
    activate(m, slot) catch |e| {
        dsv4.deinitDecodeState(&fresh);
        return Verdict.named(.failed, @errorName(e));
    };
    if (m.mdl.dec_state) |*old| deinitState(old);
    m.mdl.dec_state = fresh;
    if (m.armed.get(m.owner)) |p| {
        // An arm whose boundary is exactly this restore adopts the snapshot
        // it landed on instead of capturing the same rows a second time.
        if (p.len - 1 == fresh.n and std.mem.eql(u32, p[0 .. p.len - 1], sn.ids)) {
            const ids = fresh.alloc.dupe(u32, sn.ids) catch |e| return Verdict.named(.failed, @errorName(e));
            _ = m.armed.fetchRemove(m.owner);
            gpa.free(p);
            fresh.snap_ids = ids;
            fresh.snap_at = fresh.n;
            sn.refs += 1;
            fresh.snap = sn;
            return .ok;
        }
    }
    attachArm(m) catch |e| return Verdict.named(.failed, @errorName(e));
    return .ok;
}

fn auxSlice(_: *anyopaque, handle: abi.Handle, len: u64, out: *abi.Handle) callconv(.c) Verdict {
    out.* = null;
    const sn = snapOf(handle) orelse return Verdict.refuse(.unsupported, "deepseek_v4: no snapshot to slice");
    if (len != sn.n) return Verdict.refuse(.unsupported, "deepseek_v4: a snapshot only restores whole (compressor rings keep no shorter boundary)");
    sn.refs += 1;
    out.* = sn;
    return .ok;
}

fn auxHandoff(mp: *anyopaque, from: u32, to: u32) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (to == 0 or to == m.owner or m.parked.contains(to)) return Verdict.refuse(.busy, "deepseek_v4: handoff destination is in use");
    if (liveState(m, from) == null) return Verdict.refuse(.failed, "deepseek_v4: handoff source has no state");
    if (from == m.owner) {
        m.owner = to;
        return .ok;
    }
    m.parked.ensureUnusedCapacity(gpa, 1) catch |e| return Verdict.named(.failed, @errorName(e));
    const kept = m.parked.fetchRemove(from).?.value;
    m.parked.putAssumeCapacity(to, kept);
    return .ok;
}

fn auxFree(_: *anyopaque, handle: abi.Handle) callconv(.c) void {
    const sn = snapOf(handle) orelse return;
    dsv4.unrefAuxSnap(sn);
}

fn auxBytes(_: *anyopaque, handle: abi.Handle) callconv(.c) u64 {
    const sn = snapOf(handle) orelse return 0;
    return sn.bytes();
}

fn auxImportPlan(_: *anyopaque, _: abi.Str, out: *u64) callconv(.c) Verdict {
    out.* = 0;
    return Verdict.refuse(.unsupported, "deepseek_v4: no disk tier for auxiliary snapshots");
}

fn auxExportArrays(_: *anyopaque, _: abi.Handle, out: *abi.AuxExport) callconv(.c) Verdict {
    if (out.size < @sizeOf(abi.AuxExport)) return Verdict.refuse(.unsupported, "deepseek_v4: export storage is too short");
    out.tensor_len = 0;
    out.names_len = 0;
    out.header_len = 0;
    return Verdict.refuse(.unsupported, "deepseek_v4: no disk tier for auxiliary snapshots");
}

fn auxImportArrays(_: *anyopaque, _: abi.Span(u32), _: abi.Str, _: abi.Span(abi.AuxTensor), out: *abi.Handle) callconv(.c) Verdict {
    out.* = null;
    return Verdict.refuse(.unsupported, "deepseek_v4: no disk tier for auxiliary snapshots");
}

// ── tests ──

test {
    _ = config;
    _ = bill_mod;
    _ = fixture;
    _ = @import("contract.zig");
    _ = @import("contract_kit.zig");
}
