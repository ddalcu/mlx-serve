//! DeepSeek-V4.1-Flash: the module-owned native arch (`deepseek_v41.zig`) and its vision tower behind the model table.
//! One state per slot: the module runs the active one (`dec_state`), the others wait here, and plain decode tokens of
//! several slots run as one batch (`extendBatched`). Prompt captures transfer to the engine's prefix cache.
//! A streamed pack's routed experts come from the bank its outside quant plugin streams (`sdk/quant/outside.zig`), or
//! a plain MLX pack's own shards (`sdk/weights/streamed.zig`).

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const sdk = @import("../../sdk/root.zig");
const mlx = @import("../../mlx/ffi.zig");
const dsv41 = @import("deepseek_v41.zig");
const media = @import("media.zig");
const bill_mod = @import("bill.zig");
const fixture = @import("../deepseek_v4/fixture.zig");
const v4plugin = @import("../deepseek_v4/plugin.zig");
const quant_abi = @import("../../abi/quant.zig");
const Resident = @import("../../sdk/weights/resident.zig").Resident;
const Weights = @import("../../sdk/weights/resident.zig").Weights;
const Layout = @import("../../sdk/quant/native.zig").Layout;
const streamed = @import("../../sdk/weights/streamed.zig");
const outside = @import("../../sdk/quant/outside.zig");
const outside_model = @import("../../sdk/quant/outside_model.zig");
const env = @import("../../env.zig");
const engram_decode = @import("decode/engram_decode.zig");
const flash_attn = @import("prompt/flash_attn.zig");
const scratch_attn = @import("prompt/scratch_attn.zig");
const numerics = @import("numerics.zig");
const ablation = @import("ablation.zig");
const glp_stack = @import("../../sdk/weights/glp.zig");
const dsv41_glp = @import("glp.zig");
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
    .media = &.{ .tower = &media.tower, .prepare = &media.prepare, .placeholder_rows = &media.placeholderRows },
    .spec = &.{ .trunk_weight = &trunkWeight },
    .weights = &.{ .resident_bytes = &residentBytes },
};

const Verdict = abi.Verdict;
const gpa = std.heap.c_allocator;

/// A KV source grows its compressed rows; a compressed layer that is not one reads the last source at or above it;
/// a ratio-0 layer keeps its window. All of it lives in the module's state, never in the engine's cache.
pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    const c = config.of(p);
    const first: u32 = if (span) |s| s.first else 0;
    const n = @min(if (span) |s| s.count else c.num_hidden_layers, cap);
    var source: i16 = -1;
    for (0..first) |li| if ((c.dsv41_kv_sources >> @intCast(li)) & 1 != 0) {
        source = @intCast(li);
    };
    for (out[0..n], first..) |*l, li| {
        const ratio = c.dsv4_compress_ratios[li];
        const own = (c.dsv41_kv_sources >> @intCast(li)) & 1 != 0;
        if (own) source = @intCast(li);
        l.* = if (ratio == 0)
            .{ .kind = .sliding, .window = c.sliding_window, .kv_heads = 1, .k_dim = c.head_dim }
        else
            .{ .kind = .full, .kv_source = if (own) -1 else source, .kv_heads = 1, .k_dim = c.head_dim / ratio };
    }
    return n;
}

pub const Module = dsv41.Dsv41Model;
pub const State = dsv41.State;

/// The module a loaded model runs on (`engines/mlx/plugin/intree.zig`).
pub fn moduleOf(mp: *anyopaque) *Module {
    const m: *Model = @ptrCast(@alignCast(mp));
    return m.mdl;
}

pub const Model = struct {
    cfg: config.Config,
    weights: Weights,
    mdl: *dsv41.Dsv41Model,
    flash_mode: flash_attn.Mode = .off,
    /// The pack whose vision tower the media hook reads for each image.
    vision_dir: ?[:0]u8,
    caps: abi.Caps,
    s: mlx.mlx_stream,
    /// A streamed pack's expert bank, and the prompt positions its slot rows were billed for.
    bank: ?Bank = null,
    bank_context: u64 = 0,
    /// The bank holds fewer slot rows than experts, so it reads from the SSD and plans its rows into the headroom the
    /// prefix cache would also spend.
    bank_streams: bool = false,
    /// The slot whose state is `mdl.dec_state` (0: none claimed it yet, a resumed state or the module's own); every
    /// other live slot's waits in `parked`. Excluded configurations keep the last finished state in `idle`.
    owner: u32 = 0,
    parked: std.AutoHashMapUnmanaged(u32, Kept) = .empty,
    idle: ?Kept = null,
    /// The last id a snapshot was given for the other tensor ranks (`Snap.tp_id`).
    tp_snaps: u64 = 0,
    /// Calibration (`MLX_SERVE_DIAG=dsv41-tap-dir=<dir>`): where each forward's stream tap is written.
    tap_dir: ?[]const u8 = null,
    tap_mode: ablation.TapMode = .prompt,
    probe: ?ablation.probe.LinearProbe = null,
};

/// A state off the module, with its identity (`Dsv41Model.state_gen`).
const Kept = struct {
    st: dsv41.State,
    gen: u64,

    fn deinit(k: *Kept) void {
        k.st.deinit();
    }
};

/// Parks a live slot; excluded configurations retain an unclaimed state for legacy resume.
fn park(m: *Model) !void {
    const st = m.mdl.dec_state orelse return;
    const k: Kept = .{ .st = st, .gen = m.mdl.state_gen };
    if (m.owner != 0) try m.parked.put(gpa, m.owner, k) else if (!auxEnabled(m)) keepIdle(m, k) else {
        var orphan = k;
        orphan.deinit();
        dsv41.tpFree(m.mdl, k.gen);
    }
    m.mdl.dec_state = null;
    m.owner = 0;
}

fn keepIdle(m: *Model, k: Kept) void {
    if (m.idle) |*old| {
        old.deinit();
        dsv41.tpFree(m.mdl, old.gen);
    }
    m.idle = k;
}

/// Makes `slot`'s state the module's. A slot new here claims an unclaimed state (the prompt `resumePrompt` just
/// readied), else starts with none: its prompt at position 0 builds one. Slot 0 parks a live state only for aux.
fn activate(m: *Model, slot: u32) !void {
    if (slot == m.owner) return;
    if (slot == 0) {
        if (auxEnabled(m)) try park(m);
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
    if (mine) |kv| {
        m.mdl.dec_state = kv.value.st;
        m.mdl.state_gen = kv.value.gen;
    }
    m.owner = slot;
}

fn releaseSlot(mp: *anyopaque, slot: u32) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (!auxEnabled(mp)) {
        if (slot == m.owner) {
            m.owner = 0;
            park(m) catch unreachable; // An unclaimed state never allocates a parked entry.
        } else if (m.parked.fetchRemove(slot)) |kv| keepIdle(m, kv.value);
        return;
    }
    if (slot == m.owner) {
        m.owner = 0;
        if (m.mdl.dec_state) |*st| {
            st.deinit();
            dsv41.tpFree(m.mdl, m.mdl.state_gen);
        }
        m.mdl.dec_state = null;
    } else if (m.parked.fetchRemove(slot)) |kv| {
        var k = kv.value;
        k.deinit();
        dsv41.tpFree(m.mdl, k.gen);
    }
}

fn activateSlot(mp: *anyopaque, slot: u32) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    activate(m, slot) catch return Verdict.refuse(.failed, "deepseek_v41: out of memory parking a slot's state");
    return .ok;
}

const Bank = if (streamed.built) union(enum) { outside: *outside.Bank, pack: streamed.Streamed } else void;

/// The trunk's embedding table or LM head as loaded (borrowed), for the DSpark drafter.
fn trunkWeight(mp: *anyopaque, which: abi.TrunkWeight, out: *quant_abi.Weight) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    const l = switch (which) {
        .embed => &m.mdl.embed,
        .head => &m.mdl.head,
    };
    out.* = .{ .w = .{ .ctx = l.w.ctx }, .scales = .{ .ctx = l.s.ctx }, .biases = .{ .ctx = l.b.ctx }, .bits = @intCast(l.qp.bits), .group_size = l.qp.group_size };
    if (l.s.ctx != null) out.layout = @backingInt(switch (l.qp.mode) {
        .nvfp4 => Layout.nvfp4,
        .mxfp4 => Layout.mxfp4,
        .mxfp8 => Layout.mxfp8,
        else => Layout.affine,
    });
    return .ok;
}

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const s = gpuOf(.{ .ctx = ctx.stream.ctx }) orelse {
        out.* = Verdict.refuse(.unsupported, "deepseek_v41: its kernels run on Metal only");
        return null;
    };
    // Its kernels launch wider threadgroups than a virtual GPU allows; there they abort the process.
    if (mlx.virtualGpu()) {
        out.* = Verdict.refuse(.unsupported, "deepseek_v41: its kernels need a physical Apple GPU (a virtual GPU caps their threadgroups)");
        return null;
    }
    const c = config.of(ctx.parsed);
    configureLoad(c) catch |e| {
        std.log.err("deepseek_v41: a DeepSeek-V4.1 setting is refused: {t}", .{e});
        out.* = Verdict.named(.unsupported, @errorName(e));
        return null;
    };
    return loadModel(ctx, s) catch |e| {
        // Too little free memory is a refusal the host answers by name, not a fault.
        if (e == error.StreamedRowsDoNotFit) std.log.warn("deepseek_v41: load refused: {t}", .{e}) else std.log.err("deepseek_v41: load failed: {t}", .{e});
        out.* = switch (@as(anyerror, e)) {
            error.OutOfMemory => Verdict.refuse(.failed, "deepseek_v41: out of memory"),
            error.MissingWeight => Verdict.refuse(.failed, "deepseek_v41: a weight is missing"),
            error.StreamedRowsDoNotFit => Verdict.refuse(.too_large, "deepseek_v41: the streamed bank's rows do not fit the free memory"),
            error.StreamedWeightsUnsupported => Verdict.refuse(.unsupported, "deepseek_v41: a streamed (experts.bin) pack needs the macOS build's expert streamer"),
            error.Dsv41TpStreamedExperts => Verdict.refuse(.unsupported, "deepseek_v41: streamed experts do not run split across two Macs; turn stream_experts off (each Mac holds half the experts)"),
            error.Dsv41PairStreamedExperts => Verdict.refuse(.unsupported, "deepseek_v41: stream_experts does not run on a layer split across two Macs; turn it off (each Mac would open slot rows for every layer)"),
            error.Dsv41TpOutsideQuant => Verdict.refuse(.unsupported, "deepseek_v41: a pack read by an outside quant plugin does not run split across two Macs"),
            error.OutsideQuantRefused => Verdict.refuse(.unsupported, "deepseek_v41: the outside quant plugin refused the pack (the log names why)"),
            error.StreamedBankUnclaimed => Verdict.refuse(.unsupported, "deepseek_v41: no installed quant plugin streams this pack's experts.bin (OpensourceWTF's EXL3 repacks: install turboexl3_ds41)"),
            else => Verdict.refuse(.failed, "deepseek_v41: the pack does not load"),
        };
        return null;
    };
}

/// The settings a load reads, each refused by name at a bad value. A plugin-streamed bank's own (flash attention by
/// default) apply to it alone.
fn configureLoad(c: *const config.Config) !void {
    const exl3 = c.dsv41_exl3_bank;
    engram_decode.ps().lru_mb = try engram_decode.parseMb(env.span(.MLX_SERVE_DSV41_ENGRAM_LRU_MB));
    flash_attn.ps().mode = .off;
    flash_attn.ps().explicit = false;
    if (exl3 or env.span(.MLX_SERVE_DSV41_FLASH_ATTN) != null) try flash_attn.configure(env.span(.MLX_SERVE_DSV41_FLASH_ATTN));
    scratch_attn.ps().ring_regions = flash_attn.ps().mode != .on;
}

/// The host's stream when it is a GPU one, else this thread's GPU stream; null off Metal: the module's kernels are
/// Metal-only.
fn gpuOf(s: mlx.mlx_stream) ?mlx.mlx_stream {
    if (!mlx.metalKernelsAvailable()) return null;
    if (mlx.streamIsGpu(s)) return s;
    return mlx.gpuStream();
}

/// The per-model `mtp` setting (`{"mtp": false}` keeps the DSpark stages off).
fn mtpSetting(settings_json: []const u8) ?bool {
    if (settings_json.len == 0) return null;
    const S = struct { mtp: ?bool = null };
    const parsed = std.json.parseFromSlice(S, gpa, settings_json, .{ .ignore_unknown_fields = true }) catch return null;
    defer parsed.deinit();
    return parsed.value.mtp;
}

fn anePrefillSetting(settings_json: []const u8) bool {
    if (settings_json.len == 0) return false;
    const S = struct { ane_prefill: ?bool = null };
    const parsed = std.json.parseFromSlice(S, gpa, settings_json, .{ .ignore_unknown_fields = true }) catch return false;
    defer parsed.deinit();
    return parsed.value.ane_prefill orelse false;
}

/// The tap directory `setting` names, or null for off: `MLX_SERVE_DIAG`'s bare token reads `1` and `=0` is off, so
/// neither names a directory (arming on one writes a prompt's stream into `./1` or `./0`), and a value at the diag
/// buffer's width may be a truncated path, which must not decide a directory either.
pub fn tapDir(setting: []const u8) ?[]const u8 {
    if (setting.len == 0 or setting.len >= env.diag_value_max) return null;
    if (std.mem.eql(u8, setting, "0") or std.mem.eql(u8, setting, "1")) return null;
    return setting;
}

fn initModelShell(m: *Model, c: *const config.Config, caps: abi.Caps, s: mlx.mlx_stream) void {
    m.* = .{
        .cfg = c.*,
        .weights = undefined,
        .mdl = undefined,
        .vision_dir = null,
        .caps = caps,
        .s = s,
    };
}

fn loadModel(ctx: *const abi.LoadCtx, s: mlx.mlx_stream) !*Model {
    const io = std.Io.Threaded.global_single_threaded.io();
    const c = config.of(ctx.parsed);
    // Before the weights: what is outside the server, for the bank's open (`bill_mod.inUseAt`).
    const start = bill_mod.reading();
    const m = try gpa.create(Model);
    errdefer gpa.destroy(m);
    initModelShell(m, c, ctx.parsed.caps, s);
    // The driver's map never holds the vision tower (the engine's encoder reads it and hands its rows to `forward`).
    const taken = if (ctx.weights) |w| Resident.take(w) else null;
    // the tower left on disk, read for each image (`media.tower`).
    const lazy_tower = c.dsv41_vision and taken == null;
    m.weights = taken orelse try dsv41.loadPack(io, gpa, ctx.model_dir.slice(), c.dsv41_vision and !lazy_tower);
    errdefer m.weights.deinit();
    // The worker's layers when the driver's load planned a Thunderbolt pair.
    const pair: ?dsv41.Pair = if (ctx.pair_remote.count > 0) .{ .lo = ctx.pair_remote.first, .hi = ctx.pair_remote.first + ctx.pair_remote.count, .worker = false } else null;
    // The weights the pack stores in an outside quant plugin's format load and run through it.
    const quant = try outside.Format.open(gpa, ctx.dir, ctx.model_dir.slice(), m.weights.source(), s, ctx.host);
    defer if (quant) |q| q.close();
    // A pack an outside plugin reads has no tower reader here: its weights leave before the bank sizes its rows.
    if (quant != null) m.weights.dropPrefix("vision.");
    const tap_mode = try ablation.parseTapMode(env.span(.DSV41_TAP_MODE));
    const probe_path = ablation.parseProbePath(env.span(.DSV41_PROBE));
    const tap_dir_on = if (env.span(.DSV41_TAP_DIR)) |setting| tapDir(setting) != null else false;
    const dspark_on = if ((tap_dir_on and tap_mode.capturesDecode()) or probe_path != null) false else dsv41.dsparkWanted(&m.cfg, pair, mtpSetting(ctx.settings_json.slice()));
    const armed = glp_stack.launchFor(ctx.model_dir.slice());
    defer if (armed) |a| glp_stack.releaseVector(a.vector);
    if (armed != null and pair != null) {
        std.log.err("[glp] deepseek_v41: a GLP vector is not served on a Thunderbolt pair", .{});
        return error.GlpOnPair;
    }
    m.mdl = try dsv41.init(gpa, &m.cfg, &m.weights, s, .{ .dspark = dspark_on, .pair = pair, .tp = if (ctx.tp_size > 0) .{ .rank = ctx.tp_rank, .size = ctx.tp_size } else null, .tp_sum = try dsv41.tpSumWanted(), .draft_shard = ctx.tp_size > 0, .head_8bit = dsv41.head8Wanted(), .streamed_experts = c.dsv41_streamed, .pack_dir = ctx.model_dir.slice(), .quant = quant, .ane = if (anePrefillSetting(ctx.settings_json.slice())) (if (ctx.host) |h| @import("../../abi/host.zig").aneOf(h) else null) else null });
    errdefer m.mdl.deinit();
    if (armed) |a| try dsv41_glp.arm(m.mdl, a);
    // The fused Markov chain's kernels compiled now, not in the first draft; a sharded draft holds only its rows of the
    // Markov head, which the fused chain's shape check refuses, and runs its own chain.
    if (m.mdl.dspark) |*w| if (!m.mdl.draft_shard) try @import("spec/markov.zig").warm(m.mdl.s, w.markov_embed, w.markov_head, w.conf, m.mdl.act, m.mdl.ds_block, m.mdl.cfg.hidden_size, true);
    m.flash_mode = flash_attn.ps().mode;
    m.tap_mode = tap_mode;
    // Calibration (`MLX_SERVE_DIAG=dsv41-tap-dir=<dir>`): stream at configured layers, written owner-only.
    // A Thunderbolt pair's leader is fine: it records the layers it runs and the sidecar names their runs (the worker runs
    // the module directly and records nothing). A tensor split is not: it holds a shard of each layer's stream, which
    // is not the residual a direction is measured from.
    errdefer freeTap(m);
    if (probe_path) |pp| {
        if (m.mdl.tp != null) return error.ProbeUnsupportedWithTensorParallel;
        const digest = ablation.probe.configDigestOfPackDir(gpa, ctx.dir) catch try ablation.probe.configDigestOfDir(gpa, ctx.model_dir.slice());
        var loaded_probe = try ablation.probe.LinearProbe.load(gpa, pp, &digest, m.mdl.n_layers + 1, m.cfg.hidden_size);
        errdefer loaded_probe.deinit();
        if (m.mdl.pair) |pr| {
            for (loaded_probe.layers) |li| {
                if (probeLayerOnRemotePair(pr, m.mdl.n_layers, li))
                    return error.ProbeLayerOnRemotePairRank;
            }
        }
        m.probe = loaded_probe;
    }
    if (env.span(.DSV41_TAP_DIR)) |setting| {
        if (tapDir(setting)) |tap_dir| {
            if (m.mdl.tp != null)
                std.log.warn("deepseek_v41: the calibration tap is off for this load: a tensor split holds a shard of each layer's stream", .{})
            else {
                const layer_subset = try ablation.parseTapLayers(gpa, env.span(.DSV41_TAP_LAYERS));
                defer if (layer_subset) |ls| gpa.free(ls);
                const keep_rows: usize = if (m.tap_mode == .decode) 1 else tap_rows;
                const tap = try gpa.create(ablation.StreamTap);
                errdefer gpa.destroy(tap);
                if (layer_subset != null and m.probe != null) {
                    const ls = layer_subset.?;
                    const p_layers = m.probe.?.layers;
                    const combined = try gpa.alloc(usize, ls.len + p_layers.len);
                    defer gpa.free(combined);
                    @memcpy(combined[0..ls.len], ls);
                    @memcpy(combined[ls.len..], p_layers);
                    tap.* = try ablation.StreamTap.init(gpa, m.mdl.n_layers, keep_rows, combined);
                    errdefer tap.deinit();
                    const dm = try gpa.alloc(bool, m.mdl.n_layers + 1);
                    @memset(dm, false);
                    for (ls) |idx| dm[idx] = true;
                    tap.dump_mask = dm;
                } else {
                    tap.* = try ablation.StreamTap.init(gpa, m.mdl.n_layers, keep_rows, layer_subset);
                }
                errdefer tap.deinit();
                // The diag buffer is one static slot per registration: a later load of this plugin rewrites it, so the
                // model keeps its own copy rather than a path that can change under it.
                m.tap_dir = try gpa.dupe(u8, tap_dir);
                m.mdl.stream_tap = tap;
                std.log.warn("deepseek_v41: the calibration tap is on (mode={s}): stream and last ids go to {s} (owner-only files)", .{ @tagName(m.tap_mode), tap_dir });
            }
        } else if (setting.len > 0 and !std.mem.eql(u8, setting, "0"))
            std.log.warn("deepseek_v41: the calibration tap is off: MLX_SERVE_DIAG=dsv41-tap-dir needs `=<dir>` (the bare token reads 1, and a value at the buffer's width may be a cut path), so this setting names no directory", .{});
    }
    if (m.probe) |*p| if (m.mdl.stream_tap == null) {
        const tap = try gpa.create(ablation.StreamTap);
        tap.* = ablation.StreamTap.init(gpa, m.mdl.n_layers, 1, p.layers) catch |e| {
            gpa.destroy(tap);
            return e;
        };
        m.mdl.stream_tap = tap;
    };
    if (c.dsv41_streamed) {
        const dir = ctx.model_dir.slice();
        const ask = bankAsk(ctx);
        if (c.dsv41_exl3_bank) try openBank(m, quant, ask, ctx.wired_margin_bytes, ctx.gpuCeiling(), start) else try openPackBank(m, dir, ask, ctx.settings_json.slice());
        // The context the bank was billed for is the context this load serves: the host advertises it, and refuses a
        // longer prompt before any prefill.
        ctx.reportGrant(m.bank_context, "deepseek_v41: the context its streamed bank was billed for");
    }
    errdefer closeBank(m);
    m.vision_dir = if (lazy_tower) try gpa.dupeSentinel(u8, ctx.model_dir.slice(), 0) else null;
    errdefer if (m.vision_dir) |d| gpa.free(d);
    if (lazy_tower) std.log.info("deepseek_v41: the vision tower is read from the pack for each image, not resident", .{});
    return m;
}

/// Rows the calibration tap keeps per prompt: its last five positions, the last one the prompt's last token.
const tap_rows = 5;

/// Frees the calibration tap (`loadModel`) and its records.
fn freeTap(m: *Model) void {
    if (m.probe) |*p| {
        p.deinit();
        m.probe = null;
    }
    if (m.tap_dir) |d| {
        gpa.free(d);
        m.tap_dir = null;
    }
    const t = m.mdl.stream_tap orelse return;
    t.deinit();
    gpa.destroy(t);
    m.mdl.stream_tap = null;
}

/// What the host asks the bank to serve (`LoadCtx.servedContext`); an older host's is the `ctx_size` setting.
pub const BankAsk = struct { exact: ?u64 = null, at_most: ?u64 = null, bound: u64 = 0 };

pub fn bankAsk(ctx: *const abi.LoadCtx) BankAsk {
    const s = ctx.servedContext() orelse return .{ .exact = ctxSetting(ctx.settings_json.slice()) };
    return switch (s.ask) {
        .exact => .{ .exact = s.tokens },
        .at_most => .{ .at_most = s.tokens },
        .auto => .{ .bound = s.tokens },
    };
}

/// The pack's bank, streamed by the outside quant plugin that claims it, at the slot rows the box holds beside the
/// residents and a request of the context the host asks (`BankAsk`), else of the largest `bill.stream_context_rungs`
/// rung under the host's bound that keeps `bill.stream_min_rows` rows, else of `bill.stream_context`.
fn openBank(m: *Model, quant: ?*const outside.Format, ask: BankAsk, wired_margin: u64, ceiling: u64, start: outside_model.Reading) !void {
    if (comptime !streamed.built) return error.StreamedWeightsUnsupported;
    const q = quant orelse return error.StreamedBankUnclaimed;
    const mdl = m.mdl;
    const gates = try gpa.alloc(quant_abi.BankGate, mdl.n_layers);
    defer gpa.free(gates);
    for (gates, mdl.layers[0..mdl.n_layers]) |*g, *ly| g.* = .{ .w = .{ .ctx = ly.gate_w.ctx }, .bias = .{ .ctx = ly.gate_bias.ctx } };
    const c = &m.cfg;
    const geo: quant_abi.BankGeometry = .{ .hidden = c.hidden_size, .inter = c.moe_intermediate_size, .top_k = c.num_experts_per_tok, .n_experts = c.num_experts, .n_layers = @intCast(mdl.n_layers), .swiglu_limit = @floatCast(c.dsv4_swiglu_limit), .gates = gates.ptr };
    const B = struct {
        c: *const config.Config,
        margin: u64,
        ceiling: u64,
        start: outside_model.Reading,
        fn at(p: *const anyopaque, context: u64) quant_abi.BankBudget {
            const self: *const @This() = @ptrCast(@alignCast(p));
            const now = bill_mod.reading();
            const in_use = bill_mod.inUseAt(now, self.start, mlx.weightsInDeviceMemory());
            if (in_use != now.in_use) std.log.info("deepseek_v41: the open read in use {d} MiB, settled to {d} MiB (outside the server at the load's start {d} MiB, server footprint {d} MiB)", .{ now.in_use >> 20, in_use >> 20, (self.start.in_use -| self.start.footprint) >> 20, now.footprint >> 20 });
            const b = bill_mod.streamBudget(self.c, context, self.margin, in_use, self.ceiling);
            return .{ .prompt = b.prompt, .decode = b.decode };
        }
    };
    const by: B = .{ .c = c, .margin = wired_margin, .ceiling = ceiling, .start = start };
    const o = try outside_model.openBank(q, geo, .{ .rungs = .{ .ctx = &by, .at = &B.at, .ctx_size = ask.exact, .at_most = ask.at_most, .bound = ask.bound, .rungs = &bill_mod.stream_context_rungs, .min_rows = bill_mod.stream_min_rows, .fallback = bill_mod.stream_context } }, m.s);
    std.log.info("deepseek_v41: streamed experts, {s} for a {d}-token context", .{ o.bank.b.about.slice(), o.context });
    m.bank = .{ .outside = o.bank };
    m.bank_context = o.context;
    m.bank_streams = bankStreams(o.rows.prompt, o.rows.decode, m.cfg.num_experts);
    mdl.streamed = o.bank.routed();
}

/// A standard MLX pack's routed experts streamed as downloaded, at the slot rows the `stream_experts` setting names.
fn openPackBank(m: *Model, dir: []const u8, ask: BankAsk, settings_json: []const u8) !void {
    if (comptime !streamed.built) return error.StreamedWeightsUnsupported;
    const rows = (streamed.Setting.parse(settings_json) orelse return error.StreamedWeightsUnsupported).slotRows(m.cfg.num_experts);
    _ = mlx.mlx_synchronize(m.s);
    var st = try streamed.Streamed.openPack(gpa, dir, m.s, rows, false, false);
    errdefer st.close();
    m.bank = .{ .pack = st };
    m.bank_context = packBankContext(ask);
    m.bank_streams = bankStreams(rows, rows, m.cfg.num_experts);
    m.mdl.streamed = m.bank.?.pack.routedSource();
    std.log.info("deepseek_v41: streamed MLX pack experts, {d} slot rows per layer", .{rows});
}

fn closeBank(m: *Model) void {
    if (comptime !streamed.built) return;
    var b = m.bank orelse return;
    m.mdl.streamed = null;
    switch (b) {
        .outside => |x| x.close(),
        .pack => |*x| x.close(),
    }
    m.bank = null;
    m.bank_streams = false;
}

/// Whether a plugin-streamed bank holds its decode rows now.
pub fn bankDecoding(m: *const Model) bool {
    if (comptime !streamed.built) return false;
    const b = m.bank orelse return false;
    return switch (b) {
        .outside => |x| !x.prompt,
        .pack => false,
    };
}
/// A plain pack's bank holds fixed slot rows: the asked context, else its top rung under the host's bound.
pub fn packBankContext(ask: BankAsk) u64 {
    if (ask.exact orelse ask.at_most) |n| return n;
    const top = bill_mod.stream_context_rungs[0];
    return if (ask.bound > 0) @min(ask.bound, top) else top;
}

/// The per-model `ctx_size` setting: the prompt positions a streamed bank bills.
fn ctxSetting(settings_json: []const u8) ?u64 {
    if (settings_json.len == 0) return null;
    const S = struct { ctx_size: ?u64 = null };
    const parsed = std.json.parseFromSlice(S, gpa, settings_json, .{ .ignore_unknown_fields = true }) catch return null;
    defer parsed.deinit();
    return parsed.value.ctx_size;
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    closeBank(m);
    if (m.vision_dir) |d| gpa.free(d);
    var it = m.parked.valueIterator();
    while (it.next()) |k| k.deinit();
    m.parked.deinit(gpa);
    if (m.idle) |*k| k.deinit();
    freeTap(m);
    m.mdl.deinit();
    m.weights.deinit();
    gpa.destroy(m);
}

pub fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (!abi.declaresMode(m.caps, f.mode)) return Verdict.refuse(.unsupported, "deepseek_v41: forward mode not declared");
    if (f.capture_layers.len > 0) return Verdict.refuse(.unsupported, "deepseek_v41: no layer capture");
    // Before any forward: a position-0 run would reset the live state for rows nobody reads.
    if (f.want_hidden) return Verdict.refuse(.unsupported, "deepseek_v41: no hidden-state output (embeddings)");
    // The armed vector steers only a `+glp` request's forward.
    m.mdl.glp_on = f.steered();
    defer m.mdl.glp_on = false;
    if (f.mode == .batched_rows) return forwardBatched(m, f, out);
    if (f.slots.len > 1 or f.rows == 0) return Verdict.refuse(.unsupported, "deepseek_v41: one slot's rows at a time");
    var spec: ?ablation.Spec = null;
    if (slotAblation(m, f, 0, &spec)) |refused| return refused;
    if (f.slots.len == 1) activate(m, f.slots.slice()[0]) catch return Verdict.refuse(.failed, "deepseek_v41: out of memory parking a slot's state");
    const in = v4plugin.Ids.of(f) catch return Verdict.refuse(.failed, "deepseek_v41: the token ids do not read back");
    defer in.deinit();
    const pos: usize = if (f.positions.len > 0) f.positions.slice()[0] else 0;
    if (pos != 0 and (m.mdl.dec_state == null or m.mdl.dec_state.?.n != pos)) return Verdict.refuse(.failed, "deepseek_v41: the position does not follow the model's state");
    if (pos != 0 and !ablation.fits(pos, m.mdl.dec_state.?.variant, spec)) return variantRefused();
    for (in.host) |t| if (t >= m.cfg.vocab_size) return Verdict.refuse(.failed, "deepseek_v41: token id past the vocabulary");
    if (m.bank != null and in.host.len > 1 and f.logits != .all_rows and pos + in.host.len > m.bank_context)
        return Verdict.refuse(.too_large, "deepseek_v41: the prompt is longer than the streamed bank's billed context");
    const rows: ?dsv41.VisionRows = if (f.media.ctx != null) .{ .rows = .{ .ctx = f.media.ctx }, .offset = f.media_offset } else null;
    const is_prefill = ablation.prefillPhase(f);
    const phase: ablation.TapPhase = if (is_prefill) .prompt else .decode;
    const capture = (m.tap_mode.captures(is_prefill) or (m.probe != null and !is_prefill)) and (f.logits != .all_rows or is_prefill);
    const logits = run(m, in.host, pos, f.logits, rows, in.dev, spec, capture, phase) catch |e| {
        std.log.err("deepseek_v41: the forward failed: {s}", .{if (e == error.EngineFailed) @import("../../sdk/util/err_name.zig").last() else @errorName(e)});
        return Verdict.refuse(.failed, "deepseek_v41: the forward failed");
    };
    if (f.logits == .none) {
        if (logits.ctx != null) _ = mlx.mlx_array_free(logits);
    } else out.logits = .{ .ctx = logits.ctx };
    return .ok;
}

/// Slot `k`'s ablation (`out`, null: none), or the refusal of a table this plugin does not run: a bad strength or slot
/// count, a table `ablation.shapeOk` refuses, or a model split by layers across two Macs (the other Mac
/// would run its layers unablated). Before any state moves.
fn slotAblation(m: *const Model, f: *const abi.Forward, k: usize, out: *?ablation.Spec) ?Verdict {
    out.* = ablation.ofSlot(f, k) catch |e| return switch (e) {
        error.AblationStrength => Verdict.refuse(.unsupported, "deepseek_v41: ablation strength is not in [0, 30]"),
        error.AblationSlots => Verdict.refuse(.unsupported, "deepseek_v41: one ablation entry per slot"),
    };
    const a = out.* orelse return null;
    if (m.mdl.pair != null) return Verdict.refuse(.unsupported, "deepseek_v41: ablation does not run split by layers (the other Mac's layers would run unablated)");
    // A tensor split arms the other ranks with each state's ablation before its step (`tpArm`).
    if (m.mdl.tp) |t| if (t.rank == 0 and dsv41.clusterHooks().tp_arm == null) return Verdict.refuse(.unsupported, "deepseek_v41: ablation needs the tensor group's arm message, which this group has not set up");
    if (!ablation.shapeOk(a, f.slots.len, m.cfg.hidden_size)) return Verdict.refuse(.unsupported, "deepseek_v41: ablation directions are not [slots, hidden] f32 (or a layered [slots, rows, hidden] with its reads)");
    return null;
}

/// A forward under another ablation (or none) than the one its slot's state was computed under (`ablation.fits`).
fn variantRefused() Verdict {
    return Verdict.refuse(.unsupported, "deepseek_v41: the slot's state was computed under another ablation (or none)");
}

/// One decode token per slot, each at its state's position: one batch of rows (`extendBatched`), or each slot alone
/// where the module runs no batch (a Thunderbolt pair, a streamed bank, an open verify, a slot starting at 0).
fn forwardBatched(m: *Model, f: *const abi.Forward, out: *abi.ForwardOut) Verdict {
    const n = f.slots.len;
    if (n == 0 or n > MAX_BATCH_ROWS or f.rows != 1 or f.tokens.len != n or f.logits == .all_rows or f.want_hidden)
        return Verdict.refuse(.unsupported, "deepseek_v41: a batch is one host token per slot");
    var specs: [MAX_BATCH_ROWS]?ablation.Spec = undefined;
    for (&specs) |*sp| sp.* = null;
    for (specs[0..n], 0..) |*spec, k| if (slotAblation(m, f, k, spec)) |refused| return refused;
    var states: [MAX_BATCH_ROWS]*dsv41.State = undefined;
    var gens: [MAX_BATCH_ROWS]u64 = undefined;
    var alone = m.mdl.pair != null or m.mdl.streamed != null or (m.mdl.stream_tap != null and (m.tap_mode.capturesDecode() or m.probe != null));
    for (f.slots.slice(), 0..) |slot, k| {
        if (f.positions.len == n and f.positions.slice()[k] == 0) {
            alone = true;
            continue;
        }
        const live = stateOf(m, slot) orelse return Verdict.refuse(.failed, "deepseek_v41: a batched slot has no state");
        states[k] = live.st;
        gens[k] = live.gen;
        if (f.positions.len == n and f.positions.slice()[k] != states[k].n) return Verdict.refuse(.failed, "deepseek_v41: the position does not follow the slot's state");
        if (!ablation.fits(states[k].n, states[k].variant, specs[k])) return variantRefused();
        if (states[k].verify != null) alone = true;
    }
    for (f.tokens.slice()) |t| if (t >= m.cfg.vocab_size) return Verdict.refuse(.failed, "deepseek_v41: token id past the vocabulary");
    var chunks: [MAX_BATCH_ROWS][]const u32 = undefined;
    for (chunks[0..n], f.tokens.slice()) |*ch, *t| ch.* = t[0..1];
    if (!alone) for (states[0..n], specs[0..n]) |st, spec| ablation.stateArm(st, spec, m.cfg.hidden_size, m.s) catch return Verdict.refuse(.failed, "deepseek_v41: the ablation could not be armed");
    const logits = if (alone) eachAlone(m, f, specs[0..n]) else extendWindows(m, states[0..n], gens[0..n], chunks[0..n]);
    out.logits = .{ .ctx = (logits catch return Verdict.refuse(.failed, "deepseek_v41: the batched forward failed")).ctx };
    return .ok;
}

const MAX_BATCH_ROWS = @import("../../sdk/bases/run.zig").MAX_BATCH_ROWS;
/// The widest launch of the batched kernels; a wider group of the engine's runs in windows of it.
const max_batch = dsv41.region_rows;

fn extendWindows(m: *Model, states: []const *dsv41.State, gens: []const u64, chunks: []const []const u32) !mlx.mlx_array {
    var parts: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
    var done: usize = 0;
    defer for (parts[0..done]) |part| {
        _ = mlx.mlx_array_free(part);
    };
    var at: usize = 0;
    while (at < states.len) : (at += max_batch) {
        const end = @min(at + max_batch, states.len);
        parts[done] = try dsv41.extendBatched(m.mdl, gpa, states[at..end], gens[at..end], chunks[at..end], false);
        done += 1;
    }
    return stackRows(m, parts[0..done]);
}

fn stackRows(m: *Model, parts: []const mlx.mlx_array) !mlx.mlx_array {
    var o = mlx.mlx_array_new();
    const v = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_concatenate_axis(&o, v, 0, m.s));
    return o;
}

/// `slot`'s live state and its identity: the module's own when the slot owns it, else the one parked for it.
fn stateOf(m: *Model, slot: u32) ?struct { st: *dsv41.State, gen: u64 } {
    if (slot == m.owner and m.mdl.dec_state != null) return .{ .st = &m.mdl.dec_state.?, .gen = m.mdl.state_gen };
    const kept = m.parked.getPtr(slot) orelse return null;
    return .{ .st = &kept.st, .gen = kept.gen };
}

/// The live state of each of `slots` and its identity, for engine code that batches the module's own rounds
/// (`engines/mlx/spec/dspark_group.zig`); false where the module runs no batch or a slot has no state. The pointers
/// hold until a slot is activated or released.
pub fn slotStates(mp: *anyopaque, slots: []const u32, states: []*dsv41.State, gens: []u64) bool {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (m.mdl.pair != null or m.mdl.streamed != null) return false;
    for (slots, states, gens) |slot, *st, *g| {
        const live = stateOf(m, slot) orelse return false;
        st.* = live.st;
        g.* = live.gen;
    }
    return true;
}

/// `forwardBatched`'s rows one slot at a time, as each slot's own decode step under its own ablation (`specs`).
fn eachAlone(m: *Model, f: *const abi.Forward, specs: []const ?ablation.Spec) !mlx.mlx_array {
    var rows: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
    var done: usize = 0;
    defer for (rows[0..done]) |r| {
        _ = mlx.mlx_array_free(r);
    };
    for (f.slots.slice(), f.tokens.slice(), 0..) |slot, t, k| {
        try activate(m, slot);
        const pos = if (f.positions.len == f.slots.len) f.positions.slice()[k] else if (m.mdl.dec_state) |st| st.n else 0;
        const cap = m.tap_mode.captures(false) or m.probe != null;
        rows[done] = try run(m, &.{t}, pos, .last_row, null, .{ .ctx = null }, specs[k], cap, .decode);
        done += 1;
    }
    return stackRows(m, rows[0..done]);
}

/// The legacy seam's arms: position 0 starts a request (a resumed one arrives past 0); a decode token stays on the
/// GPU (`dev`, or the host id uploaded); everything else extends the state. `want_logits` selects `.all_rows`,
/// `.last_row`, or `.none` (non-final prefill chunks eligible for decoder-skipping `Want.encode`). The
/// slot's ablation `spec` is armed on the state the forward runs (`ablation.stateArm`): the DSpark rounds the engine
/// runs on the module between forwards ablate under it too.
fn run(m: *Model, host_ids: []const u32, pos: usize, want_logits: abi.Logits, rows: ?dsv41.VisionRows, dev: mlx.mlx_array, spec: ?ablation.Spec, capture: bool, phase: ablation.TapPhase) !mlx.mlx_array {
    const mdl = m.mdl;
    const all = want_logits == .all_rows;
    var one: [1]u32 = undefined;
    const image_row = rows != null and std.mem.indexOfScalar(u32, host_ids, m.cfg.image_token_id) != null;
    const gpu_decode = !all and pos > 0 and (dev.ctx != null or host_ids.len == 1) and mdl.pair == null and (mdl.tp == null or (dsv41.tpPipeOn() and !image_row));
    const ids = if (dev.ctx != null and !gpu_decode) blk: {
        one[0] = try v4plugin.hostToken(dev);
        if (one[0] >= m.cfg.vocab_size) return error.TokenPastVocabulary;
        break :blk one[0..];
    } else host_ids;
    if (pos == 0) try dsv41.reset(mdl, gpa);
    if (mdl.dec_state) |*st| try ablation.stateArm(st, spec, m.cfg.hidden_size, m.s);
    // Calibration: a prompt forward records the stream at every layer (`ablation.StreamTap`), dumped once it is done.
    // The host's phase decides (`Forward.prefill`), not the mode: the split prefill's final-token span is one row and
    // arrives as `Mode.decode`, and a pair runs its decode steps through the prompt path, so mode and kernel path both
    // mislabel the forwards.
    const tap = if (capture) mdl.stream_tap else null;
    if (tap) |t| {
        t.clear();
        t.on = true;
    }
    defer if (tap) |t| {
        // A failed forward leaves the sites pinned; the next forward clears them, but a long stall in between holds
        // every layer's kept rows, so clear here too (dumpTap already cleared a dumped pass).
        t.on = false;
        t.clear();
    };
    const logits = if (all) try dsv41.extendAllResumable(mdl, gpa, ids) else if (gpu_decode) blk: {
        const tok = if (dev.ctx != null) try v4plugin.deviceToken(dev, &.{ 1, 1 }, m.s) else blk2: {
            const id: i32 = @intCast(ids[0]);
            break :blk2 mlx.mlx_array_new_data(&id, &[_]c_int{ 1, 1 }, 2, .int32);
        };
        defer _ = mlx.mlx_array_free(tok);
        break :blk try dsv41.extendResumableGpu(mdl, gpa, tok);
    } else try runPrompt(m, ids, rows, want_logits == .none);
    defer if (logits.ctx != null) {
        _ = mlx.mlx_array_free(logits);
    };
    if (tap) |t| {
        if (m.probe) |*p| if (phase == .decode) {
            if (scoreTapProbe(p, t)) |sc| {
                std.log.info("[dsv41-probe] pos={d} logit={d:.4} prob={d:.4} flagged={}", .{ pos, sc.logit, sc.prob, sc.flagged });
            } else |e| {
                std.log.err("deepseek_v41: probe scoring failed: {t}", .{e});
            }
        };
        if (m.tap_dir) |tap_dir| if (m.tap_mode.captures(phase == .prompt)) {
            // The split prefill's final-token span is one row, so `Ids.of` leaves its id on the device (`host_ids` empty):
            // read it back, or the sidecar names the prompt one position short and its `tail_ids` empty.
            var span: [1]u32 = undefined;
            var tap_ids: []const u32 = ids;
            if (ids.len == 0 and dev.ctx != null) {
                span[0] = try v4plugin.hostToken(dev);
                tap_ids = span[0..];
            }
            _ = ablation.dumpTap(gpa, t, tap_dir, pos, tap_ids, m.s, phase) catch |e| blk: {
                std.log.err("deepseek_v41: the calibration tap's dump failed: {t}", .{e});
                break :blk false;
            };
        };
    }
    if (want_logits == .none) return .{ .ctx = null };
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_reshape(&o, logits, &[_]c_int{ -1, @intCast(mdl.vocab) }, 2, m.s));
    return o;
}

fn probeLayerOnRemotePair(pr: dsv41.Pair, n_layers: usize, site: usize) bool {
    return site >= pr.lo and (site < pr.hi or (site == n_layers and pr.hi == n_layers));
}

pub fn scoreTapProbe(p: *const ablation.probe.LinearProbe, tap: *const ablation.StreamTap) !ablation.probe.Score {
    const res = try gpa.alloc([]const f32, tap.sites.len);
    defer gpa.free(res);
    @memset(res, &.{});
    for (p.layers) |li| {
        if (li >= tap.sites.len or tap.sites[li].items.len == 0) return error.MissingLayerResidual;
        const arr = tap.sites[li].items[tap.sites[li].items.len - 1];
        try mlx.check(mlx.mlx_array_eval(arr));
        const data = (mlx.mlx_array_data_float32(arr) orelse return error.TapNotF32)[0..mlx.mlx_array_size(arr)];
        if (data.len < p.hidden_size) return error.ResidualShapeMismatch;
        res[li] = data[data.len - p.hidden_size ..];
    }
    return p.score(res);
}

/// The rows of one prompt call: a plugin-streamed bank's up to `bill.stream_call_rows`; an MLX pack's the most whose pairs
/// one group's fetch takes (`max_call_ids`).
fn callRows(m: *const Model, n: usize) usize {
    if (comptime !streamed.built) return n;
    const b = m.bank orelse return n;
    return switch (b) {
        .outside => bill_mod.stream_call_rows,
        .pack => streamed.max_call_ids / m.cfg.num_experts_per_tok,
    };
}

/// A prompt from the state's position (a new request's reset first, in `run`), in calls of at most `callRows`.
fn runPrompt(m: *Model, ids: []const u32, rows: ?dsv41.VisionRows, no_logits: bool) !mlx.mlx_array {
    const mdl = m.mdl;
    const call = callRows(m, ids.len);
    var vr = rows;
    var at: usize = 0;
    while (true) {
        const piece = ids[at..][0..@min(call, ids.len - at)];
        const rem = ids.len - (at + piece.len);
        const encode_piece = (no_logits and rem == 0) or (rem > 0 and @min(call, rem) >= mdl.cfg.sliding_window + mdl.ced_min_skip);
        const out = if (encode_piece)
            try dsv41.extendEncodeResumable(mdl, gpa, piece, vr, if (rem > 0) @min(call, rem) else null)
        else
            try dsv41.extendResumable(mdl, gpa, piece, vr);
        at += piece.len;
        if (at == ids.len) return out;
        if (out.ctx != null) _ = mlx.mlx_array_free(out);
        if (vr) |*v| v.offset += std.mem.count(u32, piece, &.{m.cfg.image_token_id});
    }
}

/// `CacheHooks.resume_prompt`: restores the longest prefix of `prompt` the model kept (images keyed by their rows)
/// and returns its length; a cold prompt, or a failed restore, resets the state and returns 0.
pub fn resumePrompt(mp: *anyopaque, slot: u32, prompt: abi.Span(u32), media_rows: abi.Array) callconv(.c) u64 {
    const m: *Model = @ptrCast(@alignCast(mp));
    const rows: ?mlx.mlx_array = if (media_rows.ctx != null) .{ .ctx = media_rows.ctx } else null;
    if (auxEnabled(mp)) return 0;
    // A parking failure leaves the other live slot untouched.
    activate(m, slot) catch return 0;
    if (m.mdl.dec_state == null) if (m.idle) |k| {
        m.mdl.dec_state = k.st;
        m.mdl.state_gen = k.gen;
        m.idle = null;
    };
    return dsv41.resumePrompt(m.mdl, prompt.slice(), rows) catch blk: {
        // The forward at position 0 establishes the cold state even if this reset fails.
        dsv41.reset(m.mdl, gpa) catch {};
        break :blk 0;
    };
}

/// `CacheHooks.state_bytes`: the bytes the request's state holds on the GPU, for the engine's cache budget.
pub fn stateBytes(mp: *anyopaque) callconv(.c) u64 {
    const m: *Model = @ptrCast(@alignCast(mp));
    var bytes: u64 = if (m.mdl.dec_state) |*st| dsv41.stateBytes(st) else 0;
    var it = m.parked.valueIterator();
    while (it.next()) |k| bytes += dsv41.stateBytes(&k.st);
    if (m.idle) |*k| bytes += dsv41.stateBytes(&k.st);
    return bytes;
}

const aux_hooks = abi.AuxHooks{
    .enabled = &auxEnabled,
    .describe = &auxDescribe,
    .prefix_key = &auxPrefixKey,
    .begin_prompt = &auxBeginPrompt,
    .import_plan = &auxImportPlan,
    .import_plan_details = &auxImportPlanDetails,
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
    .settings_key = &auxSettingsKey,
};

fn auxSettingsKey(mp: *anyopaque) callconv(.c) u64 {
    const m: *Model = @ptrCast(@alignCast(mp));
    const tp_size: usize = if (m.mdl.tp) |tp| tp.size else 0;
    const base = numerics.key(m.flash_mode, numerics.tpSumFor(tp_size, m.mdl.tp_sum), m.mdl.trunk_bits);
    return if (m.mdl.ane_trunk != null) std.hash.Wyhash.hash(base, dsv41.ane_prefill_key) else base;
}

fn auxEnabled(mp: *anyopaque) callconv(.c) bool {
    const m: *Model = @ptrCast(@alignCast(mp));
    return m.mdl.pair == null and !m.bank_streams;
}

pub fn bankStreams(prompt_rows: u64, decode_rows: u64, experts: u64) bool {
    return @min(prompt_rows, decode_rows) < experts;
}

fn liveState(m: *Model, slot: u32) ?*dsv41.State {
    if (slot == m.owner) return if (m.mdl.dec_state) |*st| st else null;
    const kept = m.parked.getPtr(slot) orelse return null;
    return &kept.st;
}

fn snapOf(handle: abi.Handle) ?*dsv41.Snap {
    return @ptrCast(@alignCast(handle));
}

fn auxDescribe(mp: *anyopaque, handle: abi.Handle, out: *abi.AuxSnapshotInfo) callconv(.c) Verdict {
    const sn = snapOf(handle) orelse return Verdict.refuse(.unsupported, "deepseek_v41: no snapshot to describe");
    if (out.size < @sizeOf(abi.AuxSnapshotInfo)) return Verdict.refuse(.unsupported, "deepseek_v41: snapshot metadata is too short");
    if (sn.n != sn.ids.len) return Verdict.refuse(.failed, "deepseek_v41: snapshot boundary differs from its ids");
    const m: *Model = @ptrCast(@alignCast(mp));
    out.* = .{ .n = sn.n, .ids = .of(sn.ids), .prefix_key = sn.vision_key, .capacity = sn.capacity(m.mdl) };
    return .ok;
}

fn auxPrefixKey(mp: *anyopaque, ids: abi.Span(u32), rows: abi.Array, out: *u64) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    out.* = dsv41.prefixKey(m.mdl, ids.slice(), if (rows.ctx != null) .{ .ctx = rows.ctx } else null) catch |e| return Verdict.named(.failed, @errorName(e));
    return .ok;
}

fn auxBeginPrompt(mp: *anyopaque, slot: u32, prompt: abi.Span(u32), rows: abi.Array, restored_at: u64, capture: bool) callconv(.c) Verdict {
    if (!auxEnabled(mp)) return Verdict.refuse(.unsupported, "deepseek_v41: auxiliary cache requires an unpaired instance");
    const m: *Model = @ptrCast(@alignCast(mp));
    if (restored_at != 0) {
        const st = liveState(m, slot) orelse return Verdict.refuse(.failed, "deepseek_v41: restored slot has no state");
        if (st.n != restored_at or restored_at >= prompt.len) return Verdict.refuse(.failed, "deepseek_v41: restored position differs from the prompt boundary");
    }
    activate(m, slot) catch |e| return Verdict.named(.failed, @errorName(e));
    if (restored_at == 0) {
        dsv41.reset(m.mdl, gpa) catch |e| return Verdict.named(.failed, @errorName(e));
    }
    dsv41.armPrompt(m.mdl, prompt.slice(), if (rows.ctx != null) .{ .ctx = rows.ctx } else null, capture) catch |e| return Verdict.named(.failed, @errorName(e));
    return .ok;
}

fn auxReserve(_: *anyopaque, _: u32, _: u64) callconv(.c) Verdict {
    return .ok;
}

fn auxCommit(mp: *anyopaque, slot: u32, len: u64) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    const st = liveState(m, slot) orelse return Verdict.refuse(.failed, "deepseek_v41: no live slot to commit");
    if (len != st.n and (st.snap == null or st.snap.?.n != len)) return Verdict.refuse(.unsupported, "deepseek_v41: commit requires a completed boundary");
    return .ok;
}

fn auxSnapshot(mp: *anyopaque, slot: u32, out: *abi.Handle) callconv(.c) Verdict {
    out.* = null;
    if (!auxEnabled(mp)) return Verdict.refuse(.unsupported, "deepseek_v41: auxiliary cache requires an unpaired instance");
    const m: *Model = @ptrCast(@alignCast(mp));
    const live = stateOf(m, slot) orelse return .ok;
    // A prompt that never reached its boundary hands over where it stopped; a tensor pair's worker holds no twin of it.
    if (live.st.snap == null and m.mdl.tp == null) dsv41.snapshotStateAtChunk(m.mdl, live.st, live.gen) catch |e| return Verdict.named(.failed, @errorName(e));
    const sn = live.st.snap orelse return .ok;
    if (sn.n != sn.ids.len) return Verdict.refuse(.failed, "deepseek_v41: snapshot boundary differs from its ids");
    const owned = gpa.create(dsv41.Snap) catch |e| return Verdict.named(.failed, @errorName(e));
    owned.* = sn;
    live.st.snap = null;
    if (m.mdl.tp != null) {
        m.tp_snaps += 1;
        owned.tp_id = m.tp_snaps;
        dsv41.tpSnap(m.mdl, .take, live.gen, owned.tp_id);
    }
    out.* = owned;
    return .ok;
}

fn auxRestoreAt(mp: *anyopaque, slot: u32, handle: abi.Handle, pos: u64) callconv(.c) Verdict {
    if (!auxEnabled(mp)) return Verdict.refuse(.unsupported, "deepseek_v41: auxiliary cache requires an unpaired instance");
    const sn = snapOf(handle) orelse return Verdict.refuse(.unsupported, "deepseek_v41: no snapshot to restore");
    if (pos != sn.n or sn.n != sn.ids.len) return Verdict.refuse(.unsupported, "deepseek_v41: restore requires the snapshot's exact position");
    const m: *Model = @ptrCast(@alignCast(mp));
    var fresh = dsv41.stateFromSnapshot(m.mdl, gpa, sn) catch |e| return Verdict.named(.failed, @errorName(e));
    if (!sn.whole) dsv41.rewind(m.mdl, gpa, &fresh, sn.ids) catch |e| {
        fresh.deinit();
        return Verdict.named(.failed, @errorName(e));
    };
    activate(m, slot) catch |e| {
        fresh.deinit();
        return Verdict.named(.failed, @errorName(e));
    };
    if (m.mdl.dec_state) |*old| {
        old.deinit();
        dsv41.tpFree(m.mdl, m.mdl.state_gen);
    }
    m.mdl.dec_state = fresh;
    m.mdl.gens += 1;
    m.mdl.state_gen = m.mdl.gens;
    dsv41.tpSnap(m.mdl, .restore, sn.tp_id, m.mdl.state_gen);
    return .ok;
}

fn auxSlice(mp: *anyopaque, handle: abi.Handle, len: u64, out: *abi.Handle) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    out.* = null;
    const sn = snapOf(handle) orelse return Verdict.refuse(.unsupported, "deepseek_v41: no snapshot to slice");
    const owned = gpa.create(dsv41.Snap) catch |e| return Verdict.named(.failed, @errorName(e));
    owned.* = (dsv41.sliceSnap(m.mdl, gpa, sn, len) catch |e| {
        gpa.destroy(owned);
        return Verdict.named(.failed, @errorName(e));
    }) orelse {
        gpa.destroy(owned);
        return Verdict.refuse(.unsupported, "deepseek_v41: the snapshot holds no restorable prefix of that length");
    };
    if (sn.tp_id != 0) {
        m.tp_snaps += 1;
        owned.tp_id = m.tp_snaps;
        dsv41.tpSnap(m.mdl, .clone, sn.tp_id, owned.tp_id);
    }
    out.* = owned;
    return .ok;
}

fn auxHandoff(mp: *anyopaque, from: u32, to: u32) callconv(.c) Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (to == 0 or to == m.owner or m.parked.contains(to)) return Verdict.refuse(.busy, "deepseek_v41: handoff destination is in use");
    if (liveState(m, from) == null) return Verdict.refuse(.failed, "deepseek_v41: handoff source has no state");
    if (from == m.owner) {
        m.owner = to;
        return .ok;
    }
    m.parked.ensureUnusedCapacity(gpa, 1) catch |e| return Verdict.named(.failed, @errorName(e));
    const kept = m.parked.fetchRemove(from).?.value;
    m.parked.putAssumeCapacity(to, kept);
    return .ok;
}

fn auxFree(mp: *anyopaque, handle: abi.Handle) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    const sn = snapOf(handle) orelse return;
    if (sn.tp_id != 0) dsv41.tpSnap(m.mdl, .free, sn.tp_id, 0);
    sn.deinit(gpa);
    gpa.destroy(sn);
}

fn auxBytes(_: *anyopaque, handle: abi.Handle) callconv(.c) u64 {
    const sn = snapOf(handle) orelse return 0;
    return sn.bytes();
}

fn auxImportPlan(mp: *anyopaque, header: abi.Str, out: *u64) callconv(.c) Verdict {
    out.* = 0;
    if (!auxEnabled(mp)) return Verdict.refuse(.unsupported, "deepseek_v41: auxiliary cache requires an unpaired instance");
    const m: *Model = @ptrCast(@alignCast(mp));
    out.* = (dsv41.snapshotImportPlan(m.mdl, header.slice()) catch |e| return Verdict.named(.failed, @errorName(e))).peak;
    return .ok;
}

fn auxImportPlanDetails(mp: *anyopaque, header: abi.Str, out: *abi.AuxImportPlan) callconv(.c) Verdict {
    out.* = .{};
    if (!auxEnabled(mp)) return Verdict.refuse(.unsupported, "deepseek_v41: auxiliary cache requires an unpaired instance");
    const m: *Model = @ptrCast(@alignCast(mp));
    const plan = dsv41.snapshotImportPlan(m.mdl, header.slice()) catch |e| return Verdict.named(.failed, @errorName(e));
    out.peak = plan.peak;
    out.loaded = plan.loaded;
    out.destination = plan.destination;
    return .ok;
}

fn auxExportArrays(mp: *anyopaque, handle: abi.Handle, out: *abi.AuxExport) callconv(.c) Verdict {
    if (out.size < @sizeOf(abi.AuxExport)) return Verdict.refuse(.unsupported, "deepseek_v41: export storage is too short");
    out.tensor_len = 0;
    out.names_len = 0;
    out.header_len = 0;
    if (!auxEnabled(mp)) return Verdict.refuse(.unsupported, "deepseek_v41: auxiliary cache requires an unpaired instance");
    const sn = snapOf(handle) orelse return Verdict.refuse(.failed, "deepseek_v41: no snapshot to export");
    const m: *Model = @ptrCast(@alignCast(mp));
    dsv41.exportSnapshot(m.mdl, sn, out) catch |e| return Verdict.named(.failed, @errorName(e));
    return .ok;
}

fn auxImportArrays(mp: *anyopaque, ids: abi.Span(u32), header: abi.Str, arrays: abi.Span(abi.AuxTensor), out: *abi.Handle) callconv(.c) Verdict {
    out.* = null;
    if (!auxEnabled(mp)) return Verdict.refuse(.unsupported, "deepseek_v41: auxiliary cache requires an unpaired instance");
    const m: *Model = @ptrCast(@alignCast(mp));
    const sn = dsv41.importSnapshot(m.mdl, gpa, ids.slice(), header.slice(), arrays.slice()) catch |e| return Verdict.named(.failed, @errorName(e));
    if (m.mdl.tp != null) {
        // Rank 0's snapshot holds the worker's cache too (`dsv41.tpLoadPlan`): it goes over under a new id.
        m.tp_snaps += 1;
        sn.tp_id = m.tp_snaps;
        dsv41.tpLoad(m.mdl, gpa, sn) catch |e| {
            auxFree(mp, sn);
            return Verdict.named(.failed, @errorName(e));
        };
    }
    out.* = sn;
    return .ok;
}

/// The load reads its Engram tables from disk per lookup and drops the tensors it never loads
/// (`dsv41.residentDiskBytes`); the `mtp` setting decides the DSpark stages.
fn residentBytes(p: *const abi.Parsed, model_dir: abi.Str, settings_json: abi.Str, shards: u64, out: *u64) callconv(.c) Verdict {
    out.* = dsv41.residentDiskBytes(gpa, model_dir.slice(), config.of(p), mtpSetting(settings_json.slice()), shards) catch |e| return Verdict.named(.failed, @errorName(e));
    if (glp_stack.launchFor(model_dir.slice())) |armed| {
        defer glp_stack.releaseVector(armed.vector);
        out.* += dsv41_glp.residentBytes(armed);
    }
    return .ok;
}

/// The tiny pack the conformance suite runs: the oracle's pipe layout without Engram or DSpark.
pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    return .{ .files = try fixture.v41Files(a, 7) };
}

// ── tests ──

/// The Engram LRU every load of a pack with Engram layers bills.
fn lru() u64 {
    return @import("decode/engram_decode.zig").billBytes(env.span(.MLX_SERVE_DSV41_ENGRAM_LRU_MB));
}

/// `residentBytes` over the Engram fixture (`engram.writeAffineFixture`) in `dir`, from `shards` bytes.
fn engramResident(dir: []const u8, settings_json: []const u8, shards: u64) !u64 {
    var c: config.Config = .{ .model_type = "deepseek_v41", .dsv41_n_engram_layers = 1, .dsv41_engram_head_dim = 64 };
    c.dsv41_engram_layers[0] = 1;
    c.dsv41_engram_rows[0] = 4;
    var out: u64 = 0;
    const v = residentBytes(&.{ .private = &c }, .of(dir), .of(settings_json), shards, &out);
    if (!v.isOk()) return error.Refused;
    return out;
}

test "deepseek_v41 bank: the host's ask reaches the bank; an older host's is the ctx_size setting" {
    const dir: abi.PackDir = undefined;
    const parsed: abi.Parsed = .{};
    var ctx: abi.LoadCtx = .{ .model_dir = .{}, .dir = &dir, .parsed = &parsed, .settings_json = .of("{\"ctx_size\":65536}"), .served_context = 1_048_576, .served_ask = .auto };
    try std.testing.expectEqual(@as(u64, 1_048_576), bankAsk(&ctx).bound);
    try std.testing.expect(bankAsk(&ctx).exact == null);
    ctx.served_ask = .exact;
    ctx.served_context = 131_072;
    try std.testing.expectEqual(@as(?u64, 131_072), bankAsk(&ctx).exact);
    ctx.size = @offsetOf(abi.LoadCtx, "served_context");
    try std.testing.expectEqual(@as(?u64, 65_536), bankAsk(&ctx).exact);
}

test "deepseek_v41 bank: a plain pack's bank serves the asked context or its top rung under the host's bound, never past it" {
    // The plain pack's bank used to bill 262144 whatever the host advertised (1048576).
    try std.testing.expectEqual(@as(u64, 262_144), packBankContext(.{ .bound = 1_048_576 }));
    try std.testing.expectEqual(@as(u64, 131_072), packBankContext(.{ .bound = 131_072 }));
    try std.testing.expectEqual(@as(u64, 100_000), packBankContext(.{ .at_most = 100_000 }));
    // `--ctx-size` past the top rung is an ask, not a bound: the pack's rows do not grow with it.
    try std.testing.expectEqual(@as(u64, 1_048_576), packBankContext(.{ .at_most = 1_048_576 }));
    try std.testing.expectEqual(@as(u64, 500_000), packBankContext(.{ .exact = 500_000 }));
}

test "deepseek_v41 resident bill: a --mlx-gguf set (a file, not a pack dir) bills what its loader keeps" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try td.dir.writeFile(io, .{ .sub_path = "set-00001-of-00004.gguf", .data = "GGUF" });
    var buf: [512]u8 = undefined;
    const root = buf[0..try td.dir.realPath(io, &buf)];
    var pb: [600]u8 = undefined;
    const path = try std.fmt.bufPrint(&pb, "{s}/set-00001-of-00004.gguf", .{root});
    var c: config.Config = .{ .model_type = "deepseek_v41" };
    var out: u64 = 0;
    try std.testing.expect(residentBytes(&.{ .private = &c }, .of(path), .of(""), 10_000, &out).isOk());
    try std.testing.expectEqual(@as(u64, 10_000), out);
}

test "deepseek_v41 resident bill: the Engram tables it preads bill their LRU, not their shards" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try @import("engram.zig").writeAffineFixture(io, td.dir, "");
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    try std.testing.expectEqual(10_000 - 288 + lru(), try engramResident(dir, "", 10_000));
}

test "deepseek_v41 resident bill: neither the vision tower nor DSpark stages that will not load" {
    @import("../../env.zig").unset(.MLX_SERVE_DSV4_DSPARK); // test-order hygiene: `--dspark` (and tests) force the stages on
    const io = std.Io.Threaded.global_single_threaded.io();
    var td = std.testing.tmpDir(.{});
    defer td.cleanup();
    try @import("engram.zig").writeAffineFixture(io, td.dir, "");
    const hdr = "{\"layers.0.attn_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[8],\"data_offsets\":[0,16]}," ++
        "\"vision.patch.weight\":{\"dtype\":\"BF16\",\"shape\":[16],\"data_offsets\":[16,48]}," ++
        "\"language_model.mtp.0.norm.weight\":{\"dtype\":\"BF16\",\"shape\":[32],\"data_offsets\":[48,112]}}";
    var shard: [8 + hdr.len + 112]u8 = @splat(0);
    std.mem.writeInt(u64, shard[0..8], hdr.len, .little);
    @memcpy(shard[8..][0..hdr.len], hdr);
    try td.dir.writeFile(io, .{ .sub_path = "model-00002.safetensors", .data = &shard });
    const e = "layers.1.engram.embed.";
    try td.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{" ++
        "\"" ++ e ++ "weight\":\"model-00001.safetensors\",\"" ++ e ++ "scales\":\"model-00001.safetensors\",\"" ++ e ++ "biases\":\"model-00001.safetensors\"," ++
        "\"layers.0.attn_norm.weight\":\"model-00002.safetensors\",\"vision.patch.weight\":\"model-00002.safetensors\"," ++
        "\"language_model.mtp.0.norm.weight\":\"model-00002.safetensors\"}}" });
    var buf: [512]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(io, &buf)];
    // The stages load by default; the tower never does.
    try std.testing.expectEqual(10_000 - 288 - 32 + lru(), try engramResident(dir, "", 10_000));
    try std.testing.expectEqual(10_000 - 288 - 32 - 64 + lru(), try engramResident(dir, "{\"mtp\":false}", 10_000));
}

test "deepseek_v41 tap: a diag value that names no directory is off, not a directory in the server's cwd" {
    // `=0` is off and the bare token reads `1`: arming on either writes a prompt's stream into ./0 or ./1.
    try std.testing.expectEqual(@as(?[]const u8, null), tapDir(""));
    try std.testing.expectEqual(@as(?[]const u8, null), tapDir("0"));
    try std.testing.expectEqual(@as(?[]const u8, null), tapDir("1"));
    // A value at the diag buffer's width may be a path the buffer cut, so it decides no directory.
    var wide: [env.diag_value_max]u8 = undefined;
    @memset(&wide, 'x');
    try std.testing.expectEqual(@as(?[]const u8, null), tapDir(&wide));
    // A path whose first segment starts with 0 or 1 is still a path.
    try std.testing.expectEqualStrings("/tmp/tap", tapDir("/tmp/tap").?);
    try std.testing.expectEqualStrings("0/tap", tapDir("0/tap").?);
    try std.testing.expectEqualStrings("1/tap", tapDir("1/tap").?);
}

test "deepseek_v41 probe: paired final site n_layers is remote when pair ends at n_layers" {
    const tail_remote: dsv41.Pair = .{ .lo = 4, .hi = 8, .worker = false };
    try std.testing.expect(!probeLayerOnRemotePair(tail_remote, 8, 3));
    try std.testing.expect(probeLayerOnRemotePair(tail_remote, 8, 4));
    try std.testing.expect(probeLayerOnRemotePair(tail_remote, 8, 7));
    try std.testing.expect(probeLayerOnRemotePair(tail_remote, 8, 8));

    const mid_remote: dsv41.Pair = .{ .lo = 2, .hi = 6, .worker = false };
    try std.testing.expect(!probeLayerOnRemotePair(mid_remote, 8, 1));
    try std.testing.expect(probeLayerOnRemotePair(mid_remote, 8, 2));
    try std.testing.expect(probeLayerOnRemotePair(mid_remote, 8, 5));
    try std.testing.expect(!probeLayerOnRemotePair(mid_remote, 8, 6));
    try std.testing.expect(!probeLayerOnRemotePair(mid_remote, 8, 8));

    const all_remote: dsv41.Pair = .{ .lo = 0, .hi = 8, .worker = false };
    try std.testing.expect(probeLayerOnRemotePair(all_remote, 8, 0));
    try std.testing.expect(probeLayerOnRemotePair(all_remote, 8, 8));
}

test "deepseek_v41 model shell: dirty heap allocations zero tp_snaps and bank_context" {
    var raw: [@sizeOf(Model)]u8 align(@alignOf(Model)) = @splat(0x7a);
    const m: *Model = @ptrCast(&raw);
    const cfg: config.Config = .{ .model_type = "deepseek_v41" };
    initModelShell(m, &cfg, .{}, .{ .ctx = null });
    try std.testing.expectEqual(@as(u64, 0), m.tp_snaps);
    try std.testing.expectEqual(@as(u64, 0), m.bank_context);
    try std.testing.expectEqual(@as(u32, 0), m.owner);
    try std.testing.expect(m.idle == null);
    try std.testing.expect(m.vision_dir == null);
}

test {
    _ = config;
    _ = bill_mod;
    _ = media;
    _ = @import("contract.zig");
    _ = @import("decode/decode.zig");
    _ = @import("ablation_test.zig");
    _ = @import("glp.zig");
    _ = ablation.probe;
}
