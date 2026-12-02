//! `MLX_SERVE_INKLING2_PF_INT8` (inexact, NAX only): Inkling 2's int8 accelerator for prompt chunks past
//! `kernels.packed_rows`, built at load beside the packed weights, which one row, verifies and batched slots keep.
//!   Level 1: the trunk's projections (`layers.TrunkSlot`) on w8a8's int8 GEMM: the input and the weight rotated by
//!            its block-256 Hadamard transform, one f32 scale a row each (`sdk/blocks/dit/w8a8.zig`).
//!   Level 2: level 1, and the routed experts on w8a8's grouped GEMM from an int8 copy of each bank
//!            (`experts_i8.zig`).
//! A prompt chunk's activations leave their producers rotated and quantized as the GEMM reads them: the inputs of q, k
//! and v from `pre` and the later passes' `norm` (`pre_kernel`, `norm_kernel`), o's from its output gate
//! (`gated_kernel`), each bit for bit w8a8's `quantize` of the bf16 rows the unfused path makes.
//! One owner decides what a load builds: `Plan.of`, a pure function of the level and the facts. The bill
//! (`billBytes`, the plugin's `resident_bytes`) and the builders (`trunkLoad`, `experts_i8.loadCopies`) both read
//! it, so the bill can over-bill but never under-bill. The embedding (a gather), the head, the router and the
//! message gates stay exact.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const nax_gate = @import("../../sdk/blocks/linear/verify_qmm_nax.zig");
const log = @import("../../sdk/util/log.zig");
const w8a8 = @import("../../sdk/blocks/dit/w8a8.zig");
const Owned = @import("../llama/load.zig").Owned;
const config = @import("config.zig");
const layers = @import("layers.zig");
const kernels = @import("kernels.zig");
const experts_i8 = @import("experts_i8.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;

const Graph = ops.Graph;
const Array = ops.Array;
const Config = config.Config;
const Layer = layers.Layer;
const Linear = layers.Linear;
const Slot = layers.TrunkSlot;
const Trunk8 = layers.Trunk8;
const gpa = std.heap.c_allocator;

/// What a load knows about where it runs. The bill sees the device and the host's decline (`billBytes`), not the
/// stream, so a CPU stream bills a plan it does not build: an over-bill, never an under-bill.
pub const Facts = struct {
    nax: bool = true,
    gpu: bool = true,
    /// The host declined the accelerator (`"accel":false`): the load cannot fit it.
    declined: bool = false,
};

/// What a load builds: the trunk's int8 projections, and at level 2 the experts' int8 copies; nothing at level 0, or
/// with `inert` naming why.
pub const Plan = struct {
    level: u32 = 0,
    trunk: bool = false,
    experts: bool = false,
    inert: ?[]const u8 = null,

    /// The one decision.
    pub fn of(lv: u32, f: Facts) Plan {
        if (lv != 1 and lv != 2) return .{};
        const why: ?[]const u8 = if (f.declined) "it does not fit beside the packed weights (the load declined it)" else if (!f.nax) "it needs NAX (the M5 matrix units)" else if (!f.gpu) "it needs a GPU stream" else null;
        if (why != null) return .{ .level = lv, .inert = why };
        return .{ .level = lv, .trunk = true, .experts = lv == 2 };
    }

    /// The plan's int8 bytes at `c`'s shapes: the trunk's (`trunkBytes`) and the experts' (`experts_i8.copyBytes`).
    pub fn residentBytes(p: Plan, c: *const Config) u64 {
        return (if (p.trunk) trunkBytes(c) else 0) + (if (p.experts) experts_i8.copyBytes(c) else 0);
    }
};

/// Whether a layer holds slot `s`: every layer its joined q | gate | r | sink and its output projection; a sliding
/// layer its joined k | v; a global layer, and a looped one (whose later passes give k and v their own inputs), its
/// k and v; a global layer its dynamic convs' kernel projections.
pub fn holds(global: bool, looped: bool, s: Slot) bool {
    return switch (s) {
        .q4, .o => true,
        .kv => !global,
        .k, .v => global or looped,
        .k_dyn, .v_dyn => global,
    };
}

/// (N, K) of slot `s` at `c`'s shapes.
pub fn shape(c: *const Config, s: Slot) [2]u64 {
    const h: u64 = c.hidden_size;
    const heads: u64 = c.num_attention_heads;
    const qw = heads * c.head_dim;
    const kvw = @as(u64, c.num_key_value_heads) * c.head_dim;
    return switch (s) {
        .q4 => .{ 2 * qw + heads * c.d_rel + heads, h },
        .kv => .{ 2 * kvw, h },
        .k, .v => .{ kvw, h },
        .k_dyn, .v_dyn => .{ @as(u64, c.num_key_value_heads) * c.sconv_kernel, h },
        .o => .{ h, qw },
    };
}

fn pad64(x: anytype) @TypeOf(x) {
    return @divTrunc(x + 63, 64) * 64;
}

/// Bytes of slot `s`'s int8 copy at `c`'s shapes: a byte a weight and an f32 scale a row, the rows padded to 64; 0
/// for a K the rotation's block does not divide.
fn slotBytes(c: *const Config, s: Slot) u64 {
    const nk = shape(c, s);
    if (nk[1] % @as(u64, @intCast(w8a8.BLOCK)) != 0) return 0;
    return pad64(nk[0]) * (nk[1] + 4);
}

fn loopedLayer(c: *const Config, i: usize) bool {
    return c.core() > 0 and i >= c.core_start and i < c.core_end;
}

/// The level-1 bill: every layer's slots.
pub fn trunkBytes(c: *const Config) u64 {
    var b: u64 = 0;
    for (0..c.num_hidden_layers) |i| inline for (comptime std.enums.values(Slot)) |s| {
        if (holds(c.global[i], loopedLayer(c, i), s)) b += slotBytes(c, s);
    };
    return b;
}

/// Whether the host's load settings decline the accelerator (`"accel":false`).
pub fn declinedBy(settings_json: []const u8) bool {
    if (settings_json.len == 0) return false;
    const S = struct { accel: bool = true };
    const p = std.json.parseFromSlice(S, gpa, settings_json, .{ .ignore_unknown_fields = true }) catch return false;
    defer p.deinit();
    return !p.value.accel;
}

/// The bill of the plan a load under `settings_json` builds (beside the pack's shards, `plugin.residentBytes`).
pub fn billBytes(c: *const Config, settings_json: []const u8) u64 {
    return Plan.of(config.pfInt8(), .{ .nax = nax_gate.verifyQmmNaxAvailable(), .declined = declinedBy(settings_json) }).residentBytes(c);
}

/// The plan of a load on stream `st` under `settings_json`, its inert reason logged.
pub fn loadPlan(st: mlx.mlx_stream, settings_json: []const u8) Plan {
    const p = Plan.of(config.pfInt8(), .{ .nax = nax_gate.verifyQmmNaxAvailable(), .gpu = mlx.streamIsGpu(st), .declined = declinedBy(settings_json) });
    if (p.inert) |why| log.info("[inkling2] MLX_SERVE_INKLING2_PF_INT8={d} inert: {s}; the exact path serves\n", .{ p.level, why });
    return p;
}

/// The linear of slot `s` in layer `L`, where the layer has it.
fn linOf(L: *const Layer, s: Slot) ?*const Linear {
    return switch (s) {
        .q4 => if (L.join_q.built()) &L.join_q.lin else null,
        .kv => if (L.join_kv.built()) &L.join_kv.lin else null,
        .k => &L.k,
        .v => &L.v,
        .k_dyn => if (L.k_conv == .dynamic) &L.k_conv.dynamic.proj else null,
        .v_dyn => if (L.v_conv == .dynamic) &L.v_conv.dynamic.proj else null,
        .o => &L.o,
    };
}

/// The int8 copy of `l` for slot shape `want`: w8a8's, from an affine pack's weight (`fromAffine`), a dense one
/// (`fromDense`) or another quantized layout's dequantized values, its rows padded with zeros to the GEMM's 64-wide
/// tile. Null, named in the log, for a projection the GEMM or the bill does not take.
fn weightOf(st: mlx.mlx_stream, l: *const Linear, want: [2]u64) !?Trunk8 {
    if (l.ext != null or l.rht != null or l.ternary or l.bias.ctx != null or l.mode == .gguf) {
        kernels.declined(.pf_int8, "a trunk projection that is an outside, rotated, ternary, biased or GGUF weight");
        return null;
    }
    const sh = ops.shape(l.w);
    if (sh.len != 2) return null;
    const n = sh[0];
    const k: c_int = if (l.s.ctx == null) sh[1] else ops.shape(l.s)[1] * @as(c_int, @intCast(l.group_size));
    if (@as(u64, @intCast(pad64(n))) != pad64(want[0]) or @as(u64, @intCast(k)) != want[1] or @rem(k, w8a8.BLOCK) != 0) {
        kernels.declined(.pf_int8, "a trunk projection off the bill's shape");
        return null;
    }
    var w = if (l.s.ctx == null)
        try w8a8.Weight.fromDense(l.w, st)
    else if (l.mode == .affine and l.b.ctx != null)
        try w8a8.Weight.fromAffine(l.w, l.s, l.b, l.bits, l.group_size, st)
    else blk: {
        var g = Graph.init(gpa, st);
        defer g.deinit();
        const dq = try g.call(mlx.mlx_dequantize, .{ l.w, l.s, l.b, mlx.mlx_optional_int.some(@intCast(l.group_size)), mlx.mlx_optional_int.some(@intCast(l.bits)), l.mode.cstr(), Array{}, mlx.mlx_optional_dtype{ .value = .float32, .has_value = true } });
        break :blk try w8a8.Weight.fromDense(dq, st);
    };
    errdefer w.deinit();
    if (@rem(n, 64) != 0) try padRows(&w, st);
    return .{ .w = w, .n = n };
}

/// `w`'s rows padded with zero rows (and zero scales) to a multiple of 64.
fn padRows(w: *w8a8.Weight, st: mlx.mlx_stream) !void {
    var g = Graph.init(gpa, st);
    defer g.deinit();
    const extra = pad64(w.n) - w.n;
    const q = try g.contiguous(try g.concat(&.{ w.wq, try g.zeros(&.{ extra, w.k }, .int8) }, 0));
    const s = try g.concat(&.{ w.ws, try g.zeros(&.{extra}, .float32) }, 0);
    try ops.evalMany(&.{ q, s });
    const out: w8a8.Weight = .{ .wq = g.escape(q), .ws = g.escape(s), .n = w.n + extra, .k = w.k };
    w.deinit();
    w.* = out;
}

/// At load: the plan's int8 trunk projections into each layer's `trunk8`, which `o` owns, so no prompt makes one.
/// Fails where it built more than the bill holds (`trunkBytes`).
pub fn trunkLoad(o: *Owned, st: mlx.mlx_stream, c: *const Config, all: []Layer, plan: Plan) !void {
    if (!plan.trunk) return;
    const t0 = nowUs();
    var count: u32 = 0;
    var bytes: u64 = 0;
    for (all) |*L| inline for (comptime std.enums.values(Slot)) |s| {
        if (holds(L.global, L.gates != null, s)) if (linOf(L, s)) |l| {
            if (try weightOf(st, l, shape(c, s))) |t| {
                o.own(t.w.wq) catch |err| {
                    var w = t.w;
                    w.deinit();
                    return err;
                };
                o.own(t.w.ws) catch |err| {
                    _ = mlx.mlx_array_free(t.w.ws);
                    return err;
                };
                L.trunk8[@backingInt(s)] = t;
                count += 1;
                bytes += @as(u64, @intCast(t.w.n)) * (@as(u64, @intCast(t.w.k)) + 4);
            }
        };
    };
    if (bytes > trunkBytes(c)) {
        log.err("[inkling2] MLX_SERVE_INKLING2_PF_INT8={d}: built {d} bytes of int8 trunk projections, past the {d} the bill holds\n", .{ plan.level, bytes, trunkBytes(c) });
        return error.Inkling2Int8OverBill;
    }
    log.info("[inkling2] MLX_SERVE_INKLING2_PF_INT8={d} built at load: trunk, {d} int8 projections ({d} layers), {d:.2} GB, {d:.0} ms\n", .{ plan.level, count, all.len, @as(f64, @floatFromInt(bytes)) / 1e9, @as(f64, @floatFromInt(nowUs() - t0)) / 1000 });
}

fn nowUs() i64 {
    return @import("../../sdk/util/io_util.zig").nowUsMonotonic(std.Io.Threaded.global_single_threaded.io());
}

/// The GEMM test's planted bug: the input's rows a row late.
pub const trunk_plant = @import("../../sdk/util/shared.zig").Shared(bool, "inkling2_pf_int8_trunk_plant", false);
/// A test's switch to the unfused quantize (`quantized` on the producers' bf16 rows), the fused path's reference.
pub const fused_off = @import("../../sdk/util/shared.zig").Shared(bool, "inkling2_pf_int8_fused_off", false);

const rq_header = kernelSource("plugins/inkling2/kernels/rq_header.metal");
const rq_tail = kernelSource("plugins/inkling2/kernels/rq_rows.metal");
/// Main's `pre` and `norm_row` kernels with their X rotated and quantized: main's text, a head staging X, the tail.
pub var pre_kernel: kernels.Kernel = .{ .name = "msv_inkling2_pre_rq", .ins = &(kernels.pre_ins.* ++ [_][*:0]const u8{"SIGNS"}), .outs = &(kernels.pre_outs.* ++ [_][*:0]const u8{ "XQ", "XS" }), .source = kernelSource("plugins/inkling2/kernels/pre.metal") ++ kernelSource("plugins/inkling2/kernels/pre_rq.metal") ++ rq_tail, .header = rq_header };
pub var norm_kernel: kernels.Kernel = .{ .name = "msv_inkling2_norm_row_rq", .ins = &(kernels.norm_ins.* ++ [_][*:0]const u8{"SIGNS"}), .outs = &.{ "X", "SCORES", "XQ", "XS" }, .source = kernelSource("plugins/inkling2/kernels/norm.metal") ++ kernelSource("plugins/inkling2/kernels/norm_rq.metal") ++ rq_tail, .header = rq_header };
/// `gated` and the quantize of its rows in one launch.
pub var gated_kernel: kernels.Kernel = .{ .name = "msv_inkling2_gated_rq", .ins = &.{ "ATT", "GATE", "SIGNS" }, .outs = &.{ "XQ", "XS" }, .source = kernelSource("plugins/inkling2/kernels/gated_rq.metal"), .header = rq_header };

/// Set when a twin's threadgroup is refused: the process keeps main's producers and the unfused quantize.
pub const twin_refused = @import("../../sdk/util/shared.zig").Shared(bool, "inkling2_pf_int8_twin_refused", false);

/// w8a8's ±1 vector over `k` in `dt`, which the rotation of both sides of a GEMM reads.
pub fn signs(g: *const Graph, k: c_int, dt: ops.Dtype) !Array {
    return w8a8.signsFor(k, dt, g.s);
}

/// The int8 copies q, k and v read, from one input (`one`) or their own: null where the layer lacks one.
const Qkv = struct { q4: *const Trunk8, kv: ?*const Trunk8, k: ?*const Trunk8, v: ?*const Trunk8, kd: ?*const Trunk8, vd: ?*const Trunk8 };

fn qkvSlots(L: *const Layer, one: bool) ?Qkv {
    const q = Qkv{ .q4 = slot(L, .q4) orelse return null, .kv = if (one) slot(L, .kv) else null, .k = slot(L, .k), .v = slot(L, .v), .kd = slot(L, .k_dyn), .vd = slot(L, .v_dyn) };
    if (q.kv == null and (q.k == null or q.v == null)) return null;
    if (L.k_conv == .dynamic and (q.kd == null or q.vd == null)) return null;
    return q;
}

/// Whether a prompt chunk's `rows` rows are the int8 path's: past `kernels.packed_rows`, bf16 or f16, on a GPU stream.
fn takesRows(g: *const Graph, ld: kernels.Load, m: c_int, dt: ops.Dtype) bool {
    return !fused_off.get().* and ld == .prompt and mlx.streamIsGpu(g.s) and m > kernels.packed_rows and (dt == .bfloat16 or dt == .float16);
}

/// Whether a visit's q, k and v, off `inputs` (1 or 3) producer rows, take the int8 path: their producer then writes
/// the quantized rows (`kernels.preAt`).
pub fn takesQkv(g: *const Graph, ld: kernels.Load, L: *const Layer, m: c_int, inputs: c_int, dt: ops.Dtype) bool {
    return takesRows(g, ld, m, dt) and qkvSlots(L, inputs == 1) != null;
}

/// Whether a visit's output projection takes the int8 path: its read then comes ungated, for `gatedRows`.
pub fn takesO(g: *const Graph, ld: kernels.Load, L: *const Layer, m: c_int, dt: ops.Dtype) bool {
    return slot(L, .o) != null and takesRows(g, ld, m, dt);
}

/// `kernels.normRows` over a later pass's three streams `y` `[3, S, D]` f32, and their rows rotated and quantized:
/// { X, XQ `[3, S, D]` int8, XS `[3, S]` f32 }. Null where the norm does not run a threadgroup a row.
pub fn normRows(g: *Graph, ld: kernels.Load, cfg: *const Config, consts: *const layers.Consts, y: Array, nw: [3]Array, dt: ops.Dtype) !?[3]Array {
    const d: c_int = @intCast(cfg.hidden_size);
    const n = ops.shape(y)[0];
    const m = ops.shape(y)[1];
    const tg = kernels.streamGroup(cfg.hidden_size) orelse return null;
    if (twin_refused.get().* or !kernels.streamRow(ld, m, d, tg)) return null;
    const eps = if (consts.eps.ctx != null) consts.eps else try g.fromSlice(f32, &.{cfg.rms_norm_eps}, &.{1});
    const o = kernels.launchGrid(g, &norm_kernel, &.{ y, nw[0], nw[1], nw[2], y, eps, try signs(g, d, dt) }, 4, .{
        .{ .shape = &.{ n, m, d }, .dtype = dt },
        kernels.unused,
        .{ .shape = &.{ n, m, d }, .dtype = .int8 },
        .{ .shape = &.{ n, m }, .dtype = .float32 },
    }, .{ tg, m, 1 }, .{ tg, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } }, .{ "TG", .{ .int = tg } }, .{ "D", .{ .int = d } }, .{ "J", .{ .int = n } }, .{ "E", .{ .int = 0 } },
        .{ "ROW", .{ .int = 1 } },
    }) catch |e| if (e == error.ThreadLimit) {
        twin_refused.get().* = true;
        return null;
    } else return e;
    kernels.engaged(.pf_int8_fused_rq);
    return .{ o[0], o[2], o[3] };
}

/// The output projection of a prompt chunk's ungated attention rows `att` (`S * H * hd` values) under their output
/// gate `gate` (f32, as many): `gated` and the quantize in one launch, then the GEMM, `[1, S, hidden]`. Null where
/// the int8 path does not take them.
pub fn gatedRows(g: *Graph, ld: kernels.Load, L: *const Layer, att: Array, gate: Array) !?Array {
    const t = slot(L, .o) orelse return null;
    const n = mlx.mlx_array_size(att);
    const k: usize = @intCast(t.w.k);
    if (twin_refused.get().* or n % k != 0 or mlx.mlx_array_size(gate) != n or ops.dtype(gate) != .float32) return null;
    const m: c_int = @intCast(n / k);
    const dt = ops.dtype(att);
    if (!takesO(g, ld, L, m, dt)) return null;
    const act = (try gatedAct(g, att, gate, t.w.k)) orelse return null;
    return try applyAs(g, act, t, dt, &.{ 1, m });
}

/// `quantized(gated(att, gate))` in one launch (`gated_rq.metal`), rows of `k`; `g` owns it. Null where the
/// threadgroup is refused.
pub fn gatedAct(g: *Graph, att: Array, gate: Array, k: c_int) !?w8a8.Act {
    const m: c_int = @intCast(mlx.mlx_array_size(att) / @as(usize, @intCast(k)));
    const dt = ops.dtype(att);
    const o = kernels.launchGrid(g, &gated_kernel, &.{ att, gate, try signs(g, k, dt) }, 2, .{
        .{ .shape = &.{ m, k }, .dtype = .int8 },
        .{ .shape = &.{m}, .dtype = .float32 },
    }, .{ 256, m, 1 }, .{ 256, 1, 1 }, &.{ .{ "T", .{ .dtype = dt } }, .{ "D", .{ .int = k } } }) catch |e| if (e == error.ThreadLimit) {
        twin_refused.get().* = true;
        return null;
    } else return e;
    kernels.engaged(.pf_int8_fused_rq);
    return .{ .xq = o[0], .xs = o[1] };
}

/// Whether `x` (`[..., K]`) is a prompt chunk's rows the int8 path takes: past `kernels.packed_rows`, bf16 or f16, on
/// a GPU stream.
fn takes(g: *const Graph, ld: kernels.Load, x: Array) bool {
    const sh = ops.shape(x);
    if (ld != .prompt or !mlx.streamIsGpu(g.s) or sh.len == 0) return false;
    const dt = ops.dtype(x);
    if (dt != .bfloat16 and dt != .float16) return false;
    return mlx.mlx_array_size(x) / @as(usize, @intCast(sh[sh.len - 1])) > kernels.packed_rows;
}

/// `x` `[..., K]` rotated and quantized as w8a8's GEMM reads it (one row a row of x). The caller frees it.
fn quantized(g: *Graph, x: Array) !w8a8.Act {
    const sh = ops.shape(x);
    const k = sh[sh.len - 1];
    const m: c_int = @intCast(mlx.mlx_array_size(x) / @as(usize, @intCast(k)));
    var x2 = try g.reshape(x, &.{ m, k });
    if (trunk_plant.get().*) x2 = try g.concat(&.{ try g.sliceAxis(x2, 0, 1, m), try g.sliceAxis(x2, 0, 0, 1) }, 0);
    return w8a8.quantize(x2, g.s);
}

/// `act` (of `x`) times `t`: `[..., n]` in x's dtype.
fn apply(g: *Graph, act: w8a8.Act, t: *const Trunk8, x: Array) !Array {
    const sh = ops.shape(x);
    return applyAs(g, act, t, ops.dtype(x), sh[0 .. sh.len - 1]);
}

/// `act` times `t`: `[lead..., n]` in `dt`.
fn applyAs(g: *Graph, act: w8a8.Act, t: *const Trunk8, dt: ops.Dtype, lead: []const c_int) !Array {
    const y = try g.adopt(try w8a8.gemm(act, &t.w, dt, false, g.s));
    var osh: [8]c_int = undefined;
    @memcpy(osh[0..lead.len], lead);
    osh[lead.len] = t.w.n;
    const yr = try g.reshape(y, osh[0 .. lead.len + 1]);
    kernels.engaged(.pf_int8_trunk);
    return if (t.n == t.w.n) yr else g.sliceAxis(yr, lead.len, 0, t.n);
}

fn slot(L: *const Layer, s: Slot) ?*const Trunk8 {
    if (L.trunk8[@backingInt(s)]) |*t| return t;
    return null;
}

/// Slot `s` of `L` over a prompt chunk's rows `x`; null (the caller's exact path) where the layer holds no int8 copy
/// of it or the rows are not the int8 path's.
pub fn rows(g: *Graph, ld: kernels.Load, L: *const Layer, s: Slot, x: Array) !?Array {
    const t = slot(L, s) orelse return null;
    if (!takes(g, ld, x) or t.w.k != ops.shape(x)[ops.shape(x).len - 1]) return null;
    var act = try quantized(g, x);
    defer act.deinit();
    return try apply(g, act, t, x);
}

/// `layers.projections` of a prompt chunk on the int8 copies, each distinct input quantized once: q | gate | r |
/// sink, then k | v off one input or k and v off their own, then a global layer's conv taps. `pre`: the inputs' rows
/// as their producer quantized them (`[J, S, K]` int8, `[J, S]` f32, row j of input j). Null (the exact path) where a
/// slot the call needs has no copy or the rows are not the int8 path's.
pub fn projections(g: *Graph, ld: kernels.Load, L: *const Layer, qkv: [3]Array, pre: ?[2]Array) !?layers.Projections {
    for (qkv) |x| if (!takes(g, ld, x) or ops.dtype(x) != ops.dtype(qkv[0])) return null;
    const one = qkv[1].ctx == qkv[0].ctx and qkv[2].ctx == qkv[0].ctx;
    const sl = qkvSlots(L, one) orelse return null;
    // The quantized input each of q, k and v reads: one per distinct array.
    var acts: [3]?w8a8.Act = .{ null, null, null };
    defer if (pre == null) for (&acts) |*a| if (a.*) |*x| x.deinit();
    var at: [3]usize = .{ 0, 1, 2 };
    for (0..3) |i| {
        for (0..i) |j| if (qkv[j].ctx == qkv[i].ctx) {
            at[i] = at[j];
            break;
        };
        if (at[i] == i) acts[i] = if (pre) |p| try produced(g, p, i) else try quantized(g, qkv[i]);
    }
    var proj: [6]Array = undefined;
    const yq = try apply(g, acts[0].?, sl.q4, qkv[0]);
    for (proj[0..4], 0..) |*x, i| x.* = try L.join_q.part(g, yq, i);
    if (sl.kv) |t| {
        const y = try apply(g, acts[0].?, t, qkv[0]);
        for (proj[4..6], 0..) |*x, i| x.* = try L.join_kv.part(g, y, i);
    } else {
        proj[4] = try apply(g, acts[at[1]].?, sl.k.?, qkv[1]);
        proj[5] = try apply(g, acts[at[2]].?, sl.v.?, qkv[2]);
    }
    const dyn: ?[2]Array = if (L.k_conv == .dynamic) .{ try apply(g, acts[at[1]].?, sl.kd.?, qkv[1]), try apply(g, acts[at[2]].?, sl.vd.?, qkv[2]) } else null;
    return .{ .proj = proj, .dyn = dyn };
}

/// Input `j`'s rows of a producer's quantized rows `p`, as w8a8's GEMM reads them; `g` owns them.
fn produced(g: *Graph, p: [2]Array, j: usize) !w8a8.Act {
    const sh = ops.shape(p[0]);
    const at: c_int = @intCast(j);
    return .{ .xq = try g.reshape(try g.sliceAxis(p[0], 0, at, at + 1), &.{ sh[1], sh[2] }), .xs = try g.reshape(try g.sliceAxis(p[1], 0, at, at + 1), &.{sh[1]}) };
}

// ---- tests ----

const testing = std.testing;

/// Inkling 2 Mini's shapes: 24 layers, the middle 12 looped, every fourth global (a stand-in pattern: the bill counts
/// what each kind holds).
fn miniConfig() Config {
    var c: Config = undefined;
    c.hidden_size = 2304;
    c.num_hidden_layers = 24;
    c.num_attention_heads = 24;
    c.num_key_value_heads = 8;
    c.head_dim = 128;
    c.d_rel = 16;
    c.sconv_kernel = 4;
    c.num_experts = 128;
    c.moe_intermediate_size = 1152;
    c.core_start = 6;
    c.core_end = 18;
    c.passes = 3;
    c.global = @splat(false);
    for (0..24) |i| c.global[i] = i % 4 == 3;
    return c;
}

// Bar: level 0 (and any value but 1 or 2) builds and bills nothing; level 1 bills the trunk, level 2 the trunk and
// the experts' copies; a declined, non-NAX or CPU load is inert and bills nothing.
test "inkling2 pf_int8: the plan bills nothing at level 0, the trunk at level 1, the trunk and experts at level 2" {
    const c = miniConfig();
    for ([_]u32{ 0, 3, 7 }) |lv| {
        const p = Plan.of(lv, .{});
        try testing.expect(!p.trunk and !p.experts and p.inert == null);
        try testing.expectEqual(@as(u64, 0), p.residentBytes(&c));
    }
    // Per layer: q | gate | r | sink 6,592 x 2,308 and o 2,304 x 3,076; a sliding layer k | v 2,048 x 2,308; a global
    // or looped one k and v 1,024 x 2,308 each; a global one two conv projections 64 x 2,308.
    const q4o: u64 = 6592 * 2308 + 2304 * 3076;
    const kv: u64 = 2048 * 2308;
    const kandv: u64 = 2 * 1024 * 2308;
    const taps: u64 = 2 * 64 * 2308;
    var want: u64 = 0;
    for (0..24) |i| {
        const global = i % 4 == 3;
        const loop = i >= 6 and i < 18;
        want += q4o + (if (global) 0 else kv) + (if (global or loop) kandv else 0) + (if (global) taps else 0);
    }
    try testing.expectEqual(want, trunkBytes(&c));
    try testing.expectEqual(want, Plan.of(1, .{}).residentBytes(&c));
    try testing.expectEqual(want + 25_480_396_800, Plan.of(2, .{}).residentBytes(&c));
    for ([_]Facts{ .{ .declined = true }, .{ .nax = false }, .{ .gpu = false } }) |f| {
        const p = Plan.of(2, f);
        try testing.expect(p.inert != null and !p.trunk and !p.experts);
        try testing.expectEqual(@as(u64, 0), p.residentBytes(&c));
    }
}

test "inkling2 pf_int8: the load settings decline the accelerator only with accel false" {
    try testing.expect(declinedBy("{\"accel\":false}"));
    try testing.expect(declinedBy("{\"mtp\":false,\"accel\":false}"));
    try testing.expect(!declinedBy(""));
    try testing.expect(!declinedBy("{}"));
    try testing.expect(!declinedBy("{\"mtp\":false}"));
}

// Bar: the load's bill beside the shards is 0 with the switch unset or 0 (the base's bill exactly), the level's plan
// on this device at 1 and 2, and 0 when the host's load settings decline it.
test "inkling2 pf_int8: the resident bill adds the level's bytes, nothing at level 0 or when declined" {
    const env = @import("../../env.zig");
    const c = miniConfig();
    for ([_]?[*:0]const u8{ null, "0" }) |v| {
        const ov = env.override(.MLX_SERVE_INKLING2_PF_INT8, v);
        defer ov.restore();
        try testing.expectEqual(@as(u64, 0), billBytes(&c, ""));
    }
    for ([_][*:0]const u8{ "1", "2" }) |v| {
        const ov = env.override(.MLX_SERVE_INKLING2_PF_INT8, v);
        defer ov.restore();
        try testing.expectEqual(Plan.of(config.pfInt8(), .{ .nax = nax_gate.verifyQmmNaxAvailable() }).residentBytes(&c), billBytes(&c, "{\"mtp\":false}"));
        try testing.expectEqual(@as(u64, 0), billBytes(&c, "{\"accel\":false}"));
    }
}

// Bar: with the GPU-family fallback forced (`vqmm_nax_probe_override = false`, an M1-M4's view), levels 1 and 2
// bill nothing and plan nothing: the base's bill exactly; with NAX the same levels bill their bytes (control).
test "inkling2 pf_int8: off NAX every level bills and plans nothing" {
    const env = @import("../../env.zig");
    const c = miniConfig();
    const saved = nax_gate.vqmm_nax_probe_override;
    defer nax_gate.vqmm_nax_probe_override = saved;
    for ([_][*:0]const u8{ "1", "2" }) |v| {
        const ov = env.override(.MLX_SERVE_INKLING2_PF_INT8, v);
        defer ov.restore();
        nax_gate.vqmm_nax_probe_override = false;
        try testing.expectEqual(@as(u64, 0), billBytes(&c, ""));
        const p = Plan.of(config.pfInt8(), .{ .nax = nax_gate.verifyQmmNaxAvailable() });
        try testing.expect(!p.trunk and !p.experts and p.inert != null);
        nax_gate.vqmm_nax_probe_override = true;
        try testing.expect(billBytes(&c, "") > 0);
    }
}

/// The f64 product of `x` `[m, k]` and `w` `[n, k]` at every `stride`th output column, over `want`'s rms: the int8
/// path's relative error there.
fn relError(got: []const f32, x: []const f32, w: []const f32, m: usize, k: usize, n: usize, stride: usize) f64 {
    var d2: f64 = 0;
    var w2: f64 = 0;
    for (0..m) |r| {
        var col: usize = 0;
        while (col < n) : (col += stride) {
            var y: f64 = 0;
            for (x[r * k ..][0..k], w[col * k ..][0..k]) |a, b| y += @as(f64, a) * b;
            const e = @as(f64, got[r * n + col]) - y;
            d2 += e * e;
            w2 += y * y;
        }
    }
    return @sqrt(d2 / w2);
}

fn hostF32(g: *Graph, x: Array) ![]const f32 {
    const f = try g.astype(x, .float32);
    try ops.eval(f);
    return (mlx.mlx_array_data_float32(f) orelse return error.NoData)[0..mlx.mlx_array_size(f)];
}

// Bar: a joined q | gate | r | sink projection (6,552 rows, padded to 6,592) on the int8 path, from a dense bf16
// weight and from its 8-bit affine pack, is within w8a8's own bound (relative rms 0.02) of the f64 product of a bf16
// input with outlier channels, at 300 rows; the planted control (the input's rows a row late) is past it.
test "inkling2 pf_int8: a trunk projection on the int8 path stays within w8a8's bound of the f64 product" {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !w8a8.nax()) return error.SkipZigTest;
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();
    const m: c_int = 300;
    const k: c_int = 2304;
    const n: c_int = 6552;
    const kx = try g.call(mlx.mlx_random_key, .{0x7a});
    const xr = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, m, k }, 3, .float32, 0, 1, kx });
    var gain: [2304]f32 = undefined;
    for (&gain, 0..) |*v, i| v.* = if (i % 197 == 3) 20.0 else 1.0;
    const x = try g.astype(try g.mul(xr, try g.fromSlice(f32, &gain, &.{k})), .bfloat16);
    const kw = try g.call(mlx.mlx_random_key, .{0x7b});
    const w = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ n, k }, 2, .float32, 0, 0.02, kw }), .bfloat16);
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, w, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, st));
    var parts: [3]Array = undefined;
    for (&parts, 0..) |*p, i| {
        var a = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&a, qv, i));
        p.* = try g.adopt(a);
    }
    const affine: Linear = .{ .w = parts[0], .s = parts[1], .b = parts[2], .bits = 8, .group_size = 64, .mode = .affine };
    const dense: Linear = .{ .w = w };
    const want = [2]u64{ @intCast(n), @intCast(k) };
    const xh = try hostF32(&g, x);
    const wd = try hostF32(&g, w);
    const wa = try hostF32(&g, try g.call(mlx.mlx_dequantize, .{ parts[0], parts[1], parts[2], mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", Array{}, mlx.mlx_optional_dtype{ .value = .float32, .has_value = true } }));
    var L: Layer = undefined;
    L.trunk8 = @splat(null);
    var errs: [3]f64 = undefined;
    for ([_]*const Linear{ &dense, &affine, &dense }, [_][]const f32{ wd, wa, wd }, [_]bool{ false, false, true }, &errs) |l, wh, plant, *e| {
        var t = (try weightOf(st, l, want)) orelse return error.TestUnexpectedResult;
        defer t.w.deinit();
        try testing.expectEqual(@as(c_int, 6592), t.w.n);
        L.trunk8[@backingInt(Slot.q4)] = t;
        trunk_plant.get().* = plant;
        defer trunk_plant.get().* = false;
        const y = (try rows(&g, .prompt, &L, .q4, x)) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(n, ops.shape(y)[2]);
        e.* = relError(try hostF32(&g, try g.contiguous(y)), xh, wh, @intCast(m), @intCast(k), @intCast(n), 7);
    }
    std.debug.print("[inkling2 pf_int8] trunk projection vs f64: dense {d:.4}, 8-bit affine {d:.4}, planted {d:.4} (bound 0.02)\n", .{ errs[0], errs[1], errs[2] });
    try testing.expect(errs[0] < 0.02 and errs[1] < 0.02);
    try testing.expect(errs[2] > 0.02);
    // A step's rows and a call at or under `packed_rows` keep the exact path.
    try testing.expect((try rows(&g, .step, &L, .q4, x)) == null);
    try testing.expect((try rows(&g, .prompt, &L, .q4, try g.sliceAxis(x, 1, 0, kernels.packed_rows))) == null);
}

/// `x` as f32 on the host, any dtype (int8 codes exactly).
fn hostAny(g: *Graph, x: Array) ![]const f32 {
    return hostF32(g, try g.contiguous(x));
}

/// Whether `got` is w8a8's `quantize` of `x` `[..., K]` to the bit: its codes and its scales.
fn sameCodes(g: *Graph, got: w8a8.Act, x: Array) !bool {
    var want = try quantized(g, x);
    defer want.deinit();
    const wq = try hostAny(g, want.xq);
    const ws = try hostAny(g, want.xs);
    const gq = try hostAny(g, got.xq);
    const gs = try hostAny(g, got.xs);
    if (wq.len != gq.len or ws.len != gs.len) return false;
    return std.mem.eql(u8, std.mem.sliceAsBytes(wq), std.mem.sliceAsBytes(gq)) and std.mem.eql(u8, std.mem.sliceAsBytes(ws), std.mem.sliceAsBytes(gs));
}

fn rnd(g: *Graph, seed: u64, sh: []const c_int, dt: ops.Dtype, sd: f32) !Array {
    const k = try g.call(mlx.mlx_random_key, .{0x7100 + seed});
    return g.call(mlx.mlx_random_normal, .{ sh.ptr, sh.len, dt, 0, sd, k });
}

// Bar: on an M5, each producer's twin (`pre` on a first pass with 1 and 3 inputs, a later pass's `norm`, the output
// gate) writes main's bf16 rows bit for bit and, to the bit, w8a8's `quantize` of them: the int8 codes and the
// scales the unfused level-1 call (`quantized`) makes, with an outlier channel; the planted control (the unfused call
// on rows a row late) is caught; the output projection off the fused rows is the unfused one's bytes.
test "inkling2 pf_int8: the producers' twins write w8a8's codes and scales of main's rows" {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !w8a8.nax()) return error.SkipZigTest;
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();
    var c = miniConfig();
    c.rms_norm_eps = 1e-6;
    const d: c_int = @intCast(c.hidden_size);
    const m: c_int = 300;
    var gain: [2304]f32 = undefined;
    for (&gain, 0..) |*v, i| v.* = if (i % 197 == 3) 20.0 else 1.0;
    const outlier = try g.fromSlice(f32, &gain, &.{d});
    const h = try g.astype(try g.mul(try rnd(&g, 0, &.{ 1, m, d }, .float32, 1), outlier), .bfloat16);
    const blk = try rnd(&g, 1, &.{ 1, m, 2, d }, .float32, 1);
    var nw: [3]Array = undefined;
    for (&nw, 0..) |*w, i| w.* = try g.astype(try g.addScalar(try rnd(&g, 2 + i, &.{d}, .float32, 0.1), 1.0), .bfloat16);
    var checked: u32 = 0;
    for ([_]c_int{ 1, 3 }) |inputs| {
        const qy = try rnd(&g, 10 + @as(u64, @intCast(inputs)), &.{ d, inputs }, .float32, 0.02);
        var rq: [2]Array = .{ .{}, .{} };
        const twin = try kernels.streams(&g, &c, null, h, blk, qy, nw, inputs, null, &rq);
        const base = try kernels.streams(&g, &c, null, h, blk, qy, nw, inputs, null, null);
        try testing.expect(rq[0].ctx != null);
        try testing.expectEqualSlices(f32, try hostAny(&g, base[0]), try hostAny(&g, twin[0]));
        for (0..@intCast(inputs)) |j| {
            const x = try g.sliceAxis(base[0], 0, @intCast(j), @intCast(j + 1));
            try testing.expect(try sameCodes(&g, try produced(&g, rq, j), x));
            trunk_plant.get().* = true;
            defer trunk_plant.get().* = false;
            try testing.expect(!try sameCodes(&g, try produced(&g, rq, j), x));
            checked += 1;
        }
    }
    const y = try rnd(&g, 20, &.{ 3, m, d }, .float32, 2);
    var consts: layers.Consts = .{};
    const twin = (try normRows(&g, .prompt, &c, &consts, y, nw, .bfloat16)) orelse return error.TestUnexpectedResult;
    const base = (try kernels.normAt(&g, .prompt, &c, y, nw, 3, .bfloat16, null))[0];
    try testing.expectEqualSlices(f32, try hostAny(&g, base), try hostAny(&g, twin[0]));
    for (0..3) |j| {
        const x = try g.sliceAxis(base, 0, @intCast(j), @intCast(j + 1));
        try testing.expect(try sameCodes(&g, try produced(&g, .{ twin[1], twin[2] }, j), x));
        checked += 1;
    }
    // The output gate over a read [1, S, H, hd]: its codes, then the output projection off them.
    const heads: c_int = @intCast(c.num_attention_heads);
    const hd: c_int = @intCast(c.head_dim);
    const qw = heads * hd;
    const att = try g.astype(try rnd(&g, 30, &.{ 1, m, heads, hd }, .float32, 1), .bfloat16);
    const gate = try g.call(mlx.mlx_sigmoid, .{try rnd(&g, 31, &.{m * qw}, .float32, 2)});
    const ga = try kernels.gated(&g, att, gate, m);
    const act = (try gatedAct(&g, att, gate, qw)) orelse return error.TestUnexpectedResult;
    try testing.expect(try sameCodes(&g, act, ga));
    trunk_plant.get().* = true;
    try testing.expect(!try sameCodes(&g, act, ga));
    trunk_plant.get().* = false;
    checked += 1;
    const w = try g.astype(try rnd(&g, 32, &.{ d, qw }, .float32, 0.02), .bfloat16);
    var t = (try weightOf(st, &.{ .w = w }, .{ @intCast(d), @intCast(qw) })) orelse return error.TestUnexpectedResult;
    defer t.w.deinit();
    var L: Layer = undefined;
    L.trunk8 = @splat(null);
    L.trunk8[@backingInt(Slot.o)] = t;
    const fused = (try gatedRows(&g, .prompt, &L, att, gate)) orelse return error.TestUnexpectedResult;
    const unfused = (try rows(&g, .prompt, &L, .o, ga)) orelse return error.TestUnexpectedResult;
    try testing.expectEqualSlices(c_int, ops.shape(unfused), ops.shape(fused));
    try testing.expectEqualSlices(f32, try hostAny(&g, unfused), try hostAny(&g, fused));
    // A step's rows and rows at or under `packed_rows` keep the unfused path.
    try testing.expect((try gatedRows(&g, .step, &L, att, gate)) == null);
    try testing.expect(!takesO(&g, .prompt, &L, kernels.packed_rows, .bfloat16));
    std.debug.print("[inkling2 pf_int8] fused producers: {d} inputs' codes and scales equal w8a8's quantize of main's rows; the output projection's bytes equal\n", .{checked});
}
