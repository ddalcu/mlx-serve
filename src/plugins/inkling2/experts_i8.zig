//! `MLX_SERVE_INKLING2_PF_INT8` level 2 (inexact): a prompt chunk's expert GEMMs on the M5's int8 matrix units,
//! about twice their bf16 rate, on w8a8's grouped GEMM (`sdk/blocks/dit/w8a8_grouped.zig`). Each layer's banks get
//! an int8 copy at load beside the packed ones (which one row, verifies and batched slots keep reading), in 128-groups
//! along K for gate_up and 64-groups for down. The MLP input leaves its producer (`mid.metal`, `norm.metal`) with an
//! int8 copy in 128-groups (`i8_rows.metal`); the gate_up GEMM reads it through the row map and its epilogue
//! (`i8_gqmm_act.metal`) writes the soft-capped SwiGLU as int8 in 64-groups, which the down GEMM reads.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;
const log = @import("../../sdk/util/log.zig");
const MoeBank = @import("../../sdk/bases/blocks/moe.zig").Bank;
const Owned = @import("../llama/load.zig").Owned;
const config = @import("config.zig");
const layers = @import("layers.zig");
const kernels = @import("kernels.zig");
const verifyQmmNaxAvailable = @import("../../sdk/blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable;
const grouped = @import("../../sdk/blocks/dit/w8a8_grouped.zig");

const Graph = ops.Graph;
const Array = ops.Array;
const Dtype = ops.Dtype;
const Config = config.Config;
const Layer = layers.Layer;
const Kernel = kernels.Kernel;
const gpa = std.heap.c_allocator;

/// The scales' group along K: the gate_up's input (the MLP input) and the down's (the gate_up's 64 outputs a
/// threadgroup).
pub const gu_group: c_int = 128;
pub const dn_group: c_int = 64;
const tile_m = grouped.tile_m;
const tile_n = grouped.tile_n;

const gemm_ins = &grouped.INPUTS;
const gemm_body = grouped.GEMM_BODY;
const gemm_header = grouped.HEADER;
const rows_tail = kernelSource("plugins/inkling2/kernels/i8_rows.metal");
pub var gate_up_kernel: Kernel = .{ .name = "msv_inkling2_i8_gate_up", .ins = gemm_ins, .outs = &.{ "YQ", "YS" }, .source = gemm_body ++ kernelSource("plugins/inkling2/kernels/i8_gqmm_act.metal"), .header = gemm_header };
pub var down_kernel: Kernel = .{ .name = "msv_inkling2_i8_down", .ins = gemm_ins, .outs = &.{"Y"}, .source = gemm_body ++ grouped.EPI_STORE, .header = gemm_header };
/// The two GEMMs on one cooperative matrix op a tile (`grouped.GEMM_COOP`), their bits: what a prompt's experts run.
pub var gate_up_coop_kernel: Kernel = .{ .name = "msv_inkling2_i8_gate_up_coop", .ins = gemm_ins, .outs = &.{ "YQ", "YS" }, .source = grouped.GEMM_COOP ++ kernelSource("plugins/inkling2/kernels/i8_gqmm_coop_act.metal"), .header = gemm_header };
pub var down_coop_kernel: Kernel = .{ .name = "msv_inkling2_i8_down_coop", .ins = gemm_ins, .outs = &.{"Y"}, .source = grouped.GEMM_COOP ++ grouped.EPI_COOP_STORE, .header = gemm_header };
/// Main's `mid` and `norm_row` kernels with the int8 copy of the X they write: main's text, then a tail.
pub var mid_kernel: Kernel = .{ .name = "msv_inkling2_mid_i8", .ins = kernels.mid_ins, .outs = &.{ "RES", "X", "X32", "M", "BOTH", "XQ", "XS" }, .source = kernelSource("plugins/inkling2/kernels/mid.metal") ++ kernelSource("plugins/inkling2/kernels/mid_i8.metal") ++ rows_tail };
pub var norm_kernel: Kernel = .{ .name = "msv_inkling2_norm_row_i8", .ins = kernels.norm_ins, .outs = &.{ "X", "SCORES", "XQ", "XS" }, .source = kernelSource("plugins/inkling2/kernels/norm.metal") ++ kernelSource("plugins/inkling2/kernels/norm_i8.metal") ++ rows_tail };

/// Set when a producer twin's threadgroup is refused (`unproven`): the process keeps main's producers, and main's
/// `stream_threads` stays as it was.
pub const twin_refused = @import("../../sdk/util/shared.zig").Shared(bool, "inkling2_experts_i8_twin_refused", false);

/// Whether the int8 tiles take the model's expert shapes (Inkling 2 Mini: hidden 2304, intermediate 1152).
pub fn takesShapes(hidden: u32, inter: u32) bool {
    return grouped.takes(hidden, 2 * inter, @intCast(gu_group)) and grouped.takes(inter, hidden, @intCast(dn_group));
}

pub const refusal = grouped.refusal;

/// The copies' resident bytes at `c`'s shapes (`PF_INT8`'s level-2 bill); 0 where the tiles do not take them.
pub fn copyBytes(c: *const Config) u64 {
    if (!takesShapes(c.hidden_size, c.moe_intermediate_size)) return 0;
    const h: u64 = c.hidden_size;
    const i: u64 = c.moe_intermediate_size;
    const per = grouped.bankBytes(c.num_experts, 2 * i, h, @intCast(gu_group)) + grouped.bankBytes(c.num_experts, h, i, @intCast(dn_group));
    return @as(u64, c.num_hidden_layers) * per;
}

/// `grouped.convert` of `bank`, which `o` owns.
pub fn convert(o: *Owned, st: mlx.mlx_stream, bank: *const MoeBank, k: c_int, group: c_int) !layers.I8Bank {
    const out = try grouped.convert(st, bank, k, group);
    o.own(out.q) catch |err| {
        _ = mlx.mlx_array_free(out.q);
        _ = mlx.mlx_array_free(out.s);
        return err;
    };
    o.own(out.s) catch |err| {
        _ = mlx.mlx_array_free(out.s);
        return err;
    };
    return out;
}

/// Every layer's int8 copies (`PF_INT8` level 2, which `pf_int8.Plan` decided): banks `refusal` passes at the
/// shapes the tiles take; anything else keeps the packed path and is named in the log. Fails where it built more
/// than the bill holds (`copyBytes`).
pub fn loadCopies(o: *Owned, st: mlx.mlx_stream, cfg: *const Config, all: []Layer, level: u32) !void {
    if (!takesShapes(cfg.hidden_size, cfg.moe_intermediate_size)) return kernels.declined(.pf_int8, "expert shapes off the int8 tiles");
    const t0 = nowUs();
    const hidden: c_int = @intCast(cfg.hidden_size);
    const inter: c_int = @intCast(cfg.moe_intermediate_size);
    var bytes: u64 = 0;
    var done: u32 = 0;
    for (all) |*L| {
        if (refusal(&L.gate_up) orelse refusal(&L.down)) |why| {
            kernels.declined(.pf_int8, why);
            continue;
        }
        L.gate_up_i8 = try convert(o, st, &L.gate_up, hidden, gu_group);
        L.down_i8 = try convert(o, st, &L.down, inter, dn_group);
        for ([_]Array{ L.gate_up_i8.q, L.down_i8.q }) |x| bytes += mlx.mlx_array_size(x);
        for ([_]Array{ L.gate_up_i8.s, L.down_i8.s }) |x| bytes += 4 * mlx.mlx_array_size(x);
        done += 1;
    }
    if (bytes > copyBytes(cfg)) {
        log.err("[inkling2] MLX_SERVE_INKLING2_PF_INT8={d}: built {d} bytes of int8 expert copies, past the {d} the bill holds\n", .{ level, bytes, copyBytes(cfg) });
        return error.Inkling2Int8OverBill;
    }
    log.info("[inkling2] MLX_SERVE_INKLING2_PF_INT8={d} built at load: routed experts, {d} int8 banks ({d} of {d} layers), {d:.2} GB, {d:.0} ms\n", .{ level, 2 * done, done, all.len, @as(f64, @floatFromInt(bytes)) / 1e9, @as(f64, @floatFromInt(nowUs() - t0)) / 1000 });
}

fn nowUs() i64 {
    return @import("../../sdk/util/io_util.zig").nowUsMonotonic(std.Io.Threaded.global_single_threaded.io());
}

/// Whether a forward's MLP input takes the int8 path: a prompt chunk past the packed kernels' rows, a float16 or
/// bfloat16 stream, a layer holding int8 copies (none exist with the switch off).
pub fn takes(ld: kernels.Load, rows: c_int, L: *const Layer, dt: Dtype) bool {
    return ld == .prompt and rows > kernels.packed_rows and L.gate_up_i8.q.ctx != null and (dt == .bfloat16 or dt == .float16);
}

/// `kernels.normRows` over a prompt's one stream `y` with no router threads, plus the int8 copy of the X it writes:
/// { X, XQ, XS }. Null where the norm does not run one threadgroup a row (the caller keeps main's norm).
pub fn normRows(g: *Graph, ld: kernels.Load, cfg: *const Config, eps: Array, y: Array, nw: Array, dt: Dtype) !?[3]Array {
    const d: c_int = @intCast(cfg.hidden_size);
    const rows = ops.shape(y)[1];
    const tg = kernels.streamGroup(cfg.hidden_size) orelse return null;
    if (twin_refused.get().* or !kernels.streamRow(ld, rows, d, tg)) return null;
    const o = kernels.launchGrid(g, &norm_kernel, &.{ y, nw, nw, nw, y, eps }, 4, .{
        .{ .shape = &.{ 1, rows, d }, .dtype = dt },
        kernels.unused,
        .{ .shape = &.{ rows, d }, .dtype = .int8 },
        .{ .shape = &.{ rows, @divExact(d, gu_group) }, .dtype = .float32 },
    }, .{ tg, rows, 1 }, .{ tg, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } }, .{ "TG", .{ .int = tg } }, .{ "D", .{ .int = d } }, .{ "J", .{ .int = 1 } }, .{ "E", .{ .int = 0 } },
        .{ "ROW", .{ .int = 1 } },
    }) catch |e| if (e == error.ThreadLimit) {
        twin_refused.get().* = true;
        return null;
    } else return e;
    return .{ o[0], o[2], o[3] };
}

/// A prompt chunk's experts on int8: the gate_up over the MLP input's copy `xq` `[S, hidden]`, `xs` read through
/// `token` (each sorted pair's row), with its soft-capped SwiGLU under `caps` in its epilogue, then the down:
/// `[N, 1, hidden]` in `dt`, in the order of the sorted pairs `sel` (what MLX's gather leaves for `pickSum`).
pub fn run(g: *Graph, L: *const Layer, cfg: *const Config, xq: Array, xs: Array, token: Array, sel: Array, caps: Array, dt: Dtype) !Array {
    const ks: [2]*Kernel = if (kernels.takes(.pf_int8_experts_coop)) .{ &gate_up_coop_kernel, &down_coop_kernel } else .{ &gate_up_kernel, &down_kernel };
    return (try runOn(g, L, cfg, xq, xs, token, sel, caps, dt, ks))[2];
}

/// `run` on the GEMMs `ks` (gate_up, down): { the gate_up's int8 act, its scales, the down's rows }.
pub fn runOn(g: *Graph, L: *const Layer, cfg: *const Config, xq: Array, xs: Array, token: Array, sel: Array, caps: Array, dt: Dtype, ks: [2]*Kernel) ![3]Array {
    const hidden: c_int = @intCast(cfg.hidden_size);
    const inter: c_int = @intCast(cfg.moe_intermediate_size);
    const n = ops.shape(sel)[0];
    const banks = ops.shape(L.gate_up_i8.q)[0];
    const tiles = try kernels.tileScan(g, sel, cfg.num_experts, tile_m);
    const map = try g.contiguous(try g.astype(token, .uint32));
    const per = if (L.gate_up_scale.ctx != null) try g.reshape(try g.astype(L.gate_up_scale, .float32), &.{banks}) else try g.ones(&.{banks}, .float32);
    const aux = try g.contiguous(try g.concat(&.{ try g.astype(caps, .float32), per }, 0));
    const act = try kernels.launchGrid(g, ks[0], &.{ xq, xs, L.gate_up_i8.q, L.gate_up_i8.s, tiles.tiles, tiles.count, map, aux }, 2, .{
        .{ .shape = &.{ n, inter }, .dtype = .int8 },
        .{ .shape = &.{ n, @divExact(inter, dn_group) }, .dtype = .float32 },
    }, .{ 32 * @divExact(2 * inter, tile_n), 8 * tiles.max_tiles, 1 }, .{ 32, 8, 1 }, &.{
        .{ "K", .{ .int = hidden } }, .{ "N", .{ .int = 2 * inter } }, .{ "FG", .{ .int = gu_group } }, .{ "MAP", .{ .int = 1 } },
    });
    // The down reads its rows in place: RMAP and AUX are unread, any small array binds them.
    const dn = try kernels.launchGrid(g, ks[1], &.{ act[0], act[1], L.down_i8.q, L.down_i8.s, tiles.tiles, tiles.count, tiles.count, caps }, 1, .{
        .{ .shape = &.{ n, 1, hidden }, .dtype = dt },
    }, .{ 32 * @divExact(hidden, tile_n), 8 * tiles.max_tiles, 1 }, .{ 32, 8, 1 }, &.{
        .{ "T", .{ .dtype = dt } }, .{ "K", .{ .int = inter } }, .{ "N", .{ .int = hidden } }, .{ "FG", .{ .int = dn_group } }, .{ "MAP", .{ .int = 0 } },
    });
    kernels.engaged(.pf_int8_experts);
    if (ks[0] == &gate_up_coop_kernel) kernels.engaged(.pf_int8_experts_coop);
    return .{ act[0], act[1], dn[0] };
}

// ---- tests ----

const testing = std.testing;

/// Inkling 2 Mini's expert shapes; 16 experts keep the host references small, their rows a chunk's (about 512).
const t_hidden: c_int = 2304;
const t_inter: c_int = 1152;
const t_experts: c_int = 16;
const t_tokens: c_int = 1024;
const t_top: c_int = 8;
const caps_host = [4]f32{ 1.0 / 4.0, 4.0, 1.0 / 25.0, 25.0 };

fn skipUnlessNax() !void {
    mlx.installErrorHandler();
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !verifyQmmNaxAvailable()) return error.SkipZigTest;
}

fn hostArray(data: anytype, shape: []const c_int, dt: mlx.mlx_dtype) mlx.mlx_array {
    return mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), dt);
}

/// `x` evaluated as f32 on the host; the values live as long as `g`.
fn hostF32(g: *Graph, x: Array) ![]const f32 {
    const f = try g.astype(x, .float32);
    try ops.eval(f);
    return (mlx.mlx_array_data_float32(f) orelse return error.NoData)[0..mlx.mlx_array_size(f)];
}

fn softSwiglu(gate: f64, up: f64) f64 {
    const capped = (std.math.tanh(gate * caps_host[0]) * caps_host[1]) * (std.math.tanh(up * caps_host[2]) * caps_host[3]);
    return capped / (1.0 + @exp(-gate));
}

fn randomCodes(a: std.mem.Allocator, rng: std.Random, len: usize) ![]i8 {
    const v = try a.alloc(i8, len);
    for (v) |*x| x.* = @intCast(rng.intRangeAtMost(i32, -127, 127));
    return v;
}

fn randomScales(a: std.mem.Allocator, rng: std.Random, len: usize, base: f32) ![]f32 {
    const v = try a.alloc(f32, len);
    for (v) |*x| x.* = base * (0.5 + rng.float(f32));
    return v;
}

/// `rint`'s rounding (ties to even), as the kernels and MLX's `round` round.
fn roundEven(x: f32) f32 {
    const r = @round(x);
    return if (@abs(x - @trunc(x)) == 0.5) 2.0 * @round(x / 2.0) else r;
}

/// The host quantization of `x` rows `[rows, k]` the producers' tail runs, in groups of `group`: codes and scales.
fn quantRows(a: std.mem.Allocator, x: []const f32, group: usize) ![2][]f32 {
    const q = try a.alloc(f32, x.len);
    const sc = try a.alloc(f32, x.len / group);
    for (0..x.len / group) |gi| {
        const part = x[gi * group ..][0..group];
        var am: f32 = 0;
        for (part) |v| am = @max(am, @abs(v));
        const inv: f32 = if (am > 0) 127.0 / am else 0;
        for (part, 0..) |v, i| q[gi * group + i] = std.math.clamp(roundEven(v * inv), -127.0, 127.0);
        sc[gi] = am / 127.0;
    }
    return .{ q, sc };
}

/// The routed pairs both GEMM tests serve: sorted expert ids, each pair's token, and the GPU arrays for them.
const Route = struct {
    ids: []u32,
    map: []u32,
    sel: Array,
    token: Array,

    fn make(a: std.mem.Allocator, g: *Graph) !Route {
        const n: usize = @intCast(t_tokens * t_top);
        const ids = try a.alloc(u32, n);
        grouped.reference.routing(ids, @intCast(t_experts));
        const map = try a.alloc(u32, n);
        for (map, 0..) |*v, i| v.* = @intCast((i * 73 + 11) % @as(usize, @intCast(t_tokens)));
        return .{
            .ids = ids,
            .map = map,
            .sel = try g.adopt(hostArray(ids, &.{t_tokens * t_top}, .uint32)),
            .token = try g.adopt(hostArray(map, &.{t_tokens * t_top}, .uint32)),
        };
    }
};

fn testConfig() Config {
    var c: Config = undefined;
    c.hidden_size = @intCast(t_hidden);
    c.moe_intermediate_size = @intCast(t_inter);
    c.num_experts = @intCast(t_experts);
    return c;
}

// Bar: on the GPU, the gate_up kernel's int8 SwiGLU and the down kernel's bf16 rows are the f64 sums of their own int8
// operands at Inkling 2 Mini's shapes: codes within half a step (and a 1e-4 slack) of the f64 act, scales within 1e-4,
// down outputs within a bf16 rounding plus 2^-16 of their terms' magnitude; full, partial and empty expert tiles.
test "inkling2 experts_i8: the int8 gate_up and down kernels serve the f64 sums of their int8 operands" {
    try skipUnlessNax();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(0x18e7);
    const rng = prng.random();
    const hid: usize = @intCast(t_hidden);
    const inter: usize = @intCast(t_inter);
    const ne: usize = @intCast(t_experts);
    const nt: usize = @intCast(t_tokens);
    const route = try Route.make(a, &g);

    const xq = try randomCodes(a, rng, nt * hid);
    const xs = try randomScales(a, rng, nt * hid / 128, 1e-3);
    const gq = try randomCodes(a, rng, ne * 2 * inter * hid);
    const gs = try randomScales(a, rng, ne * 2 * inter * hid / 128, 1e-2);
    const dq = try randomCodes(a, rng, ne * hid * inter);
    const ds = try randomScales(a, rng, ne * hid * inter / 64, 1e-2);
    var aux_host: [4 + 16]f32 = undefined;
    @memcpy(aux_host[0..4], &caps_host);
    for (aux_host[4..], 0..) |*v, e| v.* = 0.5 + @as(f32, @floatFromInt(e)) / 32.0;

    var L: Layer = undefined;
    L.gate_up_scale = try g.adopt(hostArray(@as([]const f32, aux_host[4..]), &.{t_experts}, .float32));
    L.gate_up_i8 = .{ .q = try g.adopt(hostArray(gq, &.{ t_experts, 2 * t_inter, t_hidden }, .int8)), .s = try g.adopt(hostArray(gs, &.{ t_experts, 2 * t_inter, @divExact(t_hidden, 128) }, .float32)) };
    L.down_i8 = .{ .q = try g.adopt(hostArray(dq, &.{ t_experts, t_hidden, t_inter }, .int8)), .s = try g.adopt(hostArray(ds, &.{ t_experts, t_hidden, @divExact(t_inter, 64) }, .float32)) };
    const cfg = testConfig();
    const caps = try g.adopt(hostArray(@as([]const f32, &caps_host), &.{4}, .float32));
    const xq_arr = try g.adopt(hostArray(xq, &.{ t_tokens, t_hidden }, .int8));
    const xs_arr = try g.adopt(hostArray(xs, &.{ t_tokens, @divExact(t_hidden, 128) }, .float32));

    // The gate_up's own output, read back as the down's reference operands.
    const tiles = try kernels.tileScan(&g, route.sel, cfg.num_experts, tile_m);
    const per = try g.reshape(L.gate_up_scale, &.{t_experts});
    const aux = try g.contiguous(try g.concat(&.{ caps, per }, 0));
    const act = try kernels.launchGrid(&g, &gate_up_kernel, &.{ xq_arr, xs_arr, L.gate_up_i8.q, L.gate_up_i8.s, tiles.tiles, tiles.count, route.token, aux }, 2, .{
        .{ .shape = &.{ t_tokens * t_top, t_inter }, .dtype = .int8 },
        .{ .shape = &.{ t_tokens * t_top, @divExact(t_inter, 64) }, .dtype = .float32 },
    }, .{ 32 * @divExact(2 * t_inter, tile_n), 8 * tiles.max_tiles, 1 }, .{ 32, 8, 1 }, &.{
        .{ "K", .{ .int = t_hidden } }, .{ "N", .{ .int = 2 * t_inter } }, .{ "FG", .{ .int = gu_group } }, .{ "MAP", .{ .int = 1 } },
    });
    const dn = try run(&g, &L, &cfg, xq_arr, xs_arr, route.token, route.sel, caps, .bfloat16);
    const yq = try hostF32(&g, act[0]);
    const ys = try hostF32(&g, act[1]);
    const yd = try hostF32(&g, dn);

    const xqf = try a.alloc(f32, xq.len);
    for (xq, xqf) |v, *f| f.* = @floatFromInt(v);
    const gqf = try a.alloc(f32, gq.len);
    for (gq, gqf) |v, *f| f.* = @floatFromInt(v);
    const dqf = try a.alloc(f32, dq.len);
    for (dq, dqf) |v, *f| f.* = @floatFromInt(v);
    const prod = try a.alloc(f64, 2 * inter);
    const pmag = try a.alloc(f64, 2 * inter);
    const dref = try a.alloc(f64, hid);
    const dmag = try a.alloc(f64, hid);
    const want = try a.alloc(f64, inter);
    var bad_codes: usize = 0;
    var bad_scales: usize = 0;
    var bad_down: usize = 0;
    var worst_down: f64 = 0;
    const picked = try grouped.reference.samples(a, route.ids);
    for (picked) |r| {
        const e: usize = route.ids[r];
        const t: usize = route.map[r];
        grouped.reference.row(xqf[t * hid ..][0..hid], xs[t * hid / 128 ..][0 .. hid / 128], gqf[e * 2 * inter * hid ..][0 .. 2 * inter * hid], gs[e * 2 * inter * hid / 128 ..][0 .. 2 * inter * hid / 128], hid, 2 * inter, 128, prod, pmag);
        for (0..inter) |i| want[i] = softSwiglu(prod[2 * i] * aux_host[4 + e], prod[2 * i + 1] * aux_host[4 + e]);
        for (0..inter / 64) |j| {
            var am: f64 = 0;
            for (want[j * 64 ..][0..64]) |v| am = @max(am, @abs(v));
            const got_s: f64 = ys[r * (inter / 64) + j];
            if (@abs(got_s - am / 127.0) > 1e-4 * am / 127.0 + 1e-30) bad_scales += 1;
            for (0..64) |i| {
                const c = j * 64 + i;
                if (@abs(@as(f64, yq[r * inter + c]) * got_s - want[c]) > 0.5 * got_s + 1e-4 * am) bad_codes += 1;
            }
        }
        grouped.reference.row(yq[r * inter ..][0..inter], ys[r * (inter / 64) ..][0 .. inter / 64], dqf[e * hid * inter ..][0 .. hid * inter], ds[e * hid * inter / 64 ..][0 .. hid * inter / 64], inter, hid, 64, dref, dmag);
        for (0..hid) |col| {
            const err = @abs(@as(f64, yd[r * hid + col]) - dref[col]);
            const bound = 0x1p-8 * @abs(dref[col]) + 0x1p-16 * dmag[col] + 1e-30;
            worst_down = @max(worst_down, err / bound);
            if (err > bound) bad_down += 1;
        }
    }
    std.debug.print("[inkling2 experts_i8] {d} pairs checked: {d} codes and {d} scales off the f64 act, {d} down outputs past their bound (worst {d:.3} of it)\n", .{ picked.len, bad_codes, bad_scales, bad_down, worst_down });
    try testing.expectEqual(@as(usize, 0), bad_codes);
    try testing.expectEqual(@as(usize, 0), bad_scales);
    try testing.expectEqual(@as(usize, 0), bad_down);
}

/// Whether `x` and `y` hold the same bytes (int8 codes, f32 scales and bf16 rows read back as f32).
fn sameBits(g: *Graph, x: Array, y: Array) !bool {
    const a = try hostF32(g, x);
    const b = try hostF32(g, y);
    return a.len == b.len and std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
}

// Bar: on an M5, a prompt's experts on the cooperative GEMMs (`run`) write the bits of the grouped GEMMs they replace,
// the served level-2 call (`runOn` with `gate_up_kernel`, `down_kernel`): the gate_up's int8 act and its scales, then
// the down's bf16 rows, at Inkling 2 Mini's shapes over full, partial and empty expert tiles; a bank with one gate_up
// code changed differs (the planted control).
test "inkling2 experts_i8: the cooperative GEMMs write the served grouped GEMMs' bits" {
    try skipUnlessNax();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var g = Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(0x18eb);
    const rng = prng.random();
    const hid: usize = @intCast(t_hidden);
    const inter: usize = @intCast(t_inter);
    const ne: usize = @intCast(t_experts);
    const nt: usize = @intCast(t_tokens);
    const route = try Route.make(a, &g);
    const gq = try randomCodes(a, rng, ne * 2 * inter * hid);
    var aux_host: [4 + 16]f32 = undefined;
    @memcpy(aux_host[0..4], &caps_host);
    for (aux_host[4..], 0..) |*v, e| v.* = 0.5 + @as(f32, @floatFromInt(e)) / 32.0;
    var L: Layer = undefined;
    L.gate_up_scale = try g.adopt(hostArray(@as([]const f32, aux_host[4..]), &.{t_experts}, .float32));
    const gs = try g.adopt(hostArray(try randomScales(a, rng, ne * 2 * inter * hid / 128, 1e-2), &.{ t_experts, 2 * t_inter, @divExact(t_hidden, 128) }, .float32));
    L.gate_up_i8 = .{ .q = try g.adopt(hostArray(gq, &.{ t_experts, 2 * t_inter, t_hidden }, .int8)), .s = gs };
    L.down_i8 = .{ .q = try g.adopt(hostArray(try randomCodes(a, rng, ne * hid * inter), &.{ t_experts, t_hidden, t_inter }, .int8)), .s = try g.adopt(hostArray(try randomScales(a, rng, ne * hid * inter / 64, 1e-2), &.{ t_experts, t_hidden, @divExact(t_inter, 64) }, .float32)) };
    const cfg = testConfig();
    const caps = try g.adopt(hostArray(@as([]const f32, &caps_host), &.{4}, .float32));
    const xq = try g.adopt(hostArray(try randomCodes(a, rng, nt * hid), &.{ t_tokens, t_hidden }, .int8));
    const xs = try g.adopt(hostArray(try randomScales(a, rng, nt * hid / 128, 1e-3), &.{ t_tokens, @divExact(t_hidden, 128) }, .float32));
    const served = try runOn(&g, &L, &cfg, xq, xs, route.token, route.sel, caps, .bfloat16, .{ &gate_up_kernel, &down_kernel });
    const coop = try runOn(&g, &L, &cfg, xq, xs, route.token, route.sel, caps, .bfloat16, .{ &gate_up_coop_kernel, &down_coop_kernel });
    const same = [3]bool{ try sameBits(&g, served[0], coop[0]), try sameBits(&g, served[1], coop[1]), try sameBits(&g, served[2], coop[2]) };
    const gp = try a.dupe(i8, gq);
    gp[2 * inter * hid + 7 * hid + 3] = if (gp[2 * inter * hid + 7 * hid + 3] == 0) 1 else 0;
    var P = L;
    P.gate_up_i8.q = try g.adopt(hostArray(gp, &.{ t_experts, 2 * t_inter, t_hidden }, .int8));
    const planted = try runOn(&g, &P, &cfg, xq, xs, route.token, route.sel, caps, .bfloat16, .{ &gate_up_kernel, &down_kernel });
    const caught = !try sameBits(&g, planted[2], coop[2]);
    std.debug.print("[inkling2 experts_i8] cooperative GEMMs vs the served ones: act codes {}, act scales {}, down rows {} bit for bit; planted bank caught {}\n", .{ same[0], same[1], same[2], caught });
    try testing.expect(same[0] and same[1] and same[2]);
    try testing.expect(caught);
}

/// A random NVFP4 bank `[E, n, k]` (MLX's quantize of normal values at `sd`): { words, scales }.
fn nvfp4Bank(g: *Graph, shape: [3]c_int, sd: f32, seed: u64) ![2]Array {
    const key = try g.call(mlx.mlx_random_key, .{seed});
    const wf = try g.call(mlx.mlx_random_normal, .{ &shape, 3, .bfloat16, 0, sd, key });
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, wf, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", .{}, g.s));
    var w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&w, q, 0));
    var sc = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&sc, q, 1));
    return .{ try g.adopt(w), try g.adopt(sc) };
}

/// l2 distance of `got` from `want` over `want`'s l2, and the largest |difference| over `want`'s largest |value|.
fn relative(got: []const f64, want: []const f64) [2]f64 {
    var d2: f64 = 0;
    var w2: f64 = 0;
    var dm: f64 = 0;
    var wm: f64 = 0;
    for (got, want) |x, y| {
        d2 += (x - y) * (x - y);
        w2 += y * y;
        dm = @max(dm, @abs(x - y));
        wm = @max(wm, @abs(y));
    }
    return .{ @sqrt(d2 / w2), dm / wm };
}

// Bar: the whole int8 chain (the producers' 128-group quantization of a bf16 MLP input with outlier channels, the load's
// int8 copies of NVFP4 banks, both GEMMs) stays within 3% (relative l2) of the f64 expert outputs over the NVFP4 values;
// the served bf16 path's distance prints beside it (the int8 arm is the inexact one).
test "inkling2 experts_i8: the int8 chain of NVFP4 banks stays within its error budget of the f64 product" {
    try skipUnlessNax();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();
    const gnax = @import("../../sdk/blocks/moe/gather_qmm_nax.zig");
    const hid: usize = @intCast(t_hidden);
    const inter: usize = @intCast(t_inter);
    const route = try Route.make(a, &g);
    const gu = try nvfp4Bank(&g, .{ t_experts, 2 * t_inter, t_hidden }, 0.02, 0x51);
    const dw = try nvfp4Bank(&g, .{ t_experts, t_hidden, t_inter }, 0.03, 0x52);
    var o: Owned = .{};
    defer o.release();
    const gu_bank: MoeBank = .{ .w = gu[0], .s = gu[1], .qp = .{ .bits = 4, .group_size = 16, .mode = .nvfp4 } };
    const dn_bank: MoeBank = .{ .w = dw[0], .s = dw[1], .qp = .{ .bits = 4, .group_size = 16, .mode = .nvfp4 } };
    var L: Layer = undefined;
    L.gate_up_scale = .{};
    L.gate_up_i8 = try convert(&o, st, &gu_bank, t_hidden, gu_group);
    L.down_i8 = try convert(&o, st, &dn_bank, t_inter, dn_group);
    const cfg = testConfig();
    const caps = try g.adopt(hostArray(@as([]const f32, &caps_host), &.{4}, .float32));

    // The MLP input: normal bf16 rows, two outlier channels at 12 sigma.
    const key = try g.call(mlx.mlx_random_key, .{0x53});
    const xn = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ t_tokens, t_hidden }, 2, .bfloat16, 0, 1, key });
    const xv = try hostF32(&g, xn);
    const xh = try a.dupe(f32, xv);
    for (0..@intCast(t_tokens)) |t| for ([_]usize{ 7, 1500 }) |c| {
        xh[t * hid + c] *= 12.0;
    };
    const x_bf = try g.astype(try g.adopt(hostArray(xh, &.{ t_tokens, t_hidden }, .float32)), .bfloat16);
    const xb = try hostF32(&g, x_bf);
    const quant = try quantRows(a, xb, 128);
    const xq_arr = try g.astype(try g.adopt(hostArray(quant[0], &.{ t_tokens, t_hidden }, .float32)), .int8);
    const xs_arr = try g.adopt(hostArray(quant[1], &.{ t_tokens, @divExact(t_hidden, 128) }, .float32));
    const y8 = try hostF32(&g, try run(&g, &L, &cfg, xq_arr, xs_arr, route.token, route.sel, caps, .bfloat16));

    // The served bf16 path over the same banks: the interleaved gate_up epilogue, then the sorted gather.
    const ones = try g.ones(&.{t_experts}, .float32);
    const aux = try g.contiguous(try g.concat(&.{ caps, ones }, 0));
    const x3 = try g.reshape(x_bf, &.{ t_tokens, 1, t_hidden });
    const act16 = (try gnax.sortedGateUpInterleaved(x3, route.token, gu[0], gu[1], .{}, route.sel, aux, 4, 16, true, true, st)) orelse return error.KernelDeclinedTestShape;
    const act16_arr = try g.adopt(act16);
    const y16_arr = (try gnax.sortedGatherPrompt(act16_arr, dw[0], dw[1], .{}, route.sel, 4, 16, true, true, st)) orelse return error.KernelDeclinedTestShape;
    const y16 = try hostF32(&g, try g.adopt(y16_arr));

    // The f64 truth over the NVFP4 values (exact in f32) and the bf16 input.
    const deq = struct {
        fn of(gg: *Graph, w: Array, sc: Array) ![]const f32 {
            return hostF32(gg, try gg.call(mlx.mlx_dequantize, .{ w, sc, Array{}, mlx.mlx_optional_int.some(16), mlx.mlx_optional_int.some(4), "nvfp4", Array{}, mlx.mlx_optional_dtype{ .value = .float32, .has_value = true } }));
        }
    };
    const wg = try deq.of(&g, gu[0], gu[1]);
    const wd = try deq.of(&g, dw[0], dw[1]);
    const picked = try grouped.reference.samples(a, route.ids);
    const ref = try a.alloc(f64, picked.len * hid);
    const got8 = try a.alloc(f64, picked.len * hid);
    const got16 = try a.alloc(f64, picked.len * hid);
    const act = try a.alloc(f64, inter);
    for (picked, 0..) |r, pi| {
        const e: usize = route.ids[r];
        const x = xb[@as(usize, route.map[r]) * hid ..][0..hid];
        for (0..inter) |i| {
            var gate: f64 = 0;
            var up: f64 = 0;
            const rg = wg[(e * 2 * inter + 2 * i) * hid ..][0..hid];
            const ru = wg[(e * 2 * inter + 2 * i + 1) * hid ..][0..hid];
            for (x, rg, ru) |xv1, gv, uv| {
                gate += @as(f64, xv1) * gv;
                up += @as(f64, xv1) * uv;
            }
            act[i] = softSwiglu(gate, up);
        }
        for (0..hid) |col| {
            var y: f64 = 0;
            for (act, wd[(e * hid + col) * inter ..][0..inter]) |av, wv| y += av * wv;
            ref[pi * hid + col] = y;
            got8[pi * hid + col] = y8[r * hid + col];
            got16[pi * hid + col] = y16[r * hid + col];
        }
    }
    const d8 = relative(got8, ref);
    const d16 = relative(got16, ref);
    std.debug.print("[inkling2 experts_i8] expert outputs vs f64 over the NVFP4 values, {d} pairs: int8 l2 {d:.4} max {d:.4}; served bf16 l2 {d:.4} max {d:.4}\n", .{ picked.len, d8[0], d8[1], d16[0], d16[1] });
    try testing.expect(d8[0] <= 0.03);
}

/// Launches main's `mid` over random inputs of a prompt's first pass (ONE_TG, MSG 0) and its int8 twin: { X, X twin,
/// XQ, XS }.
fn midPair(g: *Graph, rows: c_int) ![4]Array {
    const d = t_hidden;
    const kt: c_int = 4;
    const off: c_int = 2048;
    const nb: c_int = 2;
    const tg = kernels.streamGroup(@intCast(d)) orelse return error.SkipZigTest;
    const rnd = struct {
        fn of(gg: *Graph, seed: u64, shape: []const c_int, dt: Dtype, sd: f32) !Array {
            const ki = try gg.call(mlx.mlx_random_key, .{0x6100 + seed});
            return gg.call(mlx.mlx_random_normal, .{ shape.ptr, shape.len, dt, 0, sd, ki });
        }
    };
    const op = try rnd.of(g, 0, &.{ 1, rows, d }, .bfloat16, 1);
    const stt = try rnd.of(g, 1, &.{ 1, kt - 1, off + 2 * d }, .float32, 1);
    const aw = try rnd.of(g, 2, &.{ d, kt, 1 }, .bfloat16, 0.3);
    const hin = try rnd.of(g, 3, &.{ 1, rows, d }, .bfloat16, 1);
    const normed = try rnd.of(g, 4, &.{ 1, rows, d }, .float32, 1);
    const blk = try rnd.of(g, 5, &.{ 1, rows, nb, d }, .float32, 1);
    const qy = try rnd.of(g, 6, &.{d}, .float32, 0.02);
    const pn = try g.astype(try g.addScalar(try rnd.of(g, 7, &.{d}, .float32, 0.1), 1.0), .bfloat16);
    const pr = try g.fromSlice(f32, &.{ 0.4472136, 1e-6 }, &.{2});
    const par = try g.zeros(&.{1}, .int32);
    const ins = [_]Array{ op, stt, aw, hin, normed, blk, qy, pn, hin, pr, par };
    const targs: kernels.TArgs = &.{
        .{ "T", .{ .dtype = .bfloat16 } }, .{ "XT", .{ .dtype = .bfloat16 } }, .{ "WT", .{ .dtype = .bfloat16 } }, .{ "GT", .{ .dtype = .float32 } },
        .{ "TG", .{ .int = tg } },         .{ "D", .{ .int = d } },            .{ "KT", .{ .int = kt } },          .{ "OFF", .{ .int = off } },
        .{ "NB", .{ .int = nb } },         .{ "BOUND", .{ .int = 0 } },        .{ "MSG", .{ .int = 0 } },          .{ "TREE", .{ .int = 0 } },
        .{ "ONE_TG", .{ .int = 1 } },
    };
    const base = try kernels.launchGrid(g, &kernels.mid_kernel, &ins, 5, .{
        .{ .shape = &.{ 1, rows, d }, .dtype = .float32 }, .{ .shape = &.{ 1, rows, d }, .dtype = .bfloat16 }, .{ .shape = &.{ 1, rows, d }, .dtype = .float32 }, kernels.unused, kernels.unused,
    }, .{ tg, rows, 1 }, .{ tg, 1, 1 }, targs);
    const twin = try kernels.launchGrid(g, &mid_kernel, &ins, 7, .{
        .{ .shape = &.{ 1, rows, d }, .dtype = .float32 }, .{ .shape = &.{ 1, rows, d }, .dtype = .bfloat16 },             .{ .shape = &.{ 1, rows, d }, .dtype = .float32 }, kernels.unused, kernels.unused,
        .{ .shape = &.{ rows, d }, .dtype = .int8 },       .{ .shape = &.{ rows, @divExact(d, 128) }, .dtype = .float32 },
    }, .{ tg, rows, 1 }, .{ tg, 1, 1 }, targs);
    return .{ base[1], twin[1], twin[5], twin[6] };
}

/// Whether `xq`, `xs` are the 128-group quantization of `x`: scales within 1e-6 relative, codes within one step and
/// all but 1 in 1000 exact. Returns the count of codes off by one.
fn expectRowsQuant(a: std.mem.Allocator, x: []const f32, xq: []const f32, xs: []const f32) !usize {
    const want = try quantRows(a, x, 128);
    var off: usize = 0;
    for (want[1], xs) |w, h| try testing.expect(@abs(w - h) <= 1e-6 * w);
    for (want[0], xq) |w, h| {
        try testing.expect(@abs(w - h) <= 1);
        if (w != h) off += 1;
    }
    try testing.expect(off * 1000 <= xq.len);
    return off;
}

// Bar: the producers' int8 twins (`mid` on a prompt's first pass, `norm_row` on a later pass) write main's X bit for bit
// and the 128-group int8 quantization of it.
test "inkling2 experts_i8: the mid and norm twins write main's X and its 128-group int8 copy" {
    try skipUnlessNax();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const st = mlx.gpuStream();
    var g = Graph.init(gpa, st);
    defer g.deinit();
    const rows: c_int = 200;
    const m = try midPair(&g, rows);
    const x_main = try hostF32(&g, m[0]);
    try testing.expectEqualSlices(f32, x_main, try hostF32(&g, m[1]));
    const mid_off = try expectRowsQuant(a, x_main, try hostF32(&g, m[2]), try hostF32(&g, m[3]));

    const cfg = testConfig();
    const key = try g.call(mlx.mlx_random_key, .{0x62});
    const y = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, rows, t_hidden }, 3, .float32, 0, 2, key });
    const nw = try g.astype(try g.addScalar(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{t_hidden}, 1, .float32, 0, 0.1, key }), 1.0), .bfloat16);
    const eps = try g.fromSlice(f32, &.{1e-6}, &.{1});
    const twin = (try normRows(&g, .prompt, &cfg, eps, y, nw, .bfloat16)) orelse return error.SkipZigTest;
    const tg = kernels.streamGroup(@intCast(t_hidden)).?;
    const base = try kernels.launchGrid(&g, &kernels.norm_row_kernel, &.{ y, nw, nw, nw, y, eps }, 2, .{ .{ .shape = &.{ 1, rows, t_hidden }, .dtype = .bfloat16 }, kernels.unused }, .{ tg, rows, 1 }, .{ tg, 1, 1 }, &.{
        .{ "T", .{ .dtype = .bfloat16 } }, .{ "TG", .{ .int = tg } }, .{ "D", .{ .int = t_hidden } }, .{ "J", .{ .int = 1 } }, .{ "E", .{ .int = 0 } }, .{ "ROW", .{ .int = 1 } },
    });
    const xn = try hostF32(&g, base[0]);
    try testing.expectEqualSlices(f32, xn, try hostF32(&g, twin[0]));
    const norm_off = try expectRowsQuant(a, xn, try hostF32(&g, twin[1]), try hostF32(&g, twin[2]));
    std.debug.print("[inkling2 experts_i8] producers' int8 copies: mid {d}, norm {d} codes one step off the host's\n", .{ mid_off, norm_off });
}

// Bar: level 2's expert bill is every layer's gate_up and down copies at Inkling 2 Mini's shapes (25.48 GB), and 0 at
// shapes the tiles do not take.
test "inkling2 experts_i8: the copies' bill is every layer's two banks at the release's shapes" {
    var c = testConfig();
    c.num_experts = 128;
    c.num_hidden_layers = 24;
    try testing.expectEqual(@as(u64, 25_480_396_800), copyBytes(&c));
    c.moe_intermediate_size = 1000;
    try testing.expectEqual(@as(u64, 0), copyBytes(&c));
}
