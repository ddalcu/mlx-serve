//! oMLX's oQh v2 weights: W = diag(out) H128 diag(rscale) (q - center) H diag(in), q trellis-coded in 16x16 tiles
//! (`codes.zig`), H the normalized Walsh-Hadamard. `<base>.tq_{words,rscale,isign,osign}`; a SwiGLU's gate and up are
//! one matrix, `gate_up_proj`, gate rows first.

const std = @import("std");
const abi = @import("../../../abi/quant.zig");
const mlx = @import("../../../mlx/ffi.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const Graph = @import("../../../mlx/ops.zig").Graph;
const native = @import("../native.zig");
const rht = @import("../hadamard/rht.zig");
const codes_mod = @import("codes.zig");
const codes = codes_mod.codes;
pub const direct_rows = codes_mod.direct_rows;

const Array = mlx.mlx_array;
const Verdict = abi.Verdict;
const arr = native.arr;
const wrap = native.wrap;
const shapeOf = mlx.getShape;

// ── load: `Weight` holds the words, `scales` the row scales, `side` / `biases` the int8 in / out signs, `bits` the
// index into `codes`, `block` the input rotation ──

fn loadTensor(ctx: *const abi.LoadCtx, name: abi.Str, _: u32, out: *abi.Weight) callconv(.c) Verdict {
    return load(ctx, name.slice(), false, out) catch |e| native.failed(e);
}

/// A bank's gate and up both hold the whole `gate_up_proj`: `swiglu` runs it once.
fn loadBank(ctx: *const abi.LoadCtx, name: abi.Str, _: u32, out: *abi.Weight) callconv(.c) Verdict {
    return load(ctx, name.slice(), true, out) catch |e| native.failed(e);
}

fn load(ctx: *const abi.LoadCtx, name: []const u8, bank: bool, out: *abi.Weight) !Verdict {
    var g = Graph.init(std.heap.c_allocator, .{ .ctx = ctx.stream.ctx });
    defer g.deinit();
    var nb: [256]u8 = undefined;
    var base = name;
    var half: ?c_int = null;
    if (native.tensor(ctx, base, "tq_words").ctx == null) {
        half = if (std.mem.endsWith(u8, name, ".gate_proj")) 0 else if (std.mem.endsWith(u8, name, ".up_proj")) 1 else return error.MissingWeight;
        base = try std.fmt.bufPrint(&nb, "{s}.gate_up_proj", .{name[0..std.mem.lastIndexOfScalar(u8, name, '.').?]});
    }
    const leaves = [_][]const u8{ "tq_words", "tq_rscale", "tq_isign", "tq_osign" };
    var t: [4]Array = undefined;
    for (&t, leaves) |*x, leaf| {
        x.* = native.tensor(ctx, base, leaf);
        if (x.ctx == null) return error.MissingWeight;
    }
    // The kernel reads by these numbers unchecked: a bank's from the config, a linear's from its own tensors.
    const wsh = shapeOf(t[0]);
    const ish = shapeOf(t[2]);
    const joined = half != null;
    const lead: usize = @intFromBool(!bank);
    const lead_in: usize = @intFromBool(!bank or joined);
    if (wsh.len != 3 - lead) return misfit(base, leaves[0]);
    if (ish.len != 3 - lead_in) return misfit(base, leaves[2]);
    const c = if (bank) try codes_mod.experts(ctx.config_json.slice()) else undefined;
    const e = if (bank) c.num_experts else 1;
    const n = if (!bank) wsh[0] else if (joined) 2 *| c.moe_intermediate_size else c.hidden_size;
    const r = ish[ish.len - 1] *| 32;
    const k = if (!bank) ish[0] *| r else if (joined) c.hidden_size else c.moe_intermediate_size;
    if (r <= 0 or r > 4096 or !std.math.isPowerOfTwo(r) or k <= 0 or k > 1 << 20 or @rem(k, r) != 0) return misfit(base, leaves[2]);
    const code = for (codes, 0..) |x, i| {
        if (wsh[wsh.len - 1] *| 256 == k * @as(c_int, @intCast(x.words))) break i;
    } else return misfit(base, leaves[0]);
    if (n <= 0 or @rem(n, @as(c_int, if (joined) 256 else 128)) != 0) return misfit(base, leaves[0]);
    const want = [_][]const c_int{
        (&[_]c_int{ e, n, wsh[wsh.len - 1] })[lead..],
        (&[_]c_int{ e, n })[lead..],
        (&[_]c_int{ e, @divExact(k, r), @divExact(r, 32) })[lead_in..],
        (&[_]c_int{ e, @divExact(n, 128), 4 })[lead..],
    };
    for (t, leaves, want) |x, leaf, sh| if (!std.mem.eql(c_int, shapeOf(x), sh)) return misfit(base, leaf);
    const side = try signs(&g, t[2]);
    t[3] = try signs(&g, t[3]);
    if (!bank) if (half) |h| for ([_]usize{ 0, 1, 3 }) |i| {
        t[i] = try g.sliceAxis(t[i], 0, h * @divExact(n, 2), (h + 1) * @divExact(n, 2));
    };
    out.* = .{
        .w = wrap(g.escape(t[0])),
        .scales = wrap(g.escape(t[1])),
        .side = wrap(g.escape(side)),
        .biases = wrap(g.escape(t[3])),
        .bits = @intCast(code),
        .block = @intCast(r),
    };
    return .ok;
}

fn misfit(base: []const u8, leaf: []const u8) Verdict {
    return codes_mod.unsupported("oQh tensor {s}.{s}, not its matrix's shape", .{ base, leaf });
}

/// `[.., m, b]` words of sign bits (1 = -1, lowest first) as int8 +-1 `[.., m * b * 32]`.
fn signs(g: *Graph, bits: Array) !Array {
    const sh = shapeOf(bits);
    const at = try g.arange(0, 32, 1, .uint32);
    const bit = try g.call(mlx.mlx_bitwise_and, .{ try g.call(mlx.mlx_right_shift, .{ try g.expandDims(bits, -1), at }), try g.scalar(1, .uint32) });
    const pm = try g.sub(try g.scalar(1, .int8), try g.add(try g.astype(bit, .int8), try g.astype(bit, .int8)));
    var to: [8]c_int = undefined;
    @memcpy(to[0 .. sh.len - 2], sh[0 .. sh.len - 2]);
    to[sh.len - 2] = sh[sh.len - 2] * sh[sh.len - 1] * 32;
    return g.reshape(pm, to[0 .. sh.len - 1]);
}

// ── the kernel ──

pub const HEADER = kernelSource("kernels/quant/oqh_header.metal");
pub const SOURCE = kernelSource("kernels/quant/oqh.metal");
var kernel: ?mlx.mlx_fast_metal_kernel = null;

/// `[pairs, n]` f32: row `p / top` of `x` `[.., k]` f32 through matrix `experts[p]`; without `x`, every matrix written
/// out as f16 `[matrices, n, k]`, 1/256 and unscaled: in f16's range whatever the row scale. In the rotated basis.
pub fn decode(g: *Graph, w: *const abi.Weight, x: ?Array, experts: ?Array, top: c_int) !Array {
    if (kernel == null) {
        const ins = [_][*:0]const u8{ "words", "rscale", "x", "experts" };
        const outs = [_][*:0]const u8{"y"};
        const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const made = mlx.mlx_fast_metal_kernel_new("msv_oqh", in_vec, out_vec, SOURCE, HEADER, true, false);
        if (made.ctx == null) return error.MetalKernelCompileFailed;
        kernel = made;
    }
    const c = codes[w.bits];
    const wsh = shapeOf(arr(w.w));
    const n = wsh[wsh.len - 2];
    const k = @divExact(wsh[wsh.len - 1] * 256, @as(c_int, @intCast(c.words)));
    const z = if (experts) |e| shapeOf(e)[0] else matrices(w);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const dt: mlx.mlx_dtype = if (x == null) .float16 else .float32;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ z, n, k }, if (x == null) 3 else 2, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, @divExact(n, 4), z));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 4, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "EXPAND", x == null));
    inline for (.{ .{ "N", n }, .{ "K", k }, .{ "TOP", top }, .{ "KS", c.step }, .{ "F", c.fine }, .{ "MULS", c.muls }, .{ "SCALE", c.scale }, .{ "DELTA", c.delta }, .{ "CENTER256", c.center256 } }) |t|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], @intCast(t[1])));
    const in_vec = mlx.mlx_vector_array_new_data(&[_]Array{ arr(w.w), arr(w.scales), x orelse arr(w.scales), experts orelse arr(w.w) }, 4);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kernel.?, in_vec, cfg, g.s));
    return g.call(mlx.mlx_vector_array_get, .{ outs, 0 });
}

fn matrices(w: *const abi.Weight) c_int {
    const sh = shapeOf(arr(w.w));
    return if (sh.len == 3) sh[0] else 1;
}

// ── the products ──

/// Whether `pairs` rows run on written-out matrices; `product` then takes its experts sorted, a row of `x` each.
fn wide(w: *const abi.Weight, pairs: c_int) bool {
    return pairs > direct_rows * matrices(w);
}

/// The rotated rows `x` through matrices `experts` `[pairs]`, back in the output basis: `[pairs, n]` f32.
fn product(g: *Graph, w: *const abi.Weight, x: Array, experts: Array, top: c_int) !Array {
    const pairs = shapeOf(experts)[0];
    const y = if (!wide(w, pairs)) try decode(g, w, x, experts, top) else blk: {
        const wt = try g.transpose(try decode(g, w, null, null, 1), &.{ 0, 2, 1 });
        const rows = try g.astype(x, .float16);
        const some = if (matrices(w) == 1)
            try g.matmul(rows, try g.reshape(wt, shapeOf(wt)[1..]))
        else
            try g.reshape(try g.call(mlx.mlx_gather_mm, .{ try g.expandDims(rows, 1), wt, Array{}, experts, true }), &.{ pairs, shapeOf(wt)[2] });
        break :blk try g.mul(try g.astype(some, .float32), try g.mulScalar(try rowsOf(g, w.scales, experts), 256));
    };
    return rotate(g, y, try rowsOf(g, w.biases, experts), 128, true);
}

/// A bank's rows of `experts` (signs, scales); a linear's one vector as it is.
fn rowsOf(g: *Graph, all: abi.Array, experts: Array) !Array {
    return if (mlx.mlx_array_ndim(arr(all)) == 1) arr(all) else g.take(arr(all), experts, 0);
}

fn rotate(g: *Graph, x: Array, by: Array, block: u32, inverse: bool) !Array {
    return g.adopt(try rht.transform(try g.astype(x, .float32), by, @intCast(block), inverse, g.s));
}

fn matmul(w: *const abi.Weight, x: abi.Array, s: abi.Stream, out: *abi.Array) callconv(.c) Verdict {
    out.* = wrap(linear(w, arr(x), .{ .ctx = s.ctx }) catch |e| return native.failed(e));
    return .ok;
}

fn linear(w: *const abi.Weight, x: Array, s: mlx.mlx_stream) !Array {
    var g = Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    const sh = shapeOf(x);
    const k = sh[sh.len - 1];
    if (sh.len > 8 or k != @as(c_int, @intCast(mlx.mlx_array_size(arr(w.side))))) return error.OqhShape;
    const rows: c_int = @intCast(mlx.mlx_array_size(x) / @as(usize, @intCast(k)));
    const first = try g.zeros(&.{rows}, .int32);
    const y = try product(&g, w, try rotate(&g, try g.reshape(x, &.{ rows, k }), arr(w.side), w.block, false), first, 1);
    var to: [8]c_int = undefined;
    @memcpy(to[0..sh.len], sh);
    to[sh.len - 1] = shapeOf(y)[1];
    return g.escape(try g.astype(try g.reshape(y, to[0..sh.len]), mlx.mlx_array_dtype(x)));
}

fn swiglu(gate_up: *const abi.Weight, _: *const abi.Weight, down: *const abi.Weight, x: abi.Array, inds: abi.Array, scores: abi.Array, opts: *const abi.Swiglu, s: abi.Stream, out: *abi.Array) callconv(.c) Verdict {
    if (inds.ctx == null or opts.limit != 0) return .refuse(.unsupported, "oqh: a SwiGLU without routes, or a clamped one");
    out.* = wrap(experts4(gate_up, down, arr(x), arr(inds), arr(scores), .{ .ctx = s.ctx }) catch |e| return native.failed(e));
    return .ok;
}

/// `x` [.., D] through its experts `inds` [.., K], summed by `scores`.
fn experts4(gate_up: *const abi.Weight, down: *const abi.Weight, x: Array, inds: Array, scores: Array, s: mlx.mlx_stream) !Array {
    var g = Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    const d = shapeOf(x)[shapeOf(x).len - 1];
    const top = shapeOf(inds)[shapeOf(inds).len - 1];
    const pairs: c_int = @intCast(mlx.mlx_array_size(inds));
    const rows = @divExact(pairs, top);
    var ids = try g.astype(try g.reshape(inds, &.{pairs}), .int32);
    var in = try rotate(&g, try g.reshape(x, &.{ rows, d }), arr(gate_up.side), gate_up.block, false);
    const order = if (wide(gate_up, pairs)) try g.argsort(ids, 0) else null;
    if (order) |o| {
        ids = try g.take(ids, o, 0);
        in = try g.take(in, try g.call(mlx.mlx_floor_divide, .{ o, try g.scalar(@floatFromInt(top), .uint32) }), 0);
    }
    const gu = try product(&g, gate_up, in, ids, if (order == null) top else 1);
    const inter = @divExact(shapeOf(gu)[1], 2);
    const gate = try g.sliceAxis(gu, 1, 0, inter);
    const act = try g.mul(try g.mul(gate, try g.sigmoid(gate)), try g.sliceAxis(gu, 1, inter, 2 * inter));
    var y = try product(&g, down, try rotate(&g, act, try rowsOf(&g, down.side, ids), down.block, false), ids, 1);
    if (order) |o| y = try g.take(y, try g.argsort(o, 0), 0);
    const by = try g.astype(try g.reshape(scores, &.{ rows, top, 1 }), .float32);
    const sum = try g.sum(try g.mul(try g.reshape(y, &.{ rows, top, d }), by), 1, false);
    return g.escape(try g.astype(try g.reshape(sum, shapeOf(x)), mlx.mlx_array_dtype(x)));
}

fn moe(_: *const abi.Weight, _: abi.Array, _: abi.Array, _: abi.Array, _: bool, _: abi.Stream, _: *abi.Array) callconv(.c) Verdict {
    return .refuse(.unsupported, "oqh: one expert projection alone (its gate and up are one matrix)");
}

pub const table: abi.QuantTable = blk: {
    var t = native.table("oqh", &native.billStored);
    t.load_tensor = &loadTensor;
    t.load_bank = &loadBank;
    t.matmul = &matmul;
    t.moe = &moe;
    t.swiglu = &swiglu;
    break :blk t;
};
