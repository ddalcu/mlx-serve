//! Two CUDA launches for routed experts. The fp banks follow MLX's row_dot and the affine
//! banks follow gather_qmv. Round each projection and each term in the routing sum as MLX does.
const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");

pub const Format = enum(c_int) { mxfp8 = 1, mxfp4 = 2, nvfp4 = 3, affine4 = 4 };

pub const Shared = @import("moe_affine4.zig").Shared;
const activations = @import("../mlp/fused_activations.zig");
const prefillComputeDtype = @import("../linear/prefill_dq_gemm.zig").prefillComputeDtype;
pub const THREADS = 8 * 32;

/// Packed codes [E, N, K*bits/32], scales and (for affine) offsets [E, N, K/group].
pub const Bank = struct {
    w: mlx.mlx_array,
    s: mlx.mlx_array,
    b: mlx.mlx_array = .{},

    fn groupSize(bank: Bank, fmt: Format, dt: mlx.mlx_dtype, e: c_int, n: c_int, k: c_int) ?c_int {
        if (bank.w.ctx == null or bank.s.ctx == null or mlx.mlx_array_dtype(bank.w) != .uint32) return null;
        const bits: c_int = if (fmt == .mxfp8) 8 else 4;
        if (@rem(k, 32) != 0 or !std.mem.eql(c_int, mlx.getShape(bank.w), &.{ e, n, @divExact(k, 32) * bits })) return null;
        const ss = mlx.getShape(bank.s);
        if (ss.len != 3 or ss[0] != e or ss[1] != n or ss[2] <= 0 or @rem(k, ss[2]) != 0) return null;
        const group = @divExact(k, ss[2]);
        if (fmt == .affine4) {
            if (!affineWidth(4, @intCast(group)) or bank.b.ctx == null or mlx.mlx_array_dtype(bank.s) != dt or
                mlx.mlx_array_dtype(bank.b) != dt or !std.mem.eql(c_int, mlx.getShape(bank.b), ss)) return null;
        } else {
            const expected: c_int = if (fmt == .nvfp4) 16 else 32;
            if (group != expected or mlx.mlx_array_dtype(bank.s) != .uint8) return null;
        }
        return group;
    }
};

pub fn affineWidth(bits: u32, group: u32) bool {
    return bits == 4 and @import("moe_prefill_cuda.zig").affineWidth(bits, group);
}

const HEADER = kernelSource("kernels/moe/moe_cuda_header.cu");

// Grid (I/8 blocks, B*TOPK): one warp per intermediate row, gate and up rows of one expert.
const GU_SOURCE = kernelSource("kernels/moe/moe_cuda_gu.cu");

// Each block produces 32 down dots, in groups of TOPK per output column.
const DR_SOURCE = kernelSource("kernels/moe/moe_cuda_dr.cu");

// Only affine banks bind offsets and the sigmoid table.
var gu_kernel: [2]?mlx.mlx_fast_cuda_kernel = @splat(null);
var dr_kernel: [2]?mlx.mlx_fast_cuda_kernel = @splat(null);
var engaged: std.EnumArray(Format, bool) = .initFill(false);
/// Decodes served by the two launches (the tests assert the path engaged).
pub var served: u64 = 0;

fn makeKernel(affine: bool, name: [*:0]const u8, ins: []const [*:0]const u8, source: [*:0]const u8, out: [*:0]const u8) !mlx.mlx_fast_cuda_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const outs = [_][*:0]const u8{out};
    const out_vec = mlx.mlx_vector_string_new_data(&outs, 1);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_cuda_kernel_new(name, in_vec, out_vec, source, if (affine) "#define MSV_AFFINE4\n" ++ HEADER else HEADER, true, 0);
    if (k.ctx == null) return error.CudaKernelCreateFailed;
    return k;
}

fn launch(kernel: mlx.mlx_fast_cuda_kernel, out_size: c_int, dt: mlx.mlx_dtype, grid: [3]c_int, tmpl: []const struct { [*:0]const u8, c_int }, inputs: []const mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const c = mlx.mlx_fast_cuda_kernel_config_new();
    defer mlx.mlx_fast_cuda_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_output_arg(c, &[_]c_int{out_size}, 1, dt));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_grid(c, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_set_thread_group(c, THREADS, 1, 1));
    try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_dtype(c, "T", dt));
    for (tmpl) |a| try mlx.check(mlx.mlx_fast_cuda_kernel_config_add_template_arg_int(c, a[0], a[1]));
    const v = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    var o = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o);
    try mlx.check(mlx.mlx_fast_cuda_kernel_apply(&o, kernel, v, c, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, o, 0));
    return y;
}

const Result = struct { act: mlx.mlx_array, sum: mlx.mlx_array };

fn decline(fmt: Format, comptime reason: []const u8) ?Result {
    const Once = struct {
        const message = "[moe] CUDA fused decode declined {s}: " ++ reason ++ "\n";
        var seen: std.EnumArray(Format, bool) = .initFill(false);
    };
    if (!Once.seen.get(fmt)) {
        Once.seen.set(fmt, true);
        log.info(Once.message, .{@tagName(fmt)});
    }
    return null;
}

/// x [B, D], inds and scores [B, TOPK]. Returns the flat weighted sum including any gated shared expert.
pub fn decode(s: mlx.mlx_stream, x: mlx.mlx_array, gate: Bank, up: Bank, down: Bank, gate_scale: ?mlx.mlx_array, inds: mlx.mlx_array, scores: mlx.mlx_array, fmt: Format, shared: ?Shared) !?mlx.mlx_array {
    const y = (try project(s, x, gate, up, down, gate_scale, inds, scores, fmt, shared)) orelse return null;
    _ = mlx.mlx_array_free(y.act);
    return y.sum;
}

fn project(s: mlx.mlx_stream, x: mlx.mlx_array, gate: Bank, up: Bank, down: Bank, gate_scale: ?mlx.mlx_array, inds: mlx.mlx_array, scores: mlx.mlx_array, fmt: Format, shared: ?Shared) !?Result {
    if (@import("builtin").os.tag.isDarwin() or !mlx.cudaAvailable() or !mlx.streamOnGpuDevice(s)) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return decline(fmt, "expected BF16 or FP16 input");
    const xs = mlx.getShape(x);
    const is = mlx.getShape(inds);
    if (xs.len != 2 or is.len != 2 or is[0] != xs[0] or !std.mem.eql(c_int, is, mlx.getShape(scores)) or
        mlx.mlx_array_dtype(scores) != dt or mlx.mlx_array_dtype(inds) != .uint32) return decline(fmt, "route shape or dtype");
    const rows = xs[0];
    const topk = is[1];
    if (rows < 1 or rows > 16 or topk < 1 or topk > 32) return decline(fmt, "requires 1-16 rows and top-k 1-32");
    const affine = fmt == .affine4;
    if (affine and (!activations.swigluFusedEnabled() or
        ((rows > 1 or gate_scale != null) and prefillComputeDtype(dt, .affine, true) != dt))) return decline(fmt, "SwiGLU or prefill dtype override");

    if (gate.w.ctx == null or down.w.ctx == null) return decline(fmt, "missing expert weights");
    const gsh = mlx.getShape(gate.w);
    const dsh = mlx.getShape(down.w);
    if (gsh.len != 3 or dsh.len != 3 or gsh[0] <= 0 or gsh[1] <= 0 or dsh[1] <= 0 or xs[1] != dsh[1]) return decline(fmt, "expert dimensions");
    const E = gsh[0];
    const D = dsh[1];
    const I = gsh[1];
    if (affine and (gate.s.ctx == null or up.s.ctx == null or down.s.ctx == null)) return decline(fmt, "dense bank without quantization scales");
    const gg = gate.groupSize(fmt, dt, E, I, D) orelse return decline(fmt, "gate codes, scales or offsets");
    const ug = up.groupSize(fmt, dt, E, I, D) orelse return decline(fmt, "up codes, scales or offsets");
    const dg = down.groupSize(fmt, dt, E, D, I) orelse return decline(fmt, "down codes, scales or offsets");
    if (gate_scale) |g| {
        if (g.ctx == null or mlx.mlx_array_dtype(g) != dt or mlx.mlx_array_size(g) != E) return decline(fmt, "gate expert scale");
    }
    if (shared) |sh| {
        if (!affine or sh.down.ctx == null or sh.logit.ctx == null or mlx.mlx_array_dtype(sh.down) != dt or
            mlx.mlx_array_dtype(sh.logit) != dt or mlx.mlx_array_size(sh.logit) != rows or
            mlx.mlx_array_size(sh.down) != mlx.mlx_array_size(x)) return decline(fmt, "shared expert shape or dtype");
    }

    const dpb = @divTrunc(32, topk);
    const blocks = @divTrunc(D - 1, dpb) + 1;
    const max = std.math.maxInt(c_int);
    if (I > @divTrunc(max, @max(32, rows * topk)) or D > @divTrunc(max, rows) or
        blocks > @divTrunc(max, THREADS)) return decline(fmt, "launch or output exceeds MLX int32 dimensions");

    const slot = @intFromBool(affine);
    const gu = &gu_kernel[slot];
    const dr = &dr_kernel[slot];
    const gu_names = [_][*:0]const u8{ "x", "gw", "gs", "uw", "us", "inds", "gscale", "gb", "ub", "sigtab" };
    const dr_names = [_][*:0]const u8{ "act", "dw", "ds", "inds", "scores", "db", "sd", "logit", "sigtab" };
    const ng: usize = if (affine) gu_names.len else 7;
    const nd: usize = if (affine) dr_names.len else 5;
    if (gu.* == null) gu.* = try makeKernel(affine, "msv_moe_gate_up", gu_names[0..ng], GU_SOURCE, "act");
    if (dr.* == null) dr.* = try makeKernel(affine, "msv_moe_down_sum", dr_names[0..nd], DR_SOURCE, "y");
    const tmpl = [_]struct { [*:0]const u8, c_int }{
        .{ "FMT", @backingInt(fmt) },
        .{ "D", D },
        .{ "I", I },
        .{ "TOPK", topk },
        .{ "GSCALE", @intFromBool(gate_scale != null) },
        .{ "GG", gg },
        .{ "UG", ug },
        .{ "DG", dg },
        .{ "SHARED", @intFromBool(shared != null) },
    };
    const args: []const struct { [*:0]const u8, c_int } = if (affine) &tmpl else tmpl[0..5];
    const sig = if (affine) try activations.sigmoidTableFor(s, dt) else scores;
    const gate_inputs = [_]mlx.mlx_array{ x, gate.w, gate.s, up.w, up.s, inds, gate_scale orelse scores, gate.b, up.b, sig };
    const act = try launch(gu.*.?, rows * topk * I, dt, .{ I * 32, rows * topk, 1 }, args, gate_inputs[0..ng], s);
    errdefer _ = mlx.mlx_array_free(act);

    const tail = shared orelse Shared{ .down = x, .logit = scores };
    const down_inputs = [_]mlx.mlx_array{ act, down.w, down.s, inds, scores, down.b, tail.down, tail.logit, sig };
    const y = try launch(dr.*.?, rows * D, dt, .{ THREADS * blocks, rows, 1 }, args, down_inputs[0..nd], s);
    if (!engaged.get(fmt)) {
        engaged.set(fmt, true);
        log.info("[moe] CUDA fused decode engaged: {s} top-{d} D={d} I={d}\n", .{ @tagName(fmt), topk, D, I });
    }
    served += 1;
    return .{ .act = act, .sum = y };
}

const testing = std.testing;

/// The arrays of one test; `free` releases every one.
const Bag = struct {
    items: [128]mlx.mlx_array = undefined,
    n: usize = 0,
    fn keep(b: *Bag, a: mlx.mlx_array) mlx.mlx_array {
        b.items[b.n] = a;
        b.n += 1;
        return a;
    }
    fn free(b: *Bag) void {
        for (b.items[0..b.n]) |a| _ = mlx.mlx_array_free(a);
    }
};

fn rand(b: *Bag, s: mlx.mlx_stream, key: u64, shape: []const c_int, lo: f32, hi: f32, dt: mlx.mlx_dtype) !mlx.mlx_array {
    var k = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_key(&k, key));
    _ = b.keep(k);
    var lo_a = b.keep(mlx.mlx_array_new_float(lo));
    var hi_a = b.keep(mlx.mlx_array_new_float(hi));
    _ = &lo_a;
    _ = &hi_a;
    var u = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_uniform(&u, lo_a, hi_a, shape.ptr, shape.len, .float32, k, s));
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&o, b.keep(u), dt, s));
    return b.keep(o);
}

/// The production decode chain: per-projection unsorted gather_qmm, the gate scale picked by
/// expert, silu(g) * u, down, the routing weight, then the sum over experts.
fn chain(b: *Bag, s: mlx.mlx_stream, x: mlx.mlx_array, g: [2]mlx.mlx_array, u: [2]mlx.mlx_array, d: [2]mlx.mlx_array, gscale: mlx.mlx_array, inds: mlx.mlx_array, scores: mlx.mlx_array, mode: [*:0]const u8, group: c_int, bits: c_int) !mlx.mlx_array {
    const O = struct {
        fn r(bb: *Bag, comptime f: anytype, args: anytype) !mlx.mlx_array {
            var o = mlx.mlx_array_new();
            try mlx.check(@call(.auto, f, .{&o} ++ args));
            return bb.keep(o);
        }
    };
    const none: mlx.mlx_array = .{ .ctx = null };
    const xs = mlx.getShape(x);
    const rows = xs[0];
    const topk = mlx.getShape(inds)[1];
    const gi = mlx.mlx_optional_int.some(group);
    const bi = mlx.mlx_optional_int.some(bits);
    const x_5 = try O.r(b, mlx.mlx_reshape, .{ x, &[_]c_int{ rows, 1, 1, 1, xs[1] }, 5, s });
    const ind3 = try O.r(b, mlx.mlx_reshape, .{ inds, &[_]c_int{ rows, 1, topk }, 3, s });
    const g_5 = try O.r(b, mlx.mlx_gather_qmm, .{ x_5, g[0], g[1], none, none, ind3, true, gi, bi, mode, none, false, s });
    const gq = try O.r(b, mlx.mlx_reshape, .{ g_5, &[_]c_int{ rows, 1, topk, -1 }, 4, s });
    const pick = try O.r(b, mlx.mlx_take_axis, .{ gscale, ind3, 0, s });
    const gsc = try O.r(b, mlx.mlx_multiply, .{ gq, try O.r(b, mlx.mlx_expand_dims, .{ pick, -1, s }), s });
    const sl = try O.r(b, mlx.mlx_multiply, .{ gsc, try O.r(b, mlx.mlx_sigmoid, .{ gsc, s }), s });
    const u_5 = try O.r(b, mlx.mlx_gather_qmm, .{ x_5, u[0], u[1], none, none, ind3, true, gi, bi, mode, none, false, s });
    const act = try O.r(b, mlx.mlx_multiply, .{ sl, try O.r(b, mlx.mlx_reshape, .{ u_5, &[_]c_int{ rows, 1, topk, -1 }, 4, s }), s });

    const d_5 = try O.r(b, mlx.mlx_gather_qmm, .{ try O.r(b, mlx.mlx_expand_dims, .{ act, -2, s }), d[0], d[1], none, none, ind3, true, gi, bi, mode, none, false, s });
    const dq = try O.r(b, mlx.mlx_reshape, .{ d_5, &[_]c_int{ rows, 1, topk, -1 }, 4, s });
    const sc = try O.r(b, mlx.mlx_reshape, .{ scores, &[_]c_int{ rows, 1, topk, 1 }, 4, s });
    const w = try O.r(b, mlx.mlx_multiply, .{ dq, sc, s });
    return O.r(b, mlx.mlx_reshape, .{ try O.r(b, mlx.mlx_sum_axis, .{ w, 2, false, s }), &[_]c_int{ rows, xs[1] }, 2, s });
}

test "moe_cuda: decode rows are bit-identical to the composed gather chain (nvfp4, mxfp8; 1 and 3 rows)" {
    if (!mlx.cudaAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const E: c_int = 16;
    const D: c_int = 2560;
    const I: c_int = 640;
    const K: c_int = 10;
    const cases = [_]struct { fmt: Format, mode: [*:0]const u8, group: c_int, bits: c_int }{ .{ .fmt = .nvfp4, .mode = "nvfp4", .group = 16, .bits = 4 }, .{ .fmt = .mxfp8, .mode = "mxfp8", .group = 32, .bits = 8 } };
    for (cases) |c| {
        for ([_]c_int{ 1, 3 }) |rows| {
            var b: Bag = .{};
            defer b.free();
            var banks: [3][2]mlx.mlx_array = undefined;
            for (&banks, [3][3]c_int{ .{ E, I, D }, .{ E, I, D }, .{ E, D, I } }, 0..) |*bank, sh, i| {
                const w = try rand(&b, s, 10 + i, &sh, -0.05, 0.05, .bfloat16);
                var tri = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(tri);
                try mlx.check(mlx.mlx_quantize(&tri, w, mlx.mlx_optional_int.some(c.group), mlx.mlx_optional_int.some(c.bits), c.mode, .{}, s));
                for (bank, 0..) |*a, j| {
                    a.* = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_vector_array_get(a, tri, j));
                    _ = b.keep(a.*);
                }
            }
            const x = try rand(&b, s, 1, &.{ rows, D }, -2, 2, .bfloat16);
            const gscale = try rand(&b, s, 2, &.{E}, 0.5, 1.5, .bfloat16);
            const scores = try rand(&b, s, 3, &.{ rows, K }, 0.0, 0.3, .bfloat16);
            var idata_buf: [3 * 32]u32 = undefined;
            const idata = idata_buf[0..@intCast(rows * K)];
            for (idata, 0..) |*v, i| v.* = @intCast((i * 7 + i / 5) % @as(usize, E));
            const inds = b.keep(mlx.mlx_array_new_data(idata.ptr, &[_]c_int{ rows, K }, 2, .uint32));
            const before = served;
            const got = b.keep((try decode(s, x, .{ .w = banks[0][0], .s = banks[0][1] }, .{ .w = banks[1][0], .s = banks[1][1] }, .{ .w = banks[2][0], .s = banks[2][1] }, gscale, inds, scores, c.fmt, null)) orelse return error.Declined);
            try testing.expectEqual(before + 1, served);
            const ref = try chain(&b, s, x, .{ banks[0][0], banks[0][1] }, .{ banks[1][0], banks[1][1] }, .{ banks[2][0], banks[2][1] }, gscale, inds, scores, c.mode, c.group, c.bits);
            var got2 = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&got2, got, &[_]c_int{ rows, D }, 2, s));
            _ = b.keep(got2);
            var eq = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_equal(&eq, got2, ref, false, s));
            try mlx.check(mlx.mlx_array_eval(b.keep(eq)));
            var same = false;
            try mlx.check(mlx.mlx_array_item_bool(&same, eq));
            if (!same) {
                var eqe = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_equal(&eqe, got2, ref, s));
                var diff = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_logical_not(&diff, b.keep(eqe), s));
                var cnt = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_sum(&cnt, b.keep(diff), false, s));
                var n: f32 = 0;
                var cf = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&cf, b.keep(cnt), .float32, s));
                try mlx.check(mlx.mlx_array_eval(b.keep(cf)));
                try mlx.check(mlx.mlx_array_item_float32(&n, cf));
                std.debug.print("moe_cuda {s} rows={d}: {d} of {d} outputs differ from the chain\n", .{ c.mode, rows, n, rows * D });
            }
            try testing.expect(same);
        }
    }
}

const ops = @import("../../../mlx/ops.zig");

fn random(g: *ops.Graph, shape: []const c_int, seed: u64, scale: f32, dt: mlx.mlx_dtype) !ops.Array {
    const key = try g.call(mlx.mlx_random_key, .{seed});
    return g.call(mlx.mlx_random_normal, .{ shape.ptr, shape.len, dt, 0, scale, key });
}

fn affineBank(g: *ops.Graph, e: c_int, n: c_int, k: c_int, group: c_int, dt: mlx.mlx_dtype, seed: u64) !Bank {
    const w = try random(g, &.{ e, n, k }, seed, 0.04, dt);
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, w, mlx.mlx_optional_int.some(group), mlx.mlx_optional_int.some(4), "affine", .{}, g.s));
    return .{
        .w = try g.call(mlx.mlx_vector_array_get, .{ q, 0 }),
        .s = try g.call(mlx.mlx_vector_array_get, .{ q, 1 }),
        .b = try g.call(mlx.mlx_vector_array_get, .{ q, 2 }),
    };
}

fn gather(g: *ops.Graph, x: ops.Array, bank: Bank, group: c_int, ids: ops.Array, sorted: bool) !ops.Array {
    const opt = mlx.mlx_optional_int;
    return g.call(mlx.mlx_gather_qmm, .{ x, bank.w, bank.s, bank.b, ops.Array{}, ids, true, opt.some(group), opt.some(4), "affine", ops.Array{}, sorted });
}

test "moe_cuda: affine4 activation and weighted sum match MLX bytes for direct and sorted gathers" {
    if (@import("builtin").os.tag.isDarwin() or !mlx.cudaAvailable()) return error.SkipZigTest;
    const Case = struct { d: c_int, i: c_int, e: c_int, k: c_int, groups: [3]c_int, dt: mlx.mlx_dtype = .bfloat16, scaled: bool = false };
    for ([_]Case{
        .{ .d = 2048, .i = 512, .e = 256, .k = 8, .groups = .{ 64, 64, 64 } },
        .{ .d = 672, .i = 288, .e = 37, .k = 5, .groups = .{ 32, 32, 32 } },
        .{ .d = 1152, .i = 640, .e = 49, .k = 10, .groups = .{ 128, 64, 128 }, .scaled = true },
        .{ .d = 768, .i = 384, .e = 13, .k = 3, .groups = .{ 64, 128, 32 }, .dt = .float16 },
        .{ .d = 640, .i = 96, .e = 7, .k = 1, .groups = .{ 32, 32, 32 } },
        .{ .d = 1024, .i = 256, .e = 43, .k = 32, .groups = .{ 32, 64, 128 } },
    }) |c| {
        var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
        defer g.deinit();
        const gate = try affineBank(&g, c.e, c.i, c.d, c.groups[0], c.dt, 9);
        const up = try affineBank(&g, c.e, c.i, c.d, c.groups[1], c.dt, 10);
        const down = try affineBank(&g, c.e, c.d, c.i, c.groups[2], c.dt, 11);
        const scale = try random(&g, &.{c.e}, 13, 0.5, c.dt);
        for (1..17) |r| {
            const rows: c_int = @intCast(r);
            const pairs = rows * c.k;
            var t = g.scope();
            defer t.deinit();
            const x = try random(&t, &.{ rows, c.d }, 15, 1, c.dt);
            var ids: [16 * 32]u32 = undefined;
            for (ids[0..@intCast(pairs)], 0..) |*id, j| id.* = @intCast(if (j % 4 == 0) c.e - 1 else @mod(@as(c_int, @intCast(j)) * 7, c.e));
            const inds = try t.fromSlice(u32, ids[0..@intCast(pairs)], &.{ rows, c.k });
            const scores = try random(&t, &.{ rows, c.k }, 16, 0.2, c.dt);
            const sorted = rows > 1 or c.scaled;
            const flat = try t.reshape(inds, &.{pairs});
            const order = if (sorted) try t.argsort(flat, 0) else try t.arange(0, @floatFromInt(pairs), 1, .uint32);
            const rhs = if (sorted) try t.take(flat, order, 0) else inds;
            const input = if (sorted) blk: {
                const lhs = try t.broadcast(try t.expandDims(x, 1), &.{ rows, c.k, c.d });
                break :blk try t.take(try t.reshape(lhs, &.{ pairs, 1, c.d }), order, 0);
            } else try t.reshape(x, &.{ rows, 1, 1, c.d });
            const a = try gather(&t, input, gate, c.groups[0], rhs, sorted);
            const u = try gather(&t, input, up, c.groups[1], rhs, sorted);
            const gs = if (c.scaled) scale else null;
            const scaled = if (gs) |s| try t.mul(a, try t.reshape(try t.take(s, rhs, 0), &.{ pairs, 1, 1 })) else a;
            const product = try t.mul(try t.mul(scaled, try t.sigmoid(scaled)), u);
            const d = try gather(&t, product, down, c.groups[2], rhs, sorted);
            const inverse = try t.argsort(order, 0);
            const act = try t.take(try t.reshape(product, &.{ pairs, c.i }), inverse, 0);
            const projected = try t.reshape(try t.take(try t.reshape(d, &.{ pairs, c.d }), inverse, 0), &.{ rows, c.k, c.d });
            const sum = try t.sum(try t.mul(projected, try t.expandDims(scores, -1)), 1, false);
            const tail = Shared{ .down = try random(&t, ops.shape(x), 17, 1, c.dt), .logit = try random(&t, &.{ rows, 1 }, 18, 1, c.dt) };
            const total = try t.add(sum, try t.mul(try t.sigmoid(tail.logit), tail.down));
            for ([_]?Shared{ null, tail }) |shared| {
                const got = (try project(g.s, x, gate, up, down, gs, inds, scores, .affine4, shared)) orelse return error.AffineDecodeDeclined;
                defer _ = mlx.mlx_array_free(got.act);
                defer _ = mlx.mlx_array_free(got.sum);
                try ops.expectBitEqual(try t.reshape(got.act, ops.shape(act)), act);
                try ops.expectBitEqual(try t.reshape(got.sum, ops.shape(sum)), if (shared != null) total else sum);
            }
            if (r == 1) {
                var bad = up;
                bad.b = .{};
                try testing.expect(try decode(g.s, x, gate, bad, down, null, inds, scores, .affine4, null) == null);
                bad.b = try t.sliceAxis(up.b, 1, 0, c.i - 1);
                try testing.expect(try decode(g.s, x, gate, bad, down, null, inds, scores, .affine4, null) == null);
            }
        }
    }
}
