//! The released widths, with a slice of independent output channels for the
//! projections. The scan checks every FP32 state entry, including rollback.
const std = @import("std");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const mlx = @import("../../mlx/ffi.zig");
const kernel = @import("../../mlx/kernels.zig");
const rowqmv = @import("../../sdk/blocks/qmm/rowqmv.zig");
const metal = kc.metal;
const spec = kc.spec;
const Shape = spec.Shape;
const bf = mlx.mlx_dtype.bfloat16;
const state_size = 96 * 32 * 64;
const conv = 11264;
const packed_width = 14720;
const hidden = 3072;

const Op = enum { matvec, verify, sparse, relu2, update, plain, transition, finish, prepare, prepare_wide, decode, scan, scan_wide, capture };

fn launchFor(comptime op: Op) metal.Launch {
    const source = switch (op) {
        .plain => "#define PLAIN\n",
        .prepare => "constexpr uint TILE = 1;\n",
        .prepare_wide => "constexpr uint TILE = 16;\n",
        .decode => "constexpr uint ROWS = 4;\n",
        .scan => "constexpr uint ROWS = 1;\n",
        .capture => "#define CAPTURE\nconstexpr uint ROWS = 1;\n",
        .matvec => "constexpr int K = 3072, OP = 0;\n",
        else => "",
    } ++ kernel.source("plugins/dory2/kernels/" ++ switch (op) {
        .plain => "transition",
        .prepare_wide => "prepare",
        .capture => "scan",
        else => @tagName(op),
    } ++ ".metal");
    return .{
        .name = "dory2_" ++ @tagName(op),
        .inputs = switch (op) {
            .matvec, .verify => &.{ "x", "w", "scales", "biases", "side" },
            .sparse => &.{ "x", "w", "sb" },
            .relu2 => &.{"activation"},
            .update => &.{ "state", "candidate", "logits", "sigtab", "alpha", "exit_gate" },
            .plain => &.{ "residual", "update", "norm" },
            .transition => &.{ "residual", "update", "gate", "norm", "scale", "shift" },
            .finish => &.{ "result", "packed", "norm" },
            .prepare, .prepare_wide => &.{ "packed", "history", "weights", "sigtab", "dt", "log_a" },
            .decode => &.{ "packed", "history", "weights", "sigtab", "dt", "log_a", "prior" },
            .scan, .capture, .scan_wide => &.{ "vkq", "gates", "prior" },
        },
        .outputs = switch (op) {
            .matvec, .verify, .sparse => &.{"y"},
            .relu2, .finish => &.{"output_data"},
            .update => &.{"updated"},
            .plain, .transition => &.{ "next_residual", "conditioned" },
            .prepare, .prepare_wide => &.{ "vkq", "next_history", "gates" },
            .decode => &.{ "result", "updated", "next_history" },
            .capture => &.{ "result", "updated", "states" },
            .scan, .scan_wide => &.{ "result", "updated" },
        },
        .header = if (op == .matvec) rowqmv.HEADER else kernel.tg1024_header,
        .source = if (op == .matvec) source else source ++ kernel.tg1024_tail,
        .tg_bytes = switch (op) {
            .plain, .transition => 96,
            .decode => 720,
            .finish => 12,
            .sparse => 32 * 33 * 4,
            else => 0,
        },
        .m1 = if (op == .matvec) 64 else 1024,
        .m2 = if (op == .matvec) 64 else 1024,
    };
}
fn ci(x: usize) c_int {
    return @intCast(x);
}
fn b(x: f64) f64 {
    return spec.roundTo(.bf16, x);
}
fn stateCount(_: Shape) usize {
    return state_size;
}
fn decodeCount(_: Shape) usize {
    return hidden;
}
fn readouts(s: Shape) usize {
    return hidden * s.rows;
}
fn prepCount(s: Shape) usize {
    return conv * (3 + s.rows);
}
fn historyCount(_: Shape) usize {
    return conv * 3;
}
fn depth(s: Shape) usize {
    return s.k;
}
fn tokens(op: Op, s: Shape) usize {
    return switch (op) {
        .matvec, .sparse, .decode => 1,
        else => s.rows,
    };
}

const Sum = struct {
    acc: spec.Accum = .none,
    order: spec.Order = .sequential,
    fn of(s: Sum, t: []const f64) f64 {
        return if (s.acc == .none) kc.host.sum(t) else spec.sumIn(s.acc, s.order, t);
    }
};
const Case = struct {
    op: Op,
    rig: metal.Rig,
    launch: *const metal.Launch,
    shape: Shape = undefined,
    args: [7]mlx.mlx_array = undefined,
    v: [7][]f64 = @splat(&.{}),
    pub fn deinit(c: *Case) void {
        c.rig.deinit();
        for (c.v) |x| c.rig.a.free(x);
    }
    pub fn geometry(c: *const Case, s: Shape) ?metal.Geometry {
        const t = ci(tokens(c.op, s));
        var g = metal.Geometry{ .grid = .{ 3072, t, 1 }, .tg = .{ 256, 1, 1 } };
        switch (c.op) {
            .matvec, .verify, .sparse => {
                const tile: c_int = if (t <= 2) 2 else if (t <= 4) 4 else if (t <= 6) 6 else 8;
                g.grid = .{ 32 * @divTrunc(t + tile - 1, tile), ci(s.n), 1 };
                g.tg = .{ 32, if (c.op == .sparse) 32 else 2, 1 };
                if (c.op == .verify) {
                    g.int("K", s.k);
                    g.int("B", tile);
                    g.int("OP", 0);
                }
                g.out(&.{ 1, t, ci(s.n) }, bf);
            },
            .relu2 => g.out(&.{ 1, t, 12288 }, bf),
            .update => g.out(&.{ 1, t, hidden }, bf),
            .transition, .plain, .finish => {
                g.grid = .{ 768, t, 1 };
                g.tg = .{ if (c.op == .finish) 96 else 768, 1, 1 };
                g.out(&.{ 1, t, hidden }, bf);
                if (c.op != .finish) g.out(&.{ 1, t, hidden }, bf);
            },
            .prepare, .prepare_wide => {
                const wide = c.op == .prepare_wide;
                g.grid = .{ 2816, if (wide) @divTrunc(t + 15, 16) else t, 1 };
                g.tg = .{ if (wide) 32 else 128, 1, 1 };
                g.out(&.{ 1, t, conv }, bf);
                g.out(&.{ 1, 3, conv }, bf);
                g.out(&.{ 1, t, 384 }, .float32);
            },
            .decode, .scan, .capture, .scan_wide => {
                const wide = c.op == .decode or c.op == .scan_wide;
                g.grid = .{ 32, if (wide) 768 else 3072, 1 };
                g.tg = .{ 32, if (c.op == .decode) 8 else if (wide) 2 else 4, 1 };
                g.out(&.{ 1, t, hidden }, bf);
                g.out(&.{ 1, 96, 32, 64 }, .float32);
                if (c.op == .capture) g.out(&.{ t, 96, 32, 64 }, .float32);
                if (c.op == .decode) g.out(&.{ 1, 3, conv }, bf);
            },
        }
        return g;
    }
    fn values(c: *Case, i: usize, n: usize, r: std.Random) ![]f64 {
        c.rig.a.free(c.v[i]);
        c.v[i] = &.{};
        const x = try kc.host.ints(c.rig.a, r, n, -4, 4);
        for (x) |*y| y.* /= 8;
        c.v[i] = x;
        return x;
    }
    fn bind(c: *Case, i: usize, d: mlx.mlx_dtype, shape: []const c_int) !void {
        c.args[i] = try c.rig.input(d, shape, c.v[i]);
    }
    fn flat(c: *Case, i: usize) !void {
        try c.bind(i, bf, &.{ci(c.v[i].len)});
    }
    fn sigmoid(c: *Case, i: usize, r: std.Random) !void {
        const lut = try c.values(i, 65536, r);
        for (lut, 0..) |*x, j| x.* = b(1 / (1 + @exp(-@as(f64, spec.fromBf16(@intCast(j))))));
        try c.flat(i);
    }
    fn plant(x: []f64) void {
        const inf = std.math.inf(f64);
        x[0] = std.math.nan(f64);
        x[1] = inf;
        x[2] = -inf;
    }
    pub fn prepare(c: *Case, s: Shape, fill: spec.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        const t = tokens(c.op, s);
        const bad = fill == .nonfinite;
        switch (c.op) {
            .matvec, .verify, .sparse => {
                const sparse = c.op == .sparse;
                const x = try c.values(0, t * s.k, r);
                if (sparse) for (0..s.k / 16) |j| {
                    @memset(x[j * 16 ..][0..8], 0);
                };
                if (fill == .stress) for (x, 0..) |*y, j| {
                    y.* = if (j % 3 == 0) 128 else if (j % 3 == 1) -128 else 1;
                };
                try c.bind(0, bf, &.{ 1, ci(t), ci(s.k) });
                const w = try c.values(1, s.n * s.k / 4, r);
                for (w) |*u| u.* = @floatFromInt(r.int(u32) & 0x07070707);
                if (sparse) try c.flatWords() else try c.bind(1, .uint32, &.{ ci(s.n), ci(s.k / 4) });
                const m = try c.values(2, s.n * s.k / 64 * (if (sparse) @as(usize, 2) else 1), r);
                if (bad) plant(m);
                try c.flat(2);
                if (!sparse) {
                    _ = try c.values(3, m.len, r);
                    try c.flat(3);
                    c.args[4] = c.args[0];
                }
            },
            .plain, .transition, .update, .finish, .relu2 => {
                const x = try c.values(0, t * (if (c.op == .relu2) @as(usize, 12288) else hidden), r);
                if (bad) plant(x);
                try c.flat(0);
                for (1..c.launch.inputs.len) |i| {
                    if (c.op == .update and i == 3) {
                        try c.sigmoid(i, r);
                        continue;
                    }
                    const n = if (i == 1 and c.op == .finish) t * packed_width else if (i == 1 or (c.op == .update and i == 2)) t * hidden else hidden;
                    _ = try c.values(i, n, r);
                    try c.flat(i);
                }
            },
            .prepare, .prepare_wide, .decode => {
                const x = try c.values(0, t * packed_width, r);
                for (0..t) |j| @memset(x[j * packed_width + 14336 ..][0..96], 0);
                if (bad) plant(x);
                try c.bind(0, bf, &.{ 1, ci(t), packed_width });
                _ = try c.values(1, 3 * conv, r);
                try c.flat(1);
                _ = try c.values(2, 4 * conv, r);
                try c.flat(2);
                try c.sigmoid(3, r);
                for (4..6) |i| {
                    @memset(try c.values(i, 96, r), 0);
                    try c.flat(i);
                }
                if (c.op == .decode) {
                    _ = try c.values(6, state_size, r);
                    try c.bind(6, .float32, &.{ 1, 96, 32, 64 });
                }
            },
            .scan, .scan_wide, .capture => {
                const x = try c.values(0, t * conv, r);
                for (0..t) |j| for (x[j * conv + 9216 ..][0..2048]) |*y| {
                    y.* /= 8;
                };
                if (bad) plant(x);
                try c.bind(0, bf, &.{ 1, ci(t), conv });
                _ = try c.values(1, t * 384, r);
                try c.bind(1, .float32, &.{ 1, ci(t), 384 });
                _ = try c.values(2, state_size, r);
                try c.bind(2, .float32, &.{ 1, 96, 32, 64 });
            },
        }
        return true;
    }
    fn flatWords(c: *Case) !void {
        try c.bind(1, .uint32, &.{ci(c.v[1].len)});
    }
    pub fn run(c: *Case) !void {
        try c.rig.launch(c.launch, c.geometry(c.shape).?, c.args[0..c.launch.inputs.len]);
    }
    pub fn count(c: *const Case) usize {
        const g = c.geometry(c.shape).?;
        var n: usize = 0;
        for (g.outs[0..g.n_outs]) |o| {
            var m: usize = 1;
            for (o.shape[0..o.ndim]) |dim| m *= @intCast(dim);
            n += m;
        }
        return n;
    }
    pub fn reference(c: *const Case, out: []f64, mag: []f64) !void {
        @memset(mag, 0);
        try c.compute(.{}, out, mag);
    }
    pub fn simulate(c: *const Case, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try c.compute(.{ .acc = acc, .order = order }, out, null);
    }
    fn compute(c: *const Case, sum: Sum, out: []f64, mag: ?[]f64) !void {
        const v = c.v;
        const t = tokens(c.op, c.shape);
        switch (c.op) {
            .matvec, .sparse, .verify => {
                const k = c.shape.k;
                const n = c.shape.n;
                var terms: [12288]f64 = undefined;
                for (out, 0..) |*o, i| {
                    const row = i % n;
                    for (terms[0..k], 0..) |*term, j| {
                        const w = if (c.op == .sparse) j / 4 * 128 + row else (row * k + j) / 4;
                        const q = @as(u32, @intFromFloat(v[1][w])) >> @intCast((j % 4) * 8);
                        const m = if (c.op == .sparse) (j / 64 * 128 + row) * 2 else (row * k + j) / 64;
                        const bias = if (c.op == .sparse) v[2][m + 1] else v[3][m];
                        term.* = v[0][i / n * k + j] * (@as(f64, @floatFromInt(q & 255)) * v[2][m] + bias);
                    }
                    o.* = sum.of(terms[0..k]);
                    if (mag) |m| m[i] = kc.host.sumAbs(terms[0..k]);
                }
            },
            .relu2 => for (out, v[0]) |*o, x| {
                o.* = if (x > 0) x * x else 0;
            },
            .update => for (out, 0..) |*o, i| {
                const state = v[0][i];
                const gate = b(v[3][spec.toBf16(@floatCast(v[2][i]))] * v[4][i % hidden]);
                const next = b(state + b(gate * b(v[1][i] - state)));
                o.* = state + b(v[5][i % hidden] * b(next - state));
            },
            .plain, .transition, .finish => {
                const width: usize = if (c.op == .finish) 384 else hidden;
                var terms: [hidden]f64 = undefined;
                var vals: [hidden]f64 = undefined;
                for (0..t * hidden / width) |j| {
                    for (terms[0..width], 0..) |*term, l| {
                        const i = j * width + l;
                        if (c.op == .finish) {
                            const z = v[1][i / hidden * packed_width + conv + i % hidden];
                            vals[l] = v[0][i] * z / (1 + @exp(-z));
                        } else {
                            vals[l] = b(v[0][i] + if (c.op == .plain) v[1][i] else b(v[2][l] * v[1][i]));
                            out[i] = vals[l];
                        }
                        term.* = vals[l] * vals[l];
                    }
                    const inv = 1 / @sqrt(sum.of(terms[0..width]) / @as(f64, @floatFromInt(width)) + 1e-5);
                    for (vals[0..width], 0..) |x, l| {
                        const i = j * width + l;
                        if (c.op == .finish) out[i] = x * inv * v[2][i % hidden] else {
                            const z = b(b(x * inv) * v[if (c.op == .plain) @as(usize, 2) else 3][l]);
                            out[t * hidden + i] = if (c.op == .plain) z else b(z * v[4][l]) + v[5][l];
                        }
                    }
                }
            },
            .prepare, .prepare_wide => c.convolve(sum, out[0 .. t * conv], out[t * conv ..][0 .. 3 * conv], out[(t + 3) * conv ..]),
            .decode => {
                var input: [conv]f64 = undefined;
                var gates: [384]f64 = undefined;
                c.convolve(sum, &input, out[hidden + state_size ..], &gates);
                c.scan(sum, &input, &gates, v[6], out, mag);
            },
            .scan, .scan_wide, .capture => c.scan(sum, v[0], v[1], v[2], out, mag),
        }
    }
    fn convolve(c: *const Case, sum: Sum, y: []f64, hist: []f64, gates: []f64) void {
        const v = c.v;
        const n = y.len / conv;
        for (hist, 0..) |*x, i| {
            const r = n + i / conv;
            x.* = if (r < 3) v[1][r * conv + i % conv] else v[0][(r - 3) * packed_width + i % conv];
        }
        for (0..n) |r| {
            for (0..conv) |j| {
                var terms: [4]f64 = undefined;
                for (&terms, 0..) |*term, l| {
                    const x = if (r + l < 3) v[1][(r + l) * conv + j] else v[0][(r + l - 3) * packed_width + j];
                    term.* = x * v[2][j * 4 + l];
                }
                const u = b(sum.of(&terms));
                y[r * conv + j] = b(u * v[3][spec.toBf16(@floatCast(u))]);
            }
            for (144..176) |group| {
                const q = y[r * conv + group * 64 ..][0..64];
                var squares: [64]f64 = undefined;
                for (q, &squares) |x, *z| z.* = x * x;
                const norm = @sqrt(sum.of(&squares) / 64 + 1e-6 / 64.0);
                for (q) |*x| x.* = b(x.* / norm) / (if (group < 168) @as(f64, 8) else 64);
            }
            for (0..96) |h| {
                const x = v[0][r * packed_width + 14336 + h] + v[4][h];
                gates[r * 384 + h] = @exp(-@exp(v[5][h]) * @log(1 + @exp(x)));
                for (0..3) |j| gates[r * 384 + 96 + j * 96 + h] = v[3][spec.toBf16(@floatCast(v[0][r * packed_width + 14432 + j * 96 + h]))];
            }
        }
    }
    fn scan(c: *const Case, sum: Sum, input: []const f64, gates: []const f64, prior: []const f64, out: []f64, mag: ?[]f64) void {
        const n = input.len / conv;
        const state = out[n * hidden ..][0..state_size];
        @memcpy(state, prior);
        var terms: [64]f64 = undefined;
        for (0..n) |r| {
            const x = input[r * conv ..];
            const g = gates[r * 384 ..];
            for (0..hidden) |i| {
                const h = i / 32;
                const lane = h / 12 * 64;
                const row = state[i * 64 ..][0..64];
                for (row) |*z| z.* *= g[h];
                for (0..3) |j| {
                    const key = x[9216 + j * 512 + lane ..][0..64];
                    for (row, key, &terms) |a, k, *m| m.* = a * k;
                    const delta = (x[j * hidden + i] - sum.of(&terms)) * g[96 + j * 96 + h];
                    for (row, key) |*a, k| a.* += delta * k;
                }
                for (row, x[10752 + lane ..][0..64], &terms) |a, q, *m| m.* = a * q;
                out[r * hidden + i] = sum.of(&terms);
                if (mag) |m| m[r * hidden + i] = kc.host.sumAbs(&terms);
            }
            if (c.op == .capture) @memcpy(out[n * hidden + (r + 1) * state_size ..][0..state_size], state);
        }
        if (mag) |m| for (m[n * hidden ..], out[n * hidden ..], 0..) |*a, y, i| {
            a.* = @abs(y) + @abs(prior[i % state_size]) + 1;
        };
    }
};

pub fn register(set: *kc.Set) !void {
    inline for (comptime std.meta.tags(Op)) |op| {
        const l = comptime &launchFor(op);
        const k = switch (op) {
            .sparse => 12288,
            .matvec, .verify, .plain, .transition => 3072,
            .finish => 384,
            .scan, .scan_wide, .capture, .decode => 64 * 4,
            .prepare, .prepare_wide => 64,
            else => 1,
        };
        const n = switch (op) {
            .sparse => 128,
            .matvec, .verify => 32,
            else => hidden,
        };
        const shape = Shape{ .n = n, .k = k, .rows = switch (op) {
            .matvec, .sparse, .decode => 1,
            .prepare_wide => 17,
            .verify => 7,
            else => 2,
        } };
        const outs: []const spec.Part = switch (op) {
            .decode => &.{ .{ .elem = .bf16, .count = decodeCount }, .{ .elem = .f32, .count = stateCount }, .{ .elem = .bf16, .count = historyCount } },
            .scan, .scan_wide, .capture => &.{ .{ .elem = .bf16, .count = readouts }, .{ .elem = .f32, .count = stateCount } },
            .prepare, .prepare_wide => &.{ .{ .elem = .bf16, .count = prepCount }, .{ .elem = .f32, .count = stateCount } },
            else => &.{},
        };
        try set.add(Case, .{ .rig = metal.Rig.init(set.a), .launch = l, .op = op }, .{
            .name = l.name,
            .accum = if (k == 1) .none else .f32,
            .depth = depth,
            .out = .bf16,
            .outs = outs,
            .ops = if (k == 1) 0 else 8,
            .served = comptime &.{shape},
            .sums = switch (op) {
                .scan, .scan_wide, .capture, .decode => .{ .exact = false, .f16 = 1, .bf16 = 1 },
                else => .{ .exact = false, .f16 = 0, .bf16 = 0, .why = "BF16 intermediate rounding can mask a reduced-precision sum" },
            },
        }, null);
    }
}

test "dory2: the registered residual and FiLM launch matches the serving wrapper" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const ops = @import("../../mlx/ops.zig");
    const Kernels = @import("kernels.zig").Kernels;
    const l = comptime launchFor(.transition);
    var c = Case{ .op = .transition, .rig = metal.Rig.init(std.testing.allocator), .launch = &l };
    defer c.deinit();
    try std.testing.expect(try c.prepare(.{ .rows = 2, .n = hidden, .k = hidden }, .random, 7));
    try c.run();
    var g = ops.Graph.init(std.testing.allocator, c.rig.stream());
    defer g.deinit();
    var kernels: Kernels = .{};
    defer kernels.deinit();
    try kernels.init(g.s);
    const pair = try kernels.advance(&g, try g.reshape(c.args[0], &.{ 1, 2, hidden }), c.args[1], c.args[2], c.args[3], c.args[4], c.args[5]);
    try ops.evalMany(&.{ pair.residual, pair.conditioned });
    try std.testing.expectEqualSlices(u8, try metal.bytes(c.rig.output(0)), try metal.bytes(pair.residual));
    try std.testing.expectEqualSlices(u8, try metal.bytes(c.rig.output(1)), try metal.bytes(pair.conditioned));
}
