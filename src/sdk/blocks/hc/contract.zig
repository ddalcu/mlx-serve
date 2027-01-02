//! The hc area's kernel contract (Qwen3.8-Flash-Next's hyper-connections, hc 4 x 2560, low rank 320):
//! the prefill norm (bit-equal to x + out * inj -> rms_norm -> weight) and mix (bit-equal to sigmoid -> multiply ->
//! mean, summed in bf16 as that mean is), and the two-launch decode read: the norm + down launch (`nd`) and the
//! up + mix launch (`u2` per row, `u2v` vectorized for 8-bit). The decode launches meet the float64 bound with a
//! forward-error allowance (`host.Val`): they round the norm, SiLU, sigmoid and mix to bf16 after fast-math rsqrt and
//! exp. `nd` writes bf16 and f32 outputs, so it registers once per dtype. Served on every Apple GPU (M1 and up),
//! but the prefill up + mix (NAX only): bit-equal to MLX's quantized up projection then the prefill mix.
//! CUDA twins (`hc_cuda*.cu`, `hc_prefill_cuda*.cu`): no rig yet, not registered.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const kc = @import("../../testing/kernel_contract/root.zig");
const hp = @import("hc_prefill.zig");
const hd2 = @import("hc_decode2.zig");

const spec = kc.spec;
const metal = kc.metal;
const host = kc.host;
const Val = host.Val;
const Shape = spec.Shape;
const U = host.U;

/// Flash Next's hyper-connection geometry.
const HC = 4;
const HID = 2560;
const K = HC * HID;
const R = 320;
const EPS: f32 = 1e-6;

/// Threadgroup bytes: `partial[32]`, `inv` and `ipart[32 * HC]` (f32).
const norm_launch: metal.Launch = .{
    .name = "msv_hc_prefill_norm",
    .inputs = &.{ "x", "w", "eps", "wo", "wi", "iw" },
    .outputs = &.{ "normed", "stream", "raw" },
    .source = hp.norm_source,
    .header = @import("../../../mlx/kernels.zig").tg1024_header,
    .tg_bytes = 132 + 4 * 32 * HC,
    .m1 = 1024,
    .m2 = 1024,
};

const mix_launch: metal.Launch = .{
    .name = "msv_hc_prefill_mix",
    .inputs = &.{ "up", "normed", "sigtab", "rows" },
    .outputs = &.{"out"},
    .source = kernelSource("kernels/hc/hc_prefill_mix.metal"),
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

/// Threadgroup bytes: the weight tile `Ws[64 * 72]` and `half01[64 * 16]` (bf16). NAX only.
const upmix_launch: metal.Launch = .{
    .name = "msv_hc_prefill_upmix",
    .inputs = &.{ "act", "w", "scales", "biases", "xn", "sigtab" },
    .outputs = &.{"mixed"},
    .source = kernelSource("kernels/hc/hc_prefill_upmix.metal"),
    .header = kernelSource("kernels/hc/hc_prefill_nax_header.metal"),
    .tg_bytes = 2 * 64 * 72 + 2 * 64 * 16,
    .m1 = 1024,
    .m2 = 1024,
    .offline = false,
    .min_gen = 17,
};

/// Threadgroup bytes: `xs[H]` (bf16), `npart[8]`, `tgi[8 * HC]` (f32).
fn ndLaunch(comptime m: u32) metal.Launch {
    return .{
        .name = "mlxserve_hc_read_nd",
        .inputs = &.{ "x_in", "nw", "iw", "eps", "wo_in", "wi_in", "dw_q", "dw_s", "dw_b" },
        .outputs = &.{ "xn_out", "parts_out", "xs_out" },
        .source = hd2.ND_SOURCE,
        .header = hd2.PACK8_HEADER,
        .tg_bytes = 2 * HID + 4 * 8 + 4 * 8 * HC,
        .m1 = m,
        .m2 = m,
    };
}

/// Threadgroup bytes: `acts[R]` (bf16).
fn u2Launch(comptime m: u32) metal.Launch {
    return .{
        .name = "mlxserve_hc_read_u2",
        .inputs = &.{ "xn_in", "parts_in", "uw_q", "uw_s", "uw_b" },
        .outputs = &.{ "mixed_out", "inj_out" },
        .source = hd2.U2_SOURCE,
        .header = hd2.PACK8_HEADER,
        .tg_bytes = 2 * R,
        .m1 = m,
        .m2 = m,
    };
}

/// Threadgroup bytes: `act_tg[ROWS * R]` (f32) at 16 rows.
fn u2vLaunch(comptime m: u32) metal.Launch {
    return .{
        .name = "mlxserve_hc_read_u2v",
        .inputs = &.{ "xn_in", "parts_in", "uw_q", "uw_s", "uw_b" },
        .outputs = &.{ "mixed_out", "inj_out" },
        .source = hd2.U2V_SOURCE,
        .header = hd2.PACK8_HEADER,
        .tg_bytes = 4 * 16 * R,
        .m1 = m,
        .m2 = m,
    };
}

// ── prefill norm ──

/// Which outputs a prefill norm registration reads: the normed and written streams, or the inject projection.
const NormPart = enum { streams, inject };

/// A shape's rows are the streams, `n` the tokens (one batch row), `k` the hidden width: the gates' small shapes
/// vary the streams (the kernels take 1..8), since the wrappers take more than 16 tokens.
const PrefillNorm = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    wr: bool,
    part: NormPart,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    x: []f64 = &.{},
    w: []f64 = &.{},
    wo: []f64 = &.{},
    wi: []f64 = &.{},
    iw: []f64 = &.{},
    args: [6]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, wr: bool, part: NormPart) PrefillNorm {
        return .{ .rig = metal.Rig.init(a), .launch = &norm_launch, .wr = wr, .part = part, .arena = .init(a) };
    }

    pub fn deinit(self: *PrefillNorm) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const PrefillNorm, shape: Shape) ?metal.Geometry {
        const s: c_int = @intCast(shape.n);
        const hc: c_int = @intCast(shape.rows);
        const h: c_int = @intCast(shape.k);
        if (shape.n <= 16 or shape.k % 128 != 0 or shape.k > 4096) return null;
        var g = metal.Geometry{ .grid = .{ s * @divTrunc(h, 4), 1, 1 }, .tg = .{ @divTrunc(h, 4), 1, 1 } };
        g.out(&.{ 1, s, hc, h }, .bfloat16);
        if (self.wr) g.out(&.{ 1, s, hc * h }, .bfloat16) else g.out(&.{ 1, 1, 1 }, .bfloat16);
        g.out(&.{ 1, s, hc }, .bfloat16);
        g.unread = if (self.part == .inject) 0b011 else if (self.wr) 0b100 else 0b110;
        g.dtype("T", .bfloat16);
        g.int("H", h);
        g.int("HC", hc);
        g.int("WR", @intFromBool(self.wr));
        return g;
    }

    pub fn prepare(self: *PrefillNorm, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const s = shape.n;
        const width = shape.rows * shape.k;
        self.x = try host.uniform(a, rng, s * width, -3, 3, .bfloat16);
        self.w = try host.uniform(a, rng, width, 0.5, 1.5, .bfloat16);
        self.wo = try host.uniform(a, rng, s * shape.k, -2, 2, .bfloat16);
        self.wi = try host.uniform(a, rng, s * shape.rows, 0, 2, .bfloat16);
        self.iw = try host.uniform(a, rng, width * shape.rows, -0.05, 0.05, .bfloat16);
        switch (fill) {
            .random => {},
            .nonfinite => host.plant(self.x, s * shape.rows, shape.k),
            .stress => if (self.part == .inject) {
                // A token's row of all +8 or all -8 norms to +-1 exactly, so normed = +-w. The second half of the
                // columns mirrors the first with the inject weight negated, but for one more in column 0: each sum is
                // +-w[0], exact in fp32, after partial sums near 2^15 that fp16 and bf16 cannot hold.
                const half = width / 2;
                for (0..s) |t| {
                    const v: f64 = if (rng.boolean()) 8 else -8;
                    @memset(self.x[t * width ..][0..width], v);
                }
                for (self.w[0..half], self.w[half..]) |*lo, *hi| {
                    lo.* = @floatFromInt(rng.intRangeAtMost(i32, 1, 4));
                    hi.* = lo.*;
                }
                for (self.iw[0 .. half * shape.rows], self.iw[half * shape.rows ..], 0..) |*lo, *hi, i| {
                    lo.* = @floatFromInt(rng.intRangeAtMost(i32, 1, 4));
                    hi.* = -lo.* - @as(f64, if (i < shape.rows) 1 else 0);
                }
                @memset(self.wo, 0);
            } else {
                for (self.x) |*v| v.* = @floatFromInt(rng.intRangeAtMost(i32, -64, 64));
                @memset(self.w, 1);
                @memset(self.wo, 0);
            },
        }
        const rig = &self.rig;
        rig.reset();
        const S: c_int = @intCast(s);
        const x = try rig.input(.bfloat16, &.{ 1, S, @intCast(width) }, self.x);
        self.args = .{
            x,
            try rig.input(.bfloat16, &.{ @intCast(shape.rows), @intCast(shape.k) }, self.w),
            try rig.scalar(EPS),
            if (self.wr) try rig.input(.bfloat16, &.{ 1, S, 1, @intCast(shape.k) }, self.wo) else x,
            if (self.wr) try rig.input(.bfloat16, &.{ 1, S, @intCast(shape.rows), 1 }, self.wi) else x,
            try rig.input(.bfloat16, &.{ @intCast(width), @intCast(shape.rows) }, self.iw),
        };
        return true;
    }

    pub fn run(self: *PrefillNorm) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const PrefillNorm) usize {
        if (self.part == .inject) return self.shape.n * self.shape.rows;
        const n = self.shape.n * self.shape.rows * self.shape.k;
        return if (self.wr) 2 * n else n;
    }

    /// The stream after the pending write (exact chain values), row `row` (token * streams + stream).
    fn streamAt(self: *const PrefillNorm, row: usize, i: usize) f64 {
        const h = self.shape.k;
        const x = self.x[row * h + i];
        if (!self.wr) return x;
        const token = row / self.shape.rows;
        const delta = host.rt(.bfloat16, self.wo[token * h + i] * self.wi[row]);
        return host.rt(.bfloat16, x + delta);
    }

    fn outputsIn(self: *const PrefillNorm, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        if (self.part == .inject) return self.injectIn(want, mag, acc, order);
        const h = self.shape.k;
        const rows = self.shape.n * self.shape.rows;
        const v = try self.rig.a.alloc(f64, h);
        defer self.rig.a.free(v);
        const sq = try self.rig.a.alloc(f64, h);
        defer self.rig.a.free(sq);
        for (0..rows) |row| {
            for (v, sq, 0..) |*o, *q, i| {
                o.* = self.streamAt(row, i);
                q.* = o.* * o.*;
            }
            const ss = if (acc) |ac| spec.sumIn(ac, order, sq) else host.sum(sq);
            const inv = 1 / @sqrt(ss / @as(f64, @floatFromInt(h)) + EPS);
            const stream_idx = row % self.shape.rows;
            for (want[row * h ..][0..h], v, 0..) |*o, x, i| o.* = x * inv * self.w[stream_idx * h + i];
            if (self.wr) @memcpy(want[rows * h + row * h ..][0..h], v);
        }
        if (mag) |m| for (m, want) |*o, y| {
            o.* = @abs(y) / 2;
        };
    }

    /// raw[token, j] = sum over the token's streams of bf16 normed * iw[col, j]; the normed values carry the norm's
    /// rounding error (`Val`), the sum its own: four values per stream per thread, the simdgroup and partials trees.
    fn injectIn(self: *const PrefillNorm, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const h = self.shape.k;
        const hc = self.shape.rows;
        const a = self.rig.a;
        const xn = try a.alloc(Val, hc * h);
        defer a.free(xn);
        const v = try a.alloc(f64, h);
        defer a.free(v);
        const sq = try a.alloc(f64, h);
        defer a.free(sq);
        const terms = try a.alloc(f64, hc * h);
        defer a.free(terms);
        const ss_depth: f64 = @floatFromInt(prefillDepth(self.shape));
        const depth: f64 = @floatFromInt(4 * hc + 5 + 5);
        for (0..self.shape.n) |token| {
            for (0..hc) |st| {
                const row = token * hc + st;
                for (v, sq, 0..) |*o, *q, i| {
                    o.* = self.streamAt(row, i);
                    q.* = o.* * o.*;
                }
                const ss = if (acc) |ac| spec.sumIn(ac, order, sq) else host.sum(sq);
                const inv = 1 / @sqrt(ss / @as(f64, @floatFromInt(h)) + EPS);
                // The sum's rounding (halved by the square root), the mean, + eps, precise rsqrt, the product.
                const rel = spec.gamma(ss_depth, U) / 2 + 4 * U;
                for (xn[st * h ..][0..h], v, 0..) |*o, x, i| {
                    const inner = host.round(.bfloat16, .{ .v = x * inv, .e = @abs(x * inv) * rel });
                    const w = self.w[st * h + i];
                    o.* = host.round(.bfloat16, .{ .v = inner.v * w, .e = @abs(w) * inner.e });
                }
            }
            for (0..hc) |j| {
                var e: f64 = 0;
                var m: f64 = 0;
                for (terms, xn, 0..) |*t, x, col| {
                    const iw = self.iw[col * hc + j];
                    t.* = x.v * iw;
                    e += @abs(iw) * x.e;
                    m += @abs(t.*);
                }
                const at = token * hc + j;
                want[at] = if (acc) |ac| spec.sumIn(ac, order, terms) else host.sum(terms);
                if (mag) |mm| mm[at] = host.allowance(e + spec.gamma(depth, U) * m);
            }
        }
    }

    pub fn reference(self: *const PrefillNorm, want: []f64, mag: []f64) !void {
        try self.outputsIn(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const PrefillNorm, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.outputsIn(out, null, acc, order);
    }

    /// The chain: the pending write (bf16 multiply, add), rms_norm with unit weight, the weight multiply.
    pub fn replaced(self: *PrefillNorm) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const S: c_int = @intCast(self.shape.n);
        const hc: c_int = @intCast(self.shape.rows);
        const h: c_int = @intCast(self.shape.k);
        const x4 = try g.reshape(self.args[0], &.{ 1, S, hc, h });
        const stream = if (self.wr) try g.add(x4, try g.mul(self.args[3], self.args[4])) else x4;
        const normed = try g.mul(try g.rmsNorm(stream, try g.ones(&.{h}, .bfloat16), EPS), self.args[1]);
        return if (self.wr) self.rig.bytesOf(&.{ normed, stream }) else self.rig.bytesOf(&.{normed});
    }

    fn wrapper(self: *PrefillNorm) ![]const u8 {
        const x = self.args;
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const n = (try hp.norm(self.rig.stream(), x[0], x[1], x[5], x[2], 1, @intCast(self.shape.n), if (self.wr) .{ .out = x[3], .inj = x[4] } else null)) orelse return error.Declined;
        defer n.deinit();
        if (self.part == .inject) return self.rig.bytesOf(&.{n.raw_inject});
        return if (self.wr) self.rig.bytesOf(&.{ n.normalized, n.stream }) else self.rig.bytesOf(&.{n.normalized});
    }
};

// ── prefill mix ──

const PrefillMix = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    up: []f64 = &.{},
    normed: []f64 = &.{},
    tab: []f64 = &.{},
    args: [4]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator) PrefillMix {
        return .{ .rig = metal.Rig.init(a), .launch = &mix_launch, .arena = .init(a) };
    }

    pub fn deinit(self: *PrefillMix) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const PrefillMix, shape: Shape) ?metal.Geometry {
        if (shape.n <= 16 or shape.k % 128 != 0 or shape.k > 4096) return null;
        var g = metal.Geometry{ .grid = .{ @intCast(shape.n * shape.k), 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ 1, @intCast(shape.n), @intCast(shape.k) }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("HC", shape.rows);
        g.int("H", shape.k);
        return g;
    }

    pub fn prepare(self: *PrefillMix, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n = shape.n * shape.rows * shape.k;
        self.up = try host.uniform(a, rng, n, -6, 6, .bfloat16);
        self.normed = try host.uniform(a, rng, n, -3, 3, .bfloat16);
        if (fill == .nonfinite) {
            host.plant(self.normed, shape.n * shape.rows, shape.k);
            host.plant(self.up, 4, shape.k);
        }
        const rig = &self.rig;
        rig.reset();
        // The table is the wrapper's: MLX's sigmoid at every bf16 bit pattern.
        self.tab = try host.read(a, try hp.sigmoidTable(rig.stream()), rig.stream());
        const S: c_int = @intCast(shape.n);
        const sh: []const c_int = &.{ 1, S, @intCast(shape.rows), @intCast(shape.k) };
        self.args = .{
            try rig.input(.bfloat16, sh, self.up),
            try rig.input(.bfloat16, sh, self.normed),
            try rig.input(.bfloat16, &.{65536}, self.tab),
            try host.intScalar(rig, S),
        };
        return true;
    }

    pub fn run(self: *PrefillMix) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const PrefillMix) usize {
        return self.shape.n * self.shape.k;
    }

    /// The streams' sigmoid-gated values summed in bf16 in stream order, times bf16(1 / HC): the chain's own
    /// roundings, so float64 holds the device's bits until the last.
    pub fn reference(self: *const PrefillMix, want: []f64, mag: []f64) !void {
        const hc = self.shape.rows;
        const h = self.shape.k;
        for (0..self.shape.n) |row| for (0..h) |col| {
            var value: f64 = 0;
            var m: f64 = 0;
            for (0..hc) |s| {
                const off = (row * hc + s) * h + col;
                const sig = self.tab[spec.toBf16(@floatCast(self.up[off]))];
                const product = host.rt(.bfloat16, sig * self.normed[off]);
                value = if (s == 0) product else host.rt(.bfloat16, product + value);
                m += @abs(product);
            }
            want[row * h + col] = value * host.rt(.bfloat16, 1.0 / @as(f64, @floatFromInt(hc)));
            mag[row * h + col] = m;
        };
    }

    pub fn replaced(self: *PrefillMix) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const prod = try g.mul(try g.sigmoid(self.args[0]), self.args[1]);
        return self.rig.bytesOf(&.{try g.mean(prod, 2, false)});
    }

    fn wrapper(self: *PrefillMix) ![]const u8 {
        const out = (try hp.mix(self.rig.stream(), self.args[0], self.args[1], 1, @intCast(self.shape.n))) orelse return error.Declined;
        defer _ = mlx.mlx_array_free(out);
        return self.rig.bytesOf(&.{out});
    }
};

// ── prefill up + mix (NAX) ──

/// The up projection with the mix in its epilogue: a shape is `{ tokens, hidden, low rank }`. The kernel serves any
/// token count; the wrapper takes it where MLX's own up projection runs unsplit (`plainQmmNax`), the served shapes.
const PrefillUpMix = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    bits: u32,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    act: []f64 = &.{},
    xn: []f64 = &.{},
    tab: []f64 = &.{},
    uw: host.Quant = undefined,
    /// The weights as the kernel stages them: f32 `scale * q + bias` rounded to bf16.
    wb: []f64 = &.{},
    args: [6]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, bits: u32) PrefillUpMix {
        return .{ .rig = metal.Rig.init(a), .launch = &upmix_launch, .bits = bits, .arena = .init(a) };
    }

    pub fn deinit(self: *PrefillUpMix) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const PrefillUpMix, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n % 16 != 0 or shape.k % 64 != 0) return null;
        const m: c_int = @intCast(shape.rows);
        const h: c_int = @intCast(shape.n);
        var g = metal.Geometry{ .grid = .{ 128 * @divExact(h, 16), @divTrunc(m + 63, 64), 1 }, .tg = .{ 128, 1, 1 } };
        g.out(&.{ 1, m, h }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("BITS", self.bits);
        g.int("R", shape.k);
        g.int("H", shape.n);
        return g;
    }

    pub fn prepare(self: *PrefillUpMix, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n = shape.rows;
        const r = shape.k;
        const width = HC * shape.n;
        self.act = try host.uniform(a, rng, n * r, -2, 2, .bfloat16);
        self.xn = try host.uniform(a, rng, n * width, -3, 3, .bfloat16);
        self.uw = try host.quantize(a, rng, width, r, self.bits, 64, .bfloat16);
        switch (fill) {
            .random => {},
            .nonfinite => {
                host.plant(self.act, n, r);
                host.plant(self.xn, n, width);
            },
            .stress => {
                // Gate 4: as the decode up's stress, each up dot is exactly -1 in fp32 (integers 100..200 against
                // mirrored integer weights past fp16's and bf16's integers), then every later stage is the device's.
                for (0..n) |t| for (0..r / 2) |k| {
                    const v: f64 = @floatFromInt(rng.intRangeAtMost(i32, 100, 200));
                    self.act[t * r + k] = v;
                    self.act[t * r + k + r / 2] = v + @as(f64, if (k == 0) 1 else 0);
                };
                for (self.xn) |*v| v.* = @floatFromInt(rng.intRangeAtMost(i32, -8, 8));
                try integerWeights(a, rng, &self.uw, width, r, self.bits, 64, true);
            },
        }
        self.wb = try a.alloc(f64, self.uw.w.len);
        for (self.wb, self.uw.w) |*o, w| o.* = host.rt(.bfloat16, host.rt(.float32, w));
        const rig = &self.rig;
        rig.reset();
        self.tab = try host.read(a, try hp.sigmoidTable(rig.stream()), rig.stream());
        const wr: c_int = @intCast(width);
        self.args = .{
            try rig.input(.bfloat16, &.{ @intCast(n), @intCast(r) }, self.act),
            try rig.input(.uint32, &.{ wr, @intCast(r * self.bits / 32) }, self.uw.words),
            try rig.input(.bfloat16, &.{ wr, @intCast(r / 64) }, self.uw.scales),
            try rig.input(.bfloat16, &.{ wr, @intCast(r / 64) }, self.uw.biases),
            try rig.input(.bfloat16, &.{ 1, @intCast(n), HC, @intCast(shape.n) }, self.xn),
            try rig.input(.bfloat16, &.{65536}, self.tab),
        };
        return true;
    }

    pub fn run(self: *PrefillUpMix) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const PrefillUpMix) usize {
        return self.shape.rows * self.shape.n;
    }

    /// The table's sigmoid of `u` rounded to bf16, and how far it can move while the device's `u` stays within `u.e`.
    fn sig(self: *const PrefillUpMix, u: Val) Val {
        const at = struct {
            fn f(tab: []const f64, x: f64) f64 {
                return tab[spec.toBf16(@floatCast(x))];
            }
        }.f;
        const v = at(self.tab, u.v);
        if (u.e == 0 or !std.math.isFinite(u.v)) return .{ .v = v };
        return .{ .v = v, .e = @max(@abs(at(self.tab, u.v + u.e) - v), @abs(at(self.tab, u.v - u.e) - v)) };
    }

    /// Each up dot in fp32 (MLX's tile loop, 16-deep MMA slices) rounded to bf16, the table's sigmoid, the bf16
    /// product, the streams summed in bf16 in stream order, times 1 / 4.
    fn outputsIn(self: *const PrefillUpMix, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const a = self.rig.a;
        const h = self.shape.n;
        const r = self.shape.k;
        const terms = try a.alloc(f64, r);
        defer a.free(terms);
        for (0..self.shape.rows) |t| {
            const x = self.act[t * r ..][0..r];
            for (0..h) |j| {
                var value = Val.exact(0);
                for (0..HC) |s| {
                    const w = self.wb[(s * h + j) * r ..][0..r];
                    var dot: f64 = undefined;
                    var m: f64 = undefined;
                    if (acc) |ac| {
                        for (terms, x, w) |*o, xv, wv| o.* = xv * wv;
                        dot = spec.sumIn(ac, order, terms);
                        m = host.sumAbs(terms);
                    } else {
                        const d = host.dot(x, w);
                        dot = d[0];
                        m = d[1];
                    }
                    const u = host.round(.bfloat16, .{ .v = dot, .e = spec.gamma(@floatFromInt(r), U) * m });
                    const g = self.sig(u);
                    const xv = self.xn[(t * HC + s) * h + j];
                    const p = host.round(.bfloat16, .{ .v = g.v * xv, .e = @abs(xv) * g.e });
                    value = if (s == 0) p else host.round(.bfloat16, .{ .v = p.v + value.v, .e = p.e + value.e });
                }
                want[t * h + j] = value.v * 0.25;
                if (mag) |mg| mg[t * h + j] = host.allowance(0.25 * value.e);
            }
        }
    }

    pub fn reference(self: *const PrefillUpMix, want: []f64, mag: []f64) !void {
        try self.outputsIn(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const PrefillUpMix, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.outputsIn(out, null, acc, order);
    }

    pub fn replaced(self: *PrefillUpMix) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const x = self.args;
        const up = try g.qmm(x[0], x[1], x[2], x[3], 64, @intCast(self.bits));
        const out = (try hp.mix(self.rig.stream(), up, x[4], 1, @intCast(self.shape.rows))) orelse return error.Declined;
        defer _ = mlx.mlx_array_free(out);
        return self.rig.bytesOf(&.{out});
    }

    fn wrapper(self: *PrefillUpMix) ![]const u8 {
        const x = self.args;
        const out = (try hp.upMix(self.rig.stream(), x[0], x[1], x[2], x[3], x[4], self.bits, 64, 1, @intCast(self.shape.rows))) orelse return error.Declined;
        defer _ = mlx.mlx_array_free(out);
        return self.rig.bytesOf(&.{out});
    }
};

// ── decode: norm + down ──

/// Which outputs an `nd` registration reads: the normed and written streams (bf16), or the down/inject partials (f32).
const NdPart = enum { streams, partials };

const Cfg = struct {
    bits: u32,
    gs: usize = 64,
    inj: bool = true,
    wr: bool = true,
    split: bool = false,

    const Dims = struct { h: usize, k: usize, r: usize };

    fn dims(c: Cfg) Dims {
        return if (c.split) .{ .h = SplitDown.h, .k = SplitDown.k, .r = SplitDown.rank } else .{ .h = HID, .k = K, .r = R };
    }
};

/// Flash Next runs down in this launch. The split path only normalizes and injects.
const Nd = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    cfg: Cfg,
    part: NdPart,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    x: []f64 = &.{},
    nw: []f64 = &.{},
    iw: []f64 = &.{},
    wo: []f64 = &.{},
    wi: []f64 = &.{},
    dw: host.Quant = undefined,
    args: [9]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, launch: *const metal.Launch, cfg: Cfg, part: NdPart) Nd {
        return .{ .rig = metal.Rig.init(a), .launch = launch, .cfg = cfg, .part = part, .arena = .init(a) };
    }

    pub fn deinit(self: *Nd) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const Nd, shape: Shape) ?metal.Geometry {
        return self.geometryWith(shape, !self.cfg.split and @import("../../../mlx/device.zig").naxAvailable());
    }

    fn geometryWith(self: *const Nd, shape: Shape, loop_rows: bool) ?metal.Geometry {
        const dim = self.cfg.dims();
        const rank = if (self.cfg.split) 0 else dim.r;
        const c = self.cfg;
        const rows: c_int = @intCast(shape.rows);
        if (shape.rows < 1 or shape.rows > 16) return null;
        if (c.split and (shape.k != dim.k or shape.n != dim.r or shape.rows != SplitDown.rows)) return null;
        const inj: c_int = @intFromBool(c.inj);
        const width: c_int = @intCast(dim.k);
        const nr: c_int = @intCast(rank);
        const groups = @divExact(nr, 8) + inj;
        var g = metal.Geometry{ .grid = if (c.split) hd2.splitNormGrid(rows, HC) else .{ 256, groups * HC, if (loop_rows) 1 else rows }, .tg = .{ 256, 1, 1 } };
        g.out(&.{rows * width}, .bfloat16);
        g.out(&.{rows * HC * (nr + HC)}, .float32);
        g.out(&.{if (c.wr) rows * width else 1}, .bfloat16);
        g.unread = if (self.part == .partials) 0b101 else if (c.wr) 0b010 else 0b110;
        g.dtype("T", .bfloat16);
        g.int("HC", HC);
        g.int("H", dim.h);
        if (c.split) {
            g.int("WR", @intFromBool(c.wr));
            return g;
        }
        g.int("R", rank);
        g.int("GS", c.gs);
        g.int("BITS", c.bits);
        g.int("INJ", inj);
        g.int("WR", @intFromBool(c.wr));
        g.int("RPS", 1);
        g.int("ROWS_TG", 8);
        g.int("ROWS", if (loop_rows) rows else 1);
        return g;
    }

    pub fn prepare(self: *Nd, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        const dim = self.cfg.dims();
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const c = self.cfg;
        const rows = shape.rows;
        self.x = try host.uniform(a, rng, rows * dim.k, -4, 4, .bfloat16);
        self.nw = try host.uniform(a, rng, dim.k, 0.5, 1.5, .bfloat16);
        self.iw = try host.uniform(a, rng, dim.k * HC, -0.05, 0.05, .bfloat16);
        self.wo = try host.uniform(a, rng, rows * dim.h, -1, 1, .bfloat16);
        self.wi = try host.uniform(a, rng, rows * HC, 0.5, 1.5, .bfloat16);
        self.dw = try host.quantize(a, rng, dim.r, dim.k, c.bits, c.gs, .bfloat16);
        switch (fill) {
            .random => {},
            .nonfinite => host.plant(self.x, rows * HC, dim.h),
            .stress => {
                // Gate 4: rows of +-8 norm to +-1 exactly (fast rsqrt's ulps cannot move a bf16 rounding there), unit
                // weights times small integers; the partials sum integer products past fp16's integers.
                for (self.x) |*v| v.* = if (rng.boolean()) 8 else -8;
                for (self.nw) |*v| v.* = @floatFromInt(rng.intRangeAtMost(i32, 1, 4));
                for (self.iw) |*v| v.* = @floatFromInt(rng.intRangeAtMost(i32, -4, 4));
                @memset(self.wo, 0);
                try integerWeights(a, rng, &self.dw, dim.r, dim.k, c.bits, c.gs, false);
            },
        }
        const rig = &self.rig;
        rig.reset();
        const rws: c_int = @intCast(rows);
        const words: c_int = @intCast(dim.k * c.bits / 32);
        const dense = c.bits == 16;
        const nw = try rig.input(.bfloat16, &.{ HC, @intCast(dim.h) }, self.nw);
        self.args = .{
            try rig.input(.bfloat16, if (c.split) &.{ rws, 1, @intCast(dim.k) } else &.{ 1, rws, @intCast(dim.k) }, self.x),
            nw,
            if (c.inj) try rig.input(.bfloat16, &.{ @intCast(dim.k), HC }, self.iw) else nw,
            try rig.input(.float32, &.{1}, &[_]f64{EPS}),
            if (c.wr) try rig.input(.bfloat16, &.{ 1, rws, @intCast(dim.h) }, self.wo) else nw,
            if (c.wr) try rig.input(.bfloat16, &.{ 1, rws, HC, 1 }, self.wi) else nw,
            try rig.input(.uint32, &.{ @intCast(dim.r), words }, self.dw.words),
            if (dense) nw else try rig.input(.bfloat16, &.{ @intCast(dim.r), @intCast(dim.k / c.gs) }, self.dw.scales),
            if (dense) nw else try rig.input(.bfloat16, &.{ @intCast(dim.r), @intCast(dim.k / c.gs) }, self.dw.biases),
        };
        return true;
    }

    pub fn run(self: *Nd) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, self.args[0..self.launch.inputs.len]);
    }

    pub fn count(self: *const Nd) usize {
        const dim = self.cfg.dims();
        const rank = if (self.cfg.split) 0 else dim.r;
        const rows = self.shape.rows;
        return switch (self.part) {
            .streams => if (self.cfg.wr) 2 * rows * dim.k else rows * dim.k,
            .partials => rows * HC * (rank + HC),
        };
    }

    fn outputsIn(self: *const Nd, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const dim = self.cfg.dims();
        const rank = if (self.cfg.split) 0 else dim.r;
        const c = self.cfg;
        const a = self.rig.a;
        const xv = try a.alloc(f64, dim.h);
        defer a.free(xv);
        const sq = try a.alloc(f64, dim.h);
        defer a.free(sq);
        const xn = try a.alloc(Val, dim.h);
        defer a.free(xn);
        const terms = try a.alloc(f64, dim.h);
        defer a.free(terms);
        const per = dim.h / 256;
        const ss_depth: f64 = @floatFromInt(per + 5 + 8);
        for (0..self.shape.rows) |row| for (0..HC) |s| {
            const base = s * dim.h;
            for (xv, sq, 0..) |*o, *q, i| {
                const x = self.x[row * dim.k + base + i];
                o.* = if (c.wr) host.rt(.bfloat16, x + host.rt(.bfloat16, self.wo[row * dim.h + i] * self.wi[row * HC + s])) else x;
                q.* = o.* * o.*;
            }
            const ss = if (acc) |ac| spec.sumIn(ac, order, sq) else host.sum(sq);
            const rsh = 1 / @sqrt(ss / @as(f64, @floatFromInt(dim.h)) + EPS);
            // The sum's rounding (halved by the square root), the mean, + eps, fast rsqrt (2 ulps), the product.
            const rel = spec.gamma(ss_depth, U) / 2 + 3 * U + 2 * 0x1p-23;
            for (xn, xv, 0..) |*o, v, i| {
                const inner = host.round(.bfloat16, .{ .v = v * rsh, .e = @abs(v * rsh) * rel });
                const w = self.nw[base + i];
                o.* = host.round(.bfloat16, .{ .v = inner.v * w, .e = @abs(w) * inner.e });
                if (self.part == .streams) {
                    const at = row * dim.k + base + i;
                    want[at] = inner.v * w;
                    if (mag) |m| m[at] = host.allowance(@abs(w) * inner.e);
                    if (c.wr) {
                        want[self.shape.rows * dim.k + at] = v;
                        if (mag) |m| m[self.shape.rows * dim.k + at] = 0;
                    }
                }
            }
            if (self.part == .streams) continue;
            const pp = (row * HC + s) * (rank + HC);
            // A down row's slice: 16-value dots, the scale/bias combine, the lane's slots, the simdgroup sum.
            const down_depth: f64 = @floatFromInt(16 + 2 + (dim.h / 16 + 31) / 32 + 5);
            for (0..rank) |n| {
                var e: f64 = 0;
                var m: f64 = 0;
                for (terms, xn, 0..) |*t, x, i| {
                    const w = self.dw.w[n * dim.k + base + i];
                    t.* = x.v * w;
                    e += @abs(w) * x.e;
                    m += @abs(t.*) + @abs(x.v * self.biasAt(n, base + i));
                }
                want[pp + n] = if (acc) |ac| spec.sumIn(ac, order, terms) else host.sum(terms);
                if (mag) |mm| mm[pp + n] = host.allowance(e + spec.gamma(down_depth, U) * m);
            }
            for (0..HC) |col| {
                var e: f64 = 0;
                var m: f64 = 0;
                for (terms, xn, 0..) |*t, x, i| {
                    const w = if (c.inj) self.iw[(base + i) * HC + col] else 0;
                    t.* = x.v * w;
                    e += @abs(w) * x.e;
                    m += @abs(t.*);
                }
                want[pp + rank + col] = if (acc) |ac| spec.sumIn(ac, order, terms) else host.sum(terms);
                if (mag) |mm| mm[pp + rank + col] = host.allowance(e + spec.gamma(ss_depth, U) * m);
            }
        };
    }

    fn biasAt(self: *const Nd, n: usize, k: usize) f64 {
        const dim = self.cfg.dims();
        return if (self.cfg.bits == 16) 0 else self.dw.biases[n * (dim.k / self.cfg.gs) + k / self.cfg.gs];
    }

    pub fn reference(self: *const Nd, want: []f64, mag: []f64) !void {
        try self.outputsIn(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const Nd, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.outputsIn(out, null, acc, order);
    }
};

/// Four token rows share each 8-bit weight, with an inject tail copied per stream.
const SplitDown = struct {
    const h = 2048;
    const k = HC * h;
    const rank = 256;
    const rows = 8;
    const shape = Shape{ .rows = rows, .n = rank, .k = k };
    const kernel = metal.Launch{
        .name = "mlxserve_hc_read_down",
        .inputs = &.{ "xn", "inj_in", "dw_q", "dw_s", "dw_b" },
        .outputs = &.{"parts_out"},
        .source = hd2.DOWN_SOURCE,
        .header = hd2.PACK8_HEADER,
        .tg_bytes = 0,
        .offline = false,
        .min_gen = 16,
    };

    rig: metal.Rig,
    launch: *const metal.Launch = &kernel,
    arena: std.heap.ArenaAllocator,
    x: []f64 = &.{},
    inj: []f64 = &.{},
    dw: host.Quant = undefined,
    args: [5]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator) SplitDown {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a) };
    }

    pub fn deinit(self: *SplitDown) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(_: *const SplitDown, sh: Shape) ?metal.Geometry {
        if (sh.rows != rows or sh.n != rank or sh.k != k) return null;
        var g = metal.Geometry{ .grid = .{ 32 * rank * HC, 1, rows / 4 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{rows * HC * (rank + HC)}, .float32);
        g.dtype("T", .bfloat16);
        g.int("HC", HC);
        g.int("H", h);
        g.int("R", rank);
        g.int("GS", 64);
        return g;
    }

    pub fn prepare(self: *SplitDown, sh: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(sh) == null) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.x = try host.uniform(a, rng, rows * k, -4, 4, .bfloat16);
        self.inj = try host.uniform(a, rng, rows * HC * HC, -1, 1, .float32);
        self.dw = try host.quantize(a, rng, rank, k, 8, 64, .bfloat16);
        switch (fill) {
            .random => {},
            .nonfinite => host.plant(self.x, rows * HC, h),
            .stress => {
                for (self.x) |*v| v.* = if (rng.boolean()) 1 else -1;
                try integerWeights(a, rng, &self.dw, rank, k, 8, 64, false);
            },
        }
        self.args = .{
            try self.rig.input(.bfloat16, &.{rows * k}, self.x),
            try self.rig.input(.float32, &.{rows * HC * HC}, self.inj),
            try self.rig.input(.uint32, &.{ rank, k / 4 }, self.dw.words),
            try self.rig.input(.bfloat16, &.{ rank, k / 64 }, self.dw.scales),
            try self.rig.input(.bfloat16, &.{ rank, k / 64 }, self.dw.biases),
        };
        return true;
    }

    pub fn run(self: *SplitDown) !void {
        try self.rig.launch(self.launch, self.geometry(shape).?, &self.args);
    }

    pub fn count(_: *const SplitDown) usize {
        return rows * HC * (rank + HC);
    }

    fn outputsIn(self: *const SplitDown, out: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) void {
        var terms: [h]f64 = undefined;
        for (0..rows * HC) |stream| {
            const base = (stream % HC) * h;
            const pp = stream * (rank + HC);
            for (0..rank) |n| {
                var m: f64 = 0;
                for (&terms, 0..) |*t, i| {
                    const x = self.x[stream * h + i];
                    const at = n * k + base + i;
                    // The scaled dot and the bias sum carry infinities independently.
                    const bias = self.dw.biases[at / 64];
                    const scaled = x * (self.dw.w[at] - bias);
                    t.* = scaled + x * bias;
                    m += @abs(scaled) + @abs(x * bias);
                }
                out[pp + n] = if (acc) |ac| spec.sumIn(ac, order, &terms) else host.sum(&terms);
                if (mag) |mm| mm[pp + n] = host.allowance(spec.gamma(16 + 2 + h / 512 + 5, U) * m);
            }
            @memcpy(out[pp + rank ..][0..HC], self.inj[stream * HC ..][0..HC]);
            if (mag) |mm| @memset(mm[pp + rank ..][0..HC], 0);
        }
    }

    pub fn reference(self: *const SplitDown, want: []f64, mag: []f64) !void {
        self.outputsIn(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const SplitDown, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        self.outputsIn(out, null, acc, order);
    }
};

/// Integer weights for gate 4: scale 1, bias minus half the code range, so a value is code - mid; with `mirror`, the
/// first half of each row is positive (its partial sums grow past fp16's integers), the second negates it, and the
/// first value is 1.
fn integerWeights(a: std.mem.Allocator, rng: std.Random, q: *host.Quant, rows: usize, cols: usize, bits: u32, gs: usize, mirror: bool) !void {
    if (bits == 16) {
        const per_row = cols / 2;
        @memset(q.words, 0);
        for (0..rows) |r| for (0..cols) |c| {
            const half = cols / 2;
            const v: f64 = if (mirror and c == 0) 1 else if (mirror and c >= half) -q.w[r * cols + c - half] else @floatFromInt(rng.intRangeAtMost(i32, if (mirror) 1 else -64, 64));
            q.w[r * cols + c] = v;
            host.setCode(q.words[r * per_row ..][0..per_row], c, 16, spec.toBf16(@floatCast(v)));
        };
        return;
    }
    const mid: u32 = @as(u32, 1) << @intCast(bits - 1);
    @memset(q.scales, 1);
    @memset(q.biases, -@as(f64, @floatFromInt(mid)));
    const codes = try a.alloc(u32, rows * cols);
    defer a.free(codes);
    for (0..rows) |r| for (0..cols) |c| {
        const half = cols / 2;
        codes[r * cols + c] = if (mirror and c == 0) mid + 1 else if (mirror and c >= half) 2 * mid - codes[r * cols + c - half] else rng.intRangeAtMost(u32, if (mirror) mid + 1 else 1, 2 * mid - 1);
    };
    host.dequant(q, rows, cols, bits, gs, codes);
}

// ── decode: up + mix ──

const Up = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    cfg: Cfg,
    vec: bool,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    xn: []f64 = &.{},
    parts: []f64 = &.{},
    uw: host.Quant = undefined,
    args: [5]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, launch: *const metal.Launch, cfg: Cfg, vec: bool) Up {
        return .{ .rig = metal.Rig.init(a), .launch = launch, .cfg = cfg, .vec = vec, .arena = .init(a) };
    }

    pub fn deinit(self: *Up) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const Up, shape: Shape) ?metal.Geometry {
        const dim = self.cfg.dims();
        const hidden: c_int = @intCast(dim.h);
        const c = self.cfg;
        const rows: c_int = @intCast(shape.rows);
        if (shape.rows < 1 or shape.rows > 16) return null;
        if (c.split and (shape.k != dim.k or shape.n != dim.r or shape.rows != SplitDown.rows)) return null;
        var g: metal.Geometry = if (self.vec)
            .{ .grid = .{ 32 * hd2.UPV_SGS * @divExact(hidden, 2 * hd2.UPV_SGS), 1, 1 }, .tg = .{ 32 * hd2.UPV_SGS, 1, 1 } }
        else
            .{ .grid = .{ 32 * 16, @divExact(hidden, 16), rows }, .tg = .{ 32 * 16, 1, 1 } };
        g.out(&.{rows * hidden}, .bfloat16);
        g.out(&.{rows * HC}, .bfloat16);
        if (!c.inj) g.unread = 0b10;
        g.dtype("T", .bfloat16);
        g.int("HC", HC);
        g.int("H", dim.h);
        g.int("R", dim.r);
        g.int("GS", c.gs);
        g.int("BITS", c.bits);
        g.int("INJ", @intFromBool(c.inj));
        if (self.vec) {
            g.int("ROWS", rows);
            g.int("SGS", hd2.UPV_SGS);
        } else g.int("COLS", 16);
        return g;
    }

    pub fn prepare(self: *Up, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        const dim = self.cfg.dims();
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const c = self.cfg;
        const rows = shape.rows;
        const pr = dim.r + HC;
        self.xn = try host.uniform(a, rng, rows * dim.k, -2, 2, .bfloat16);
        self.parts = try host.uniform(a, rng, rows * HC * pr, -1.5, 1.5, .float32);
        self.uw = try host.quantize(a, rng, dim.k, dim.r, c.bits, c.gs, .bfloat16);
        switch (fill) {
            .random => {},
            .nonfinite => {
                host.plant(self.parts, rows * HC, pr);
                host.plant(self.xn, rows * HC, dim.h);
            },
            .stress => {
                // Gate 4: activations are integers in 100..200 (SiLU is the identity there), the same in both halves of a
                // row but the first, which is one more in the second half, against mirrored integer weights whose
                // first is 1: each up dot is exactly -1 in fp32 (sigmoid 0.27, far from a bf16 rounding point) after
                // partial sums past fp16's and bf16's integers; the mix of integer streams is then exact.
                @memset(self.parts, 0);
                for (0..rows) |r| for (0..dim.r / 2) |k| {
                    const v: f64 = @floatFromInt(rng.intRangeAtMost(i32, 100, 200));
                    self.parts[r * HC * pr + k] = v;
                    self.parts[r * HC * pr + k + dim.r / 2] = v + @as(f64, if (k == 0) 1 else 0);
                };
                for (self.xn) |*v| v.* = @floatFromInt(rng.intRangeAtMost(i32, -8, 8));
                try integerWeights(a, rng, &self.uw, dim.k, dim.r, c.bits, c.gs, true);
            },
        }
        const rig = &self.rig;
        rig.reset();
        const dense = c.bits == 16;
        const xn = try rig.input(.bfloat16, &.{@intCast(rows * dim.k)}, self.xn);
        self.args = .{
            xn,
            try rig.input(.float32, &.{@intCast(rows * HC * pr)}, self.parts),
            try rig.input(.uint32, &.{ @intCast(dim.k), @intCast(dim.r * c.bits / 32) }, self.uw.words),
            if (dense) xn else try rig.input(.bfloat16, &.{ @intCast(dim.k), @intCast(dim.r / c.gs) }, self.uw.scales),
            if (dense) xn else try rig.input(.bfloat16, &.{ @intCast(dim.k), @intCast(dim.r / c.gs) }, self.uw.biases),
        };
        return true;
    }

    pub fn run(self: *Up) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const Up) usize {
        const dim = self.cfg.dims();
        return self.shape.rows * (dim.h + if (self.cfg.inj) @as(usize, HC) else 0);
    }

    fn outputsIn(self: *const Up, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const dim = self.cfg.dims();
        const a = self.rig.a;
        const pr = dim.r + HC;
        const act = try a.alloc(Val, dim.r);
        defer a.free(act);
        const terms = try a.alloc(f64, dim.r);
        defer a.free(terms);
        var four: [HC]f64 = undefined;
        // u2: four interleaved chains per lane, their pairwise sum, the simdgroup tree; u2v: a lane's quarter of the
        // row in order, then two shuffles.
        const up_depth: f64 = if (self.vec) @floatFromInt(dim.r / 4 + 2) else @floatFromInt((dim.r / (32 / self.cfg.bits) + 31) / 32 * 8 + 2 + 5);
        const inv_hc = host.rt(.bfloat16, 1.0 / @as(f64, HC));
        const rows = self.shape.rows;
        for (0..rows) |row| {
            const p = self.parts[row * HC * pr ..][0 .. HC * pr];
            for (act, 0..) |*o, k| {
                for (&four, 0..) |*t, s| t.* = p[s * pr + k];
                o.* = activation(four, acc, order, true);
            }
            if (self.cfg.inj) for (0..HC) |cc| {
                for (&four, 0..) |*t, s| t.* = p[s * pr + dim.r + cc];
                const sig = activation(four, acc, order, false);
                const at = rows * dim.h + row * HC + cc;
                want[at] = 2 * sig.v;
                if (mag) |m| m[at] = host.allowance(2 * sig.e);
            };
            for (0..dim.h) |j| {
                var sum = Val.exact(0);
                var parts_m: [HC]f64 = undefined;
                for (0..HC) |h| {
                    const wrow = h * dim.h + j;
                    var e: f64 = 0;
                    var m: f64 = 0;
                    for (terms, act, 0..) |*t, x, k| {
                        const w = self.uw.w[wrow * dim.r + k];
                        t.* = x.v * w;
                        e += @abs(w) * x.e;
                        m += @abs(t.*);
                    }
                    const dot = if (acc) |ac| spec.sumIn(ac, order, terms) else host.sum(terms);
                    const u = host.round(.bfloat16, .{ .v = dot, .e = e + spec.gamma(up_depth, U) * m });
                    const sgv = host.round(.bfloat16, host.sigmoid(u));
                    const xn = self.xn[row * dim.k + wrow];
                    const mix = host.round(.bfloat16, .{ .v = sgv.v * xn, .e = @abs(xn) * sgv.e });
                    parts_m[h] = mix.v;
                    sum.e += mix.e + spec.gamma(HC, U) * @abs(mix.v);
                }
                sum.v = if (acc) |ac| spec.sumIn(ac, order, &parts_m) else host.sum(&parts_m);
                const y = host.round(.bfloat16, sum);
                want[row * dim.h + j] = y.v * inv_hc;
                if (mag) |m| m[row * dim.h + j] = host.allowance(inv_hc * y.e);
            }
        }
    }

    pub fn reference(self: *const Up, want: []f64, mag: []f64) !void {
        try self.outputsIn(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const Up, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.outputsIn(out, null, acc, order);
    }
};

/// v = T(sum of the streams' partials), then silu (T(v * T(sigmoid(v)))) or the sigmoid alone.
fn activation(p: [HC]f64, acc: ?spec.Accum, order: spec.Order, silu: bool) Val {
    var m: f64 = 0;
    for (p) |x| m += @abs(x);
    const sum = if (acc) |ac| spec.sumIn(ac, order, &p) else host.sum(&p);
    const v = host.round(.bfloat16, .{ .v = sum, .e = spec.gamma(HC, U) * m });
    const sig = host.round(.bfloat16, host.sigmoid(v));
    if (!silu) return sig;
    return host.round(.bfloat16, .{ .v = v.v * sig.v, .e = @abs(sig.v) * v.e + @abs(v.v) * sig.e });
}

/// The streams' partials: four per thread sequentially, the simdgroup tree, the partials' tree.
fn prefillDepth(_: Shape) usize {
    return 4 + 5 + 5;
}

fn mixDepth(shape: Shape) usize {
    return shape.rows;
}

const prefill_shapes: []const Shape = &.{ .{ .rows = HC, .n = 17, .k = HID }, .{ .rows = HC, .n = 64, .k = HID } };
const upmix_shapes: []const Shape = &.{.{ .rows = 65, .n = 2048, .k = 256 }};
const decode_rows: []const Shape = &.{ .{ .rows = 1, .n = R, .k = K }, .{ .rows = 4, .n = R, .k = K }, .{ .rows = 16, .n = R, .k = K } };
const decode_one: []const Shape = &.{.{ .rows = 1, .n = R, .k = K }};

fn prefillNormSpec(comptime name: []const u8, wr: bool) spec.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = prefillDepth,
        // The mean, + eps, precise rsqrt, the product with the row, the weight product.
        .ops = 5,
        .mids = 1,
        .out = .bf16,
        .replaces = if (wr) "multiply -> add -> rms_norm -> multiply" else "rms_norm -> multiply",
        .served = prefill_shapes,
        .sums = .{ .f16 = 32, .bf16 = 0, .why = "positive squares: a bf16 sum stays near the output's rounding" },
    };
}

fn decodeSpec(comptime name: []const u8, out: spec.Elem, served: []const Shape, sums: spec.Sums) spec.Spec {
    return .{
        .name = name,
        .accum = .f32,
        // The reference carries every rounding as its allowance (`host.allowance`).
        .depth = host.depthOne,
        .out = out,
        .served = served,
        .sums = sums,
    };
}

/// The norm's output: its sum of squares sits behind the rsqrt, where bf16 accumulation stays near the rounding.
const norm_sums: spec.Sums = .{ .f16 = 100, .bf16 = 0, .why = "the squares' sum reaches the output through rsqrt" };

// M1/M2 records (`offline.zig`): nd 512 where conclusive (the 8-bit write + inject build is not); u2v 576 at 16
// rows, the other row counts inconclusive; u2 inconclusive at every shape, so its record stays 1024.
const nd8 = ndLaunch(512);
const nd4 = ndLaunch(512);
const nd16 = ndLaunch(512);
const up4 = u2Launch(1024);
const up16 = u2Launch(1024);
const upv8 = u2vLaunch(576);

const split_cfg = Cfg{ .bits = 8, .split = true };
const split_nd = metal.Launch{
    .name = "mlxserve_hc_read_norm",
    .inputs = nd8.inputs[0..6],
    .outputs = nd8.outputs,
    .source = hd2.NORM_SOURCE,
    .header = hd2.PACK8_HEADER,
    .tg_bytes = 4 * 8 * (1 + HC),
    .offline = false,
    .min_gen = 16,
};
const split_up = blk: {
    var l = upv8;
    l.tg_bytes = 4 * SplitDown.rows * SplitDown.rank;
    l.offline = false;
    l.min_gen = 16;
    break :blk l;
};

fn splitSpec(comptime name: []const u8, out: spec.Elem, sums: spec.Sums) spec.Spec {
    var sp = decodeSpec(name, out, &.{SplitDown.shape}, sums);
    sp.g16s = true;
    return sp;
}

fn registerSplitDown(set: *kc.Set) !void {
    try set.add(Nd, .init(set.a, &split_nd, split_cfg, .streams), splitSpec("hc_read_nd split norm", .bf16, norm_sums), null);
    try set.add(Nd, .init(set.a, &split_nd, split_cfg, .partials), splitSpec("hc_read_nd split inject", .f32, .{}), null);
    try set.add(Up, .init(set.a, &split_up, split_cfg, true), splitSpec("hc_read_u2v split down", .bf16, .{ .f16 = 100, .bf16 = 100 }), null);
    try set.add(SplitDown, .init(set.a), splitSpec("hc_read_down 8-bit shared rows", .f32, .{}), null);
}

pub fn register(set: *kc.Set) !void {
    const a = set.a;
    try set.add(PrefillNorm, .init(a, false, .streams), prefillNormSpec("hc_prefill_norm bf16", false), null);
    try set.add(PrefillNorm, .init(a, true, .streams), prefillNormSpec("hc_prefill_norm bf16 (pending write)", true), null);
    try set.add(PrefillNorm, .init(a, true, .inject), .{
        .name = "hc_prefill_norm bf16 (inject projection)",
        .accum = .f32,
        // The reference carries the norm's rounding and the sums' as its allowance (`host.allowance`).
        .depth = host.depthOne,
        .out = .bf16,
        .served = prefill_shapes,
    }, null);
    try set.add(PrefillMix, .init(a), .{
        .name = "hc_prefill_mix bf16",
        // MLX's mean over the bf16 streams accumulates in bf16; the kernel reproduces it.
        .accum = .bf16,
        .depth = mixDepth,
        .out = .bf16,
        .replaces = "sigmoid -> multiply -> mean",
        .served = prefill_shapes,
    }, null);
    // Qwen4's hidden 2048 and low rank 256, at the fewest tokens the wrapper takes; one registration per width.
    inline for (.{ 4, 5, 6, 8 }) |bits| {
        var up_mix = decodeSpec(std.fmt.comptimePrint("hc_prefill_upmix {d}-bit g64 (NAX)", .{bits}), .bf16, upmix_shapes, .{});
        up_mix.replaces = "quantized_matmul -> hc_prefill_mix";
        up_mix.nax = true;
        try set.add(PrefillUpMix, .init(a, bits), up_mix, null);
    }
    const exact: spec.Sums = .{};
    try registerSplitDown(set);
    try set.add(Nd, .init(a, &nd8, .{ .bits = 8 }, .streams), decodeSpec("hc_read_nd 8-bit (normed + written streams)", .bf16, decode_rows, norm_sums), null);
    try set.add(Nd, .init(a, &nd8, .{ .bits = 8 }, .partials), decodeSpec("hc_read_nd 8-bit (down + inject partials)", .f32, decode_rows, exact), null);
    try set.add(Nd, .init(a, &nd8, .{ .bits = 8, .wr = false }, .streams), decodeSpec("hc_read_nd 8-bit (no pending write)", .bf16, decode_one, norm_sums), null);
    try set.add(Nd, .init(a, &nd8, .{ .bits = 8, .inj = false }, .streams), decodeSpec("hc_read_nd 8-bit (no inject)", .bf16, decode_one, norm_sums), null);
    try set.add(Nd, .init(a, &nd4, .{ .bits = 4 }, .partials), decodeSpec("hc_read_nd 4-bit (down + inject partials)", .f32, decode_rows, exact), null);
    try set.add(Nd, .init(a, &nd16, .{ .bits = 16 }, .partials), decodeSpec("hc_read_nd bf16 weights (down + inject partials)", .f32, decode_one, exact), null);
    const up_sums: spec.Sums = .{ .f16 = 100, .bf16 = 100 };
    try set.add(Up, .init(a, &upv8, .{ .bits = 8 }, true), decodeSpec("hc_read_u2v 8-bit", .bf16, decode_rows, up_sums), null);
    try set.add(Up, .init(a, &up4, .{ .bits = 4 }, false), decodeSpec("hc_read_u2 4-bit", .bf16, decode_rows, up_sums), null);
    try set.add(Up, .init(a, &up16, .{ .bits = 16, .inj = false }, false), decodeSpec("hc_read_u2 bf16 weights (no inject)", .bf16, decode_one, up_sums), null);
}

// ── tests ──

/// Chain all the declared launches with the same intermediates as the shipped read.
fn decodeDrift(a: std.mem.Allocator, nd: *Nd, up: *Up, rows: usize) !void {
    const c = nd.cfg;
    const shape = if (c.split) SplitDown.shape else Shape{ .rows = rows, .n = R, .k = K };
    try std.testing.expect(try nd.prepare(shape, .random, 11));
    var geo = nd.geometry(nd.shape).?;
    geo.unread = 0;
    try nd.rig.launch(nd.launch, geo, nd.args[0..nd.launch.inputs.len]);
    try std.testing.expect(try up.prepare(shape, .random, 12));
    up.args[0] = nd.rig.output(0);
    up.args[1] = nd.rig.output(1);
    var down = SplitDown.init(a);
    defer down.deinit();
    if (c.split) {
        down.args = .{ up.args[0], up.args[1], nd.args[6], nd.args[7], nd.args[8] };
        try down.run();
        up.args[1] = down.rig.output(0);
    }
    try up.run();
    const ours = try a.dupe(u8, up.rig.outputBytes());
    defer a.free(ours);
    const x = nd.args;
    const u = up.args;
    const dense = c.bits == 16;
    const none = mlx.mlx_array{ .ctx = null };
    const out = (try hd2.read(nd.rig.stream(), x[0], x[1], x[6], if (dense) none else x[7], if (dense) none else x[8], u[2], if (dense) none else u[3], if (dense) none else u[4], if (c.inj) x[2] else none, x[3], @intCast(rows), HC, @intCast(c.dims().h), c.bits, @intCast(c.gs), if (c.wr) .{ .out = x[4], .inj = x[5] } else null)) orelse return error.Declined;
    defer for ([_]mlx.mlx_array{ out.mixed, out.inj, out.stream }) |o| if (o.ctx != null) {
        _ = mlx.mlx_array_free(o);
    };
    const theirs = if (c.inj) try up.rig.bytesOf(&.{ out.mixed, out.inj }) else try up.rig.bytesOf(&.{out.mixed});
    try std.testing.expectEqualSlices(u8, theirs, ours);
}

test "kernel contract hc: each declared launch is the shipped wrapper's, byte for byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    for ([_]bool{ false, true }, [_]NormPart{ .streams, .inject }) |wr, part| {
        var n = PrefillNorm.init(a, wr, part);
        defer n.deinit();
        try std.testing.expect(try n.prepare(prefill_shapes[0], .random, 3));
        try n.run();
        const ours = try a.dupe(u8, n.rig.outputBytes());
        defer a.free(ours);
        try std.testing.expectEqualSlices(u8, try n.wrapper(), ours);
    }
    {
        var m = PrefillMix.init(a);
        defer m.deinit();
        try std.testing.expect(try m.prepare(prefill_shapes[0], .random, 4));
        try m.run();
        const ours = try a.dupe(u8, m.rig.outputBytes());
        defer a.free(ours);
        try std.testing.expectEqualSlices(u8, try m.wrapper(), ours);
    }
    if (@import("../../../mlx/device.zig").naxAvailable()) {
        var m = PrefillUpMix.init(a, 8);
        defer m.deinit();
        try std.testing.expect(try m.prepare(upmix_shapes[0], .random, 5));
        try m.run();
        const ours = try a.dupe(u8, m.rig.outputBytes());
        defer a.free(ours);
        try std.testing.expectEqualSlices(u8, try m.wrapper(), ours);
    }
    // The down weights the wrapper reads are the nd test's; the up launch binds them through `u`'s slots.
    inline for (.{ .{ Cfg{ .bits = 8 }, &nd8, &upv8, true, 4 }, .{ Cfg{ .bits = 4 }, &nd4, &up4, false, 3 }, .{ Cfg{ .bits = 16, .inj = false }, &nd16, &up16, false, 1 } }) |case| {
        var nd = Nd.init(a, case[1], case[0], .streams);
        defer nd.deinit();
        var up = Up.init(a, case[2], case[0], case[3]);
        defer up.deinit();
        try decodeDrift(a, &nd, &up, case[4]);
    }
}

test "kernel contract hc: hc_decode2_nd multi-row outputs match row-by-row single-row launches bit for bit" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const Case = struct { cfg: Cfg, launch: *const metal.Launch, rows: usize };
    inline for (.{
        Case{ .cfg = .{ .bits = 8, .wr = false }, .launch = &nd8, .rows = 3 },
        Case{ .cfg = .{ .bits = 8, .wr = true }, .launch = &nd8, .rows = 8 },
        Case{ .cfg = .{ .bits = 4, .wr = false }, .launch = &nd4, .rows = 4 },
    }) |case| {
        for ([_]NdPart{ .streams, .partials }) |part| {
            var nd = Nd.init(a, case.launch, case.cfg, part);
            defer nd.deinit();
            try std.testing.expect(try nd.prepare(.{ .rows = case.rows, .n = R, .k = K }, .random, 17));
            // Exercise the in-threadgroup row loop (`grid.z = 1, ROWS = case.rows`) on every GPU,
            // including non-NAX hardware, and verify bit-equality against `ROWS = 1` row by row.
            const geo_multi = nd.geometryWith(.{ .rows = case.rows, .n = R, .k = K }, true).?;
            try nd.rig.launch(case.launch, geo_multi, &nd.args);
            const multi = try a.dupe(u8, nd.rig.outputBytes());
            defer a.free(multi);

            // Neighboring threadgroups read the same weights for different tokens.
            var adjacent = nd.geometryWith(.{ .rows = case.rows, .n = R, .k = K }, false).?;
            adjacent.grid = .{ 256 * case.rows, adjacent.grid[1], 1 };
            try nd.rig.launch(case.launch, adjacent, &nd.args);
            try std.testing.expectEqualSlices(u8, multi, nd.rig.outputBytes());

            // Re-run each row independently with ROWS = 1 using the exact same weights.
            const geo1 = nd.geometry(.{ .rows = 1, .n = R, .k = K }).?;
            const row_elems: usize = switch (part) {
                .streams => K,
                .partials => HC * (R + HC),
            };
            const elem_bytes: usize = switch (part) {
                .streams => 2, // bfloat16
                .partials => 4, // float32
            };
            const row_bytes = row_elems * elem_bytes;
            for (0..case.rows) |r| {
                var rig1 = metal.Rig.init(a);
                defer rig1.deinit();
                var args1 = nd.args;
                args1[0] = try rig1.input(.bfloat16, &.{ 1, 1, K }, nd.x[r * K .. (r + 1) * K]);
                if (case.cfg.wr) {
                    args1[4] = try rig1.input(.bfloat16, &.{ 1, 1, HID }, nd.wo[r * HID .. (r + 1) * HID]);
                    args1[5] = try rig1.input(.bfloat16, &.{ 1, 1, HC, 1 }, nd.wi[r * HC .. (r + 1) * HC]);
                }
                try rig1.launch(case.launch, geo1, &args1);
                const single = rig1.outputBytes();
                if (part == .streams and case.cfg.wr) {
                    // outputBytes() concatenates [xn_out (rows*K), xs_out (rows*K)].
                    const multi_xn = multi[r * row_bytes .. (r + 1) * row_bytes];
                    const multi_xs = multi[(case.rows + r) * row_bytes .. (case.rows + r + 1) * row_bytes];
                    try std.testing.expectEqualSlices(u8, single[0..row_bytes], multi_xn);
                    try std.testing.expectEqualSlices(u8, single[row_bytes .. 2 * row_bytes], multi_xs);
                } else {
                    try std.testing.expectEqualSlices(u8, single[0..row_bytes], multi[r * row_bytes .. (r + 1) * row_bytes]);
                }
            }
        }
    }
}

test "kernel contract hc: shared down handles integer stress on its full tile" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!@import("../../../mlx/device.zig").device().isG16s()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try registerSplitDown(&set);
    var short = SplitDown.shape;
    short.rows = 4;
    for (set.kernels.items) |k| try std.testing.expect(k.vt.geometry.?(k.ctx, short) == null);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(a, set.kernels.items, 0xc0de, &tally);
    try std.testing.expectEqual(@as(usize, 4), tally.passed);
    try std.testing.expectEqual(@as(usize, 0), tally.problems());
}

test "kernel contract hc: split norm assigns one threadgroup per row and stream" {
    var nd = Nd.init(std.testing.allocator, &split_nd, split_cfg, .streams);
    defer nd.deinit();
    const g = nd.geometry(SplitDown.shape).?;
    try std.testing.expectEqual([3]c_int{ 256, HC, SplitDown.rows }, g.grid);
    try std.testing.expectEqual([3]c_int{ 256, 1, 1 }, g.tg);
}

test "kernel contract hc: shared down chain matches the eight-row read" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpu = @import("../../../mlx/device.zig").device();
    if (!gpu.isG16s()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var nd = Nd.init(a, &split_nd, split_cfg, .streams);
    defer nd.deinit();
    var up = Up.init(a, &split_up, split_cfg, true);
    defer up.deinit();
    const before = hd2.served_split;
    try decodeDrift(a, &nd, &up, SplitDown.rows);
    try std.testing.expectEqual(before + 1, hd2.served_split);
}
