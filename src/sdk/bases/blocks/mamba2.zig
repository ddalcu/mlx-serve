//! The Mamba2 mixer (Nemotron-H): in-projection, then conv + SSM + SiLU gate as one fused dispatch over any window
//! the kernel serves (the op chain otherwise), the grouped RMS norm, the out-projection. Conv window and f32 scan
//! state live in the slot's cache (`CacheOps.state`); a spec verify also leaves the conv input and the state after
//! every row. copied_from: sdk/blocks/ssm/mamba2.zig (`mamba2Mixer`, `mamba2GroupNorm`).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const block = @import("../block.zig");
const kv = @import("../kv.zig");
const Linear = @import("linear.zig").Linear;
const row_exact = @import("row_exact.zig");
const conv_window = @import("conv_window.zig");
const mamba2_cuda = @import("../../blocks/ssm/mamba2_cuda.zig");
const mamba2_decode = @import("../../blocks/ssm/mamba2_decode.zig");
const RECURRENCE_EVAL_INTERVAL = @import("../run.zig").RECURRENCE_EVAL_INTERVAL;

const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = block.Ctx;

/// Widest window the fused Mamba2 step serves; tests lower it to force the op chain.
pub var fused_max_rows: c_int = std.math.maxInt(c_int);

pub const Mamba2 = struct {
    pub const kind: block.Kind = .mixer;
    pub const supports_batched_rows = false;

    pub const Geo = struct {
        heads: c_int,
        head_dim: c_int,
        groups: c_int,
        state: c_int,
        kernel: c_int,
        /// The softplus(dt) clamp (`time_step_limit`).
        dt_min: f32,
        dt_max: f32,

        pub fn inner(geo: Geo) c_int {
            return geo.heads * geo.head_dim;
        }
        pub fn convDim(geo: Geo) c_int {
            return geo.inner() + 2 * geo.groups * geo.state;
        }
    };

    pub const Weights = struct {
        /// `[inner + conv_dim + heads]` out: z | x B C | dt.
        in_proj: Linear,
        conv_w: Array,
        /// Null = no conv bias (the fused step needs one).
        conv_b: Array = .{},
        A_log: Array,
        D: Array,
        dt_bias: Array,
        norm: Array,
        out_proj: Linear,
        geo: Geo,
    };

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        if (c.mode == .batched_rows) return error.BatchedRowsUnsupported;
        const g = c.g;
        const proj = try row_exact.linear(c.row_exact, g, &w.in_proj, x);
        // The test seam the legacy reads, so both arms are reachable from one proof.
        const y = if (c.rows <= fused_max_rows and w.conv_b.ctx != null)
            (try fused(w, c, proj)) orelse try chain(w, c, proj, false)
        else
            try chain(w, c, proj, false);
        return row_exact.linear(c.row_exact, g, &w.out_proj, try groupNorm(w, c, y));
    }

    /// The gated `y` from the fused step or scan, or null where both decline.
    fn fused(w: *const Weights, c: *Ctx, proj: Array) !?Array {
        const g = c.g;
        const geo = w.geo;
        if (mamba2_cuda.supported(g.s, geo, c.rows, ops.dtype(proj)))
            return try chain(w, c, proj, true);
        const conv_in = (try kv.state(c, .conv)) orelse try g.zeros(&.{ 1, geo.kernel - 1, geo.convDim() }, ops.dtype(proj));
        const scan = (try kv.state(c, .ssm)) orelse try g.zeros(&.{ 1, geo.heads, geo.head_dim, geo.state }, .float32);
        const out = (try mamba2_decode.step(
            .{ .batch = 1, .rows = c.rows, .heads = geo.heads, .groups = geo.groups, .head_dim = geo.head_dim, .state = geo.state, .conv_kernel = geo.kernel, .proj = ops.shape(proj)[2] },
            .{ .proj = proj, .conv_state = conv_in, .ssm_state = scan, .conv_w = w.conv_w, .conv_b = w.conv_b, .A_log = w.A_log, .dt_bias = w.dt_bias, .D = w.D, .dt_lo = try g.scalar(geo.dt_min, .float32), .dt_hi = try g.scalar(geo.dt_max, .float32), .rows = try g.adopt(mlx.mlx_array_new_int(c.rows)), .all_rows = c.capture_spec },
            g.s,
        )) orelse return null;
        const y = g.adopt(out.y) catch |e| {
            _ = mlx.mlx_array_free(out.ssm_state);
            _ = mlx.mlx_array_free(out.conv_state);
            return e;
        };
        const states = g.adopt(out.ssm_state) catch |e| {
            _ = mlx.mlx_array_free(out.conv_state);
            return e;
        };
        const window = try g.adopt(out.conv_state);
        if (c.capture_spec) {
            const x_conv = try g.sliceAxis(proj, 2, geo.inner(), geo.inner() + geo.convDim());
            try kv.setState(c, .conv_input, try g.concat(&.{ conv_in, x_conv }, 1));
        }
        try saveStates(c, states, geo);
        try kv.setState(c, .conv, window);
        return y;
    }

    fn saveStates(c: *Ctx, states: Array, geo: Geo) !void {
        const g = c.g;
        if (c.capture_spec) try kv.setState(c, .state_seq, states);
        const srows = ops.shape(states)[0];
        const last = try g.reshape(try g.sliceAxis(states, 0, srows - 1, srows), &.{ 1, geo.heads, geo.head_dim, geo.state });
        try kv.setState(c, .ssm, last);
    }

    /// Both scans keep the state in f32 and round back to the input dtype before the SiLU gate.
    fn chain(w: *const Weights, c: *Ctx, proj: Array, comptime cuda_scan: bool) !Array {
        const g = c.g;
        const geo = w.geo;
        const s = c.rows;
        const inner = geo.inner();
        const cd = geo.convDim();
        const gate = try g.sliceAxis(proj, 2, 0, inner);
        const conv_in = try g.sliceAxis(proj, 2, inner, inner + cd);
        const dt_raw = try g.sliceAxis(proj, 2, inner + cd, inner + cd + geo.heads);

        const conv_out = try conv_window.conv(c, conv_in, w.conv_w, w.conv_b, cd, geo.kernel, true);
        const b_end = inner + geo.groups * geo.state;
        const x_h = try g.reshape(try g.sliceAxis(conv_out, 2, 0, inner), &.{ 1, s, geo.heads, geo.head_dim });
        const B_h = try g.reshape(try g.sliceAxis(conv_out, 2, inner, b_end), &.{ 1, s, geo.groups, geo.state });
        const C_h = try g.reshape(try g.sliceAxis(conv_out, 2, b_end, cd), &.{ 1, s, geo.groups, geo.state });

        var scan = (try kv.state(c, .ssm)) orelse try g.zeros(&.{ 1, geo.heads, geo.head_dim, geo.state }, .float32);

        const dt_sp = try g.call(mlx.mlx_log1p, .{try g.exp(try g.add(try g.astype(dt_raw, .float32), w.dt_bias))});
        const dt = try g.minimum(try g.maximum(dt_sp, try g.scalar(geo.dt_min, .float32)), try g.scalar(geo.dt_max, .float32));
        // A = -exp(A_log) in f32, as the reference casts it to dt's dtype.
        const A = try g.astype(try g.neg(try g.exp(w.A_log)), .float32);
        const D = try g.expandDims(w.D, 1);

        if (cuda_scan) {
            const out = try mamba2_cuda.scan(g, geo, conv_out, dt, try g.exp(try g.mul(A, dt)), scan, c.capture_spec);
            try saveStates(c, out.states, geo);
            const y = try g.add(out.y, try g.mul(x_h, D));
            return gated(g, gate, try g.reshape(y, &.{ 1, s, inner }), ops.dtype(x_h));
        }

        const repeats = @divExact(geo.heads, geo.groups);
        const T: usize = @intCast(s);
        const ys = try g.a.alloc(Array, T);
        defer g.a.free(ys);
        const seq = try g.a.alloc(Array, if (c.capture_spec) T else 0);
        defer g.a.free(seq);
        for (0..T) |t| {
            var tg = g.scope();
            defer tg.deinit();
            const ti: c_int = @intCast(t);
            const dt_t = try tg.reshape(try tg.sliceAxis(dt, 1, ti, ti + 1), &.{ 1, geo.heads });
            const x_t = try tg.reshape(try tg.sliceAxis(x_h, 1, ti, ti + 1), &.{ 1, geo.heads, geo.head_dim });
            const B_t = try groupRows(&tg, B_h, ti, geo, repeats);
            const C_t = try groupRows(&tg, C_h, ti, geo, repeats);
            const dA = try tg.expandDims(try tg.expandDims(try tg.exp(try tg.mul(A, dt_t)), 2), 3);
            const decayed = try tg.mul(scan, dA);
            const dtx = try tg.expandDims(try tg.mul(x_t, try tg.expandDims(dt_t, 2)), 3);
            const next = try tg.add(decayed, try tg.mul(dtx, try tg.expandDims(B_t, 2)));
            const y_state = try tg.sum(try tg.mul(next, try tg.expandDims(C_t, 2)), -1, false);
            ys[t] = try g.keep(try tg.add(y_state, try tg.mul(x_t, D)));
            const prev = scan;
            scan = try g.keep(next);
            if (c.capture_spec) seq[t] = scan else if (t > 0) g.drop(prev);
            if ((t + 1) % RECURRENCE_EVAL_INTERVAL == 0) try ops.eval(scan);
        }
        try kv.setState(c, .ssm, scan);
        if (c.capture_spec) try kv.setState(c, .state_seq, try stack(g, seq));

        const stacked = try stack(g, ys);
        const y_f32 = try g.reshape(try g.transpose(stacked, &.{ 1, 0, 2, 3 }), &.{ 1, s, inner });
        return gated(g, gate, y_f32, ops.dtype(x_h));
    }

    fn gated(g: *Graph, gate: Array, y_f32: Array, dtype: mlx.mlx_dtype) !Array {
        const y = try g.astype(y_f32, dtype);
        return g.mul(try g.mul(gate, try g.sigmoid(gate)), y);
    }

    fn stack(g: *Graph, xs: []const Array) !Array {
        const v = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
        defer _ = mlx.mlx_vector_array_free(v);
        return g.call(mlx.mlx_stack_axis, .{ v, @as(c_int, 0) });
    }

    /// Row `t` of `[1, S, groups, state]`, repeated per head: `[1, heads, state]`.
    fn groupRows(parent: *Graph, x: Array, t: c_int, geo: Geo, repeats: c_int) !Array {
        var sc = parent.scope();
        defer sc.deinit();
        const g = &sc;
        const r = try g.reshape(try g.sliceAxis(x, 1, t, t + 1), &.{ 1, geo.groups, geo.state });
        return parent.keep(if (repeats > 1) try g.repeat(r, repeats, 1) else r);
    }

    /// Grouped RMS norm over `inner / groups` (not head_dim) times the norm weight: the kernel, else the ops.
    fn groupNorm(w: *const Weights, c: *Ctx, y: Array) !Array {
        const g = c.g;
        const geo = w.geo;
        if (try mamba2_decode.groupNorm(y, w.norm, c.shared.eps_arr, geo.groups, g.s)) |out| return g.adopt(out);
        const gs = @divExact(geo.inner(), geo.groups);
        const grouped = try g.reshape(y, &.{ 1, c.rows, geo.groups, gs });
        const normed = try g.rmsNorm(grouped, try g.ones(&.{gs}, ops.dtype(y)), c.shared.eps);
        return g.mul(try g.reshape(normed, &.{ 1, c.rows, geo.inner() }), w.norm);
    }
};

fn sample(g: *Graph, sh: []const c_int, seed: u64, dt: mlx.mlx_dtype) !Array {
    const key = try g.call(mlx.mlx_random_key, .{seed});
    return g.call(mlx.mlx_random_normal, .{ sh.ptr, sh.len, dt, @as(f32, 0), @as(f32, 0.3), key });
}

test "mamba2_cuda: gated rows and every rollback state equal the MLX scan bit for bit" {
    if (!mamba2_cuda.supportedDevice()) return error.SkipZigTest;
    try checkScan(64, 64, 8, 128, .cuda);
    try checkScan(128, 64, 8, 128, .cuda);
    try checkScan(4, 32, 2, 32, .cuda);
    try checkScan(12, 48, 4, 96, .cuda);
    try checkScan(3, 4, 1, 4, .cuda);
}

test "mamba2_cuda: partial lanes, oversized states and incomplete blocks fall back to MLX" {
    if (!mamba2_cuda.supportedDevice()) return error.SkipZigTest;
    try checkScan(4, 32, 2, 30, .mlx);
    try checkScan(4, 32, 2, 132, .mlx);
    try checkScan(3, 34, 1, 32, .mlx);
}

fn checkScan(heads: c_int, dim: c_int, groups: c_int, state: c_int, path: enum { cuda, mlx }) !void {
    const cache = @import("../../testing/cache_ops.zig");
    const a = std.testing.allocator;
    const geo = Mamba2.Geo{ .heads = heads, .groups = groups, .head_dim = dim, .state = state, .kernel = 4, .dt_min = 0, .dt_max = std.math.inf(f32) };
    const cd = geo.convDim();
    var g = Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    const w = Mamba2.Weights{
        .geo = geo,
        .in_proj = .{},
        .out_proj = .{},
        .norm = .{},
        .conv_w = try sample(&g, &.{ cd, 4, 1 }, 1, .bfloat16),
        .conv_b = try sample(&g, &.{cd}, 2, .bfloat16),
        .A_log = try sample(&g, &.{geo.heads}, 3, .float32),
        .D = try sample(&g, &.{geo.heads}, 4, .float32),
        .dt_bias = try sample(&g, &.{geo.heads}, 5, .float32),
    };
    const init = try sample(&g, &.{ 1, geo.heads, geo.head_dim, geo.state }, 6, .float32);
    var shared = block.Shared.init(1e-5, 1e-5);
    defer shared.deinit();
    for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 375, 2048 }) |rows| {
        var t = g.scope();
        defer t.deinit();
        const proj = try sample(&t, &.{ 1, rows, geo.inner() + cd + geo.heads }, @intCast(10 + rows), .bfloat16);
        var ref = try cache.TestCache.init(a, 1);
        defer ref.deinit();
        var got = try cache.TestCache.init(a, 1);
        defer got.deinit();
        const capture = rows > 1 and rows <= 16;
        var c = Ctx{
            .g = &t,
            .mode = if (rows == 1) .decode else if (capture) .verify else .prefill,
            .rows = rows,
            .positions = &.{0},
            .shared = &shared,
            .cache_ops = &cache.ops,
            .caches = &.{ref.handle()},
            .capture_spec = capture,
        };
        try kv.setState(&c, .ssm, init);
        const want = try Mamba2.chain(&w, &c, proj, false);
        try ops.eval(want);
        c.caches = &.{got.handle()};
        try kv.setState(&c, .ssm, init);
        const fused = try Mamba2.fused(&w, &c, proj);
        try std.testing.expectEqual(path == .cuda, fused != null);
        const y = fused orelse try Mamba2.chain(&w, &c, proj, false);
        try ops.expectBitEqual(y, want);
        try ops.expectBitEqual(got.layers[0].ssm, ref.layers[0].ssm);
        try ops.expectBitEqual(got.layers[0].conv, ref.layers[0].conv);
        if (capture) {
            try ops.expectBitEqual(got.layers[0].state_seq, ref.layers[0].state_seq);
            try ops.expectBitEqual(got.layers[0].conv_input, ref.layers[0].conv_input);
        }
    }
}
