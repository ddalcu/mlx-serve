//! Kernel contracts (Gates 1-5) for Inkling 2's verify-tree sampler kernels:
//! `sample_tree_mass.metal`, `sample_tree_search.metal`, `sample_tree_draw.metal`,
//! `vsample_tree_fast_draw.metal`, and `vsample_tree_accept.metal`.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const source = @import("../../../mlx/kernels.zig").source;
const kc = @import("../../../sdk/testing/kernel_contract/root.zig");
const kernels = @import("../kernels.zig");
const vsample = @import("../vsample.zig");

const spec = kc.spec;
const host = kc.host;
const metal = kc.metal;
const Shape = spec.Shape;

fn inputFromArray(rig: *metal.Rig, arr: mlx.mlx_array) !mlx.mlx_array {
    const raw = try rig.bytesOf(&.{arr});
    const sh = mlx.getShape(arr);
    const dt = mlx.mlx_array_dtype(arr);
    return rig.inputRaw(dt, sh, raw);
}

const sample_mass_launch = metal.Launch{
    .name = "msv_inkling2_sample_mass",
    .inputs = &.{ "LOGITS", "SUPPRESS", "LPARAMS", "SC_PARAM" },
    .outputs = &.{ "PMASS", "PCAND_VAL", "PCAND_ID" },
    .source = source("plugins/inkling2/kernels/sample_tree_mass.metal"),
    .tg_bytes = 768,
    .m1 = 1024,
    .m2 = 1024,
};

const vsample_fast_draw_launch = metal.Launch{
    .name = "msv_inkling2_vsample_fast_draw",
    .inputs = &.{ "LPARAMS", "PMASS", "PCAND_VAL", "PCAND_ID", "SEEDS", "TMETA", "CANDS", "NEXT_Q", "DRAWS" },
    .outputs = &.{ "SELECTED_FAST", "RSTATS" },
    .source = source("plugins/inkling2/kernels/vsample_tree_fast_draw.metal"),
    .tg_bytes = 4160,
    .m1 = 1024,
    .m2 = 1024,
};

const sample_search_launch = metal.Launch{
    .name = "msv_inkling2_sample_search",
    .inputs = &.{ "LOGITS", "SUPPRESS", "LPARAMS", "PMASS", "SC_PARAM", "SELECTED_FAST" },
    .outputs = &.{"VROW"},
    .source = source("plugins/inkling2/kernels/sample_tree_search.metal"),
    .tg_bytes = 8372,
    .m1 = 1024,
    .m2 = 1024,
};

const sample_draw_launch = metal.Launch{
    .name = "msv_inkling2_sample_draw",
    .inputs = &.{ "LOGITS", "SUPPRESS", "LPARAMS", "VROW", "SEEDS", "TMETA", "CANDS", "NEXT_Q", "DRAWS", "SC_PARAM", "SELECTED_FAST" },
    .outputs = &.{"SELECTED"},
    .source = source("plugins/inkling2/kernels/sample_tree_draw.metal"),
    .tg_bytes = 1280,
    .m1 = 1024,
    .m2 = 1024,
};

const vsample_accept_launch = metal.Launch{
    .name = "msv_inkling2_vsample_accept",
    .inputs = &.{ "TOKENS", "PARENT", "PMASS", "ACCEPT_CAP", "STOPS", "N_STOPS" },
    .outputs = &.{"RESULT"},
    .source = source("plugins/inkling2/kernels/vsample_tree_accept.metal"),
    .tg_bytes = 0,
    .m1 = 1024,
    .m2 = 1024,
};

/// Contract harness for `sample_tree_mass` (greedy + sampled, with inline bf16 softcap and FAST=1).
/// Shape: rows = B * W (W = 6), n = V (vocab), k = STRIDE (>= V).
const VsampleMass = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &sample_mass_launch,
    arena: std.heap.ArenaAllocator,
    greedy: bool,
    scap: bool,
    shape: Shape = undefined,
    logits: []f64 = &.{},
    temp: f64 = 0.7,
    softcap: f64 = 30.0,
    args: [4]mlx.mlx_array = undefined,
    msg: [256]u8 = undefined,

    const Self = @This();

    fn init(a: std.mem.Allocator, greedy: bool, scap: bool) Self {
        return .{ .rig = metal.Rig.init(a), .arena = .init(a), .greedy = greedy, .scap = scap };
    }

    pub fn deinit(self: *Self) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const Self, shape: Shape) ?metal.Geometry {
        const rows: c_int = @intCast(shape.rows);
        const v: c_int = @intCast(shape.n);
        const stride: c_int = @intCast(shape.k);
        if (rows == 0 or v < 32 or stride < v) return null;
        var g = metal.Geometry{ .grid = .{ vsample.num_shards * 256, rows, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ rows, vsample.num_shards, 5 }, .float32);
        if (self.greedy) {
            g.out(&.{1}, .float32);
            g.out(&.{1}, .int32);
            g.unread = (1 << 1) | (1 << 2);
        } else {
            g.out(&.{ rows, vsample.num_shards, vsample.topk_cap }, .float32);
            g.out(&.{ rows, vsample.num_shards, vsample.topk_cap }, .int32);
        }
        g.dtype("T", .bfloat16);
        g.int("V", v);
        g.int("STRIDE", stride);
        g.int("SHARDS", vsample.num_shards);
        g.int("W", rows);
        g.int("MASK", 0);
        g.int("SCAP", @intFromBool(self.scap));
        g.int("FAST", 1);
        g.int("GREEDY", @intFromBool(self.greedy));
        g.int("TOPK_CAP", vsample.topk_cap);
        return g;
    }

    pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.logits = try a.alloc(f64, shape.rows * shape.k);
        for (self.logits) |*v| v.* = spec.roundTo(.bf16, (rng.float(f64) * 2.0 - 1.0) * 8.0);
        if (fill == .nonfinite) {
            self.logits[0] = std.math.nan(f64);
            self.logits[1] = -std.math.inf(f64);
        }
        self.rig.reset();
        const lp = [_]f64{ if (self.greedy) 0.0 else self.temp, 20.0, 0.95, 0.0 };
        const sc = [_]f64{ if (self.scap) self.softcap else 1.0, if (self.scap) 1.0 / self.softcap else 1.0 };
        self.args = .{
            try self.rig.input(.bfloat16, &.{ @intCast(shape.rows), @intCast(shape.k) }, self.logits),
            try self.rig.inputRaw(.bool_, &.{1}, &[_]u8{0}),
            try self.rig.input(.float32, &.{ 1, 4 }, &lp),
            try self.rig.input(.float32, &.{2}, &sc),
        };
        return true;
    }

    pub fn run(self: *Self) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    fn wrapper(self: *Self) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const rows: c_int = @intCast(self.shape.rows);
        const v: c_int = @intCast(self.shape.n);
        const stride: c_int = @intCast(self.shape.k);
        const out = try kernels.launchGrid(&g, &kernels.sample_mass_kernel, &self.args, 3, .{
            .{ .shape = &.{ rows, vsample.num_shards, 5 }, .dtype = .float32 },
            if (self.greedy) kernels.unused else .{ .shape = &.{ rows, vsample.num_shards, vsample.topk_cap }, .dtype = .float32 },
            if (self.greedy) .{ .shape = &.{1}, .dtype = .int32 } else .{ .shape = &.{ rows, vsample.num_shards, vsample.topk_cap }, .dtype = .int32 },
        }, .{ vsample.num_shards * 256, rows, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } },
            .{ "V", .{ .int = v } },
            .{ "STRIDE", .{ .int = stride } },
            .{ "SHARDS", .{ .int = vsample.num_shards } },
            .{ "W", .{ .int = rows } },
            .{ "MASK", .{ .int = 0 } },
            .{ "SCAP", .{ .int = @intFromBool(self.scap) } },
            .{ "FAST", .{ .int = 1 } },
            .{ "GREEDY", .{ .int = @intFromBool(self.greedy) } },
            .{ "TOPK_CAP", .{ .int = vsample.topk_cap } },
        });
        return if (self.greedy)
            self.rig.bytesOf(&.{out[0]})
        else
            self.rig.bytesOf(&.{ out[0], out[1], out[2] });
    }

    pub fn count(self: *const Self) usize {
        return self.shape.rows;
    }

    pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
        const inv_t: f64 = if (self.greedy) 1.0 else (1.0 / self.temp);
        for (0..self.shape.rows) |r| {
            var mx: f64 = -std.math.inf(f64);
            for (0..self.shape.n) |c| {
                var raw = self.logits[r * self.shape.k + c];
                if (std.math.isNan(raw) or raw == -std.math.inf(f64)) continue;
                if (self.scap) raw = self.softcap * std.math.tanh(raw / self.softcap);
                mx = @max(mx, raw * inv_t);
            }
            want[r] = mx;
            mag[r] = @abs(mx);
        }
    }

    pub fn check(self: *Self, gate: kc.gates.Gate) !?[]const u8 {
        _ = gate;
        const sh: usize = @intCast(vsample.num_shards);
        const pmass = mlx.mlx_array_data_float32(self.rig.output(0)).?[0 .. self.shape.rows * sh * 5];
        const want = try self.rig.a.alloc(f64, self.shape.rows);
        defer self.rig.a.free(want);
        const mag = try self.rig.a.alloc(f64, self.shape.rows);
        defer self.rig.a.free(mag);
        try self.reference(want, mag);
        for (0..self.shape.rows) |r| {
            var gmx: f64 = -std.math.inf(f64);
            for (0..sh) |s| gmx = @max(gmx, pmass[(r * sh + s) * 5 + 0]);
            if (@abs(gmx - want[r]) > 1e-4 * @max(1.0, @abs(want[r]))) {
                return std.fmt.bufPrint(&self.msg, "row {d} max got={d:.5} want={d:.5}", .{ r, gmx, want[r] }) catch "max mismatch";
            }
        }
        return null;
    }
};

const Stage = enum { fast_draw, search, draw, accept };

const VsampleStage = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    stage: Stage,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    pmass: mlx.mlx_array = .{},
    pcval: mlx.mlx_array = .{},
    pcid: mlx.mlx_array = .{},
    logits_arr: mlx.mlx_array = .{},
    mask_arr: mlx.mlx_array = .{},
    lparams: mlx.mlx_array = .{},
    sc_param: mlx.mlx_array = .{},
    seeds: mlx.mlx_array = .{},
    tmeta: mlx.mlx_array = .{},
    cands: mlx.mlx_array = .{},
    next_q: mlx.mlx_array = .{},
    draws: mlx.mlx_array = .{},
    sel_fast: mlx.mlx_array = .{},
    rstats: mlx.mlx_array = .{},
    vrow: mlx.mlx_array = .{},
    tokens: mlx.mlx_array = .{},
    parent: mlx.mlx_array = .{},
    cap_arr: mlx.mlx_array = .{},
    stops: mlx.mlx_array = .{},
    nstops: mlx.mlx_array = .{},
    fast_args: [9]mlx.mlx_array = undefined,
    search_args: [6]mlx.mlx_array = undefined,
    draw_args: [11]mlx.mlx_array = undefined,
    accept_args: [6]mlx.mlx_array = undefined,
    scaled_logits: []f64 = &.{},
    row_max: []f64 = &.{},
    row_argmax: []i32 = &.{},
    row_top20_min: []f64 = &.{},
    want_accepted: i32 = 0,
    want_next: i32 = 0,
    msg: [256]u8 = undefined,

    const Self = @This();

    fn init(a: std.mem.Allocator, stage: Stage) Self {
        return .{
            .rig = metal.Rig.init(a),
            .launch = switch (stage) {
                .fast_draw => &vsample_fast_draw_launch,
                .search => &sample_search_launch,
                .draw => &sample_draw_launch,
                .accept => &vsample_accept_launch,
            },
            .stage = stage,
            .arena = .init(a),
        };
    }

    pub fn deinit(self: *Self) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const Self, shape: Shape) ?metal.Geometry {
        const w: c_int = @intCast(shape.rows);
        const v: c_int = @intCast(shape.n);
        const stride: c_int = @intCast(shape.k);
        if (w < 2 or w > 16 or v < 32 or stride < v) return null;
        switch (self.stage) {
            .fast_draw => {
                var g = metal.Geometry{ .grid = .{ 256, w, 1 }, .tg = .{ 256, 1, 1 } };
                g.out(&.{w}, .int32);
                g.out(&.{ w, 4 }, .float32);
                g.int("V", v);
                g.int("SHARDS", vsample.num_shards);
                g.int("W", w);
                g.int("TOPK_CAP", vsample.topk_cap);
                g.int("TREE", 0);
                g.int("R", 1);
                g.int("K", 1);
                return g;
            },
            .search => {
                var g = metal.Geometry{ .grid = .{ 256, w, 1 }, .tg = .{ 256, 1, 1 } };
                g.out(&.{ w, 4 }, .float32);
                g.dtype("T", .bfloat16);
                g.int("V", v);
                g.int("STRIDE", stride);
                g.int("SHARDS", 1);
                g.int("W", w);
                g.int("MASK", 0);
                g.int("SCAP", 1);
                g.int("FAST", 1);
                return g;
            },
            .draw => {
                var g = metal.Geometry{ .grid = .{ 256, w, 1 }, .tg = .{ 256, 1, 1 } };
                g.out(&.{w}, .int32);
                g.dtype("T", .bfloat16);
                g.int("V", v);
                g.int("STRIDE", stride);
                g.int("W", w);
                g.int("MASK", 0);
                g.int("SCAP", 1);
                g.int("FAST", 1);
                g.int("TREE", 0);
                g.int("R", 1);
                g.int("K", 1);
                return g;
            },
            .accept => {
                var g = metal.Geometry{ .grid = .{ 1, 1, 1 }, .tg = .{ 1, 1, 1 } };
                g.out(&.{ 1, 2 + 2 * w }, .int32);
                g.int("W", w);
                g.int("SHARDS", vsample.num_shards);
                return g;
            },
        }
    }

    pub fn prepare(self: *Self, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.rig.reset();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const w: c_int = @intCast(shape.rows);
        const v: c_int = @intCast(shape.n);
        const stride: c_int = @intCast(shape.k);

        const lbuf = try a.alloc(f64, shape.rows * shape.k);
        for (lbuf) |*x| x.* = spec.roundTo(.bf16, (rng.float(f64) * 2.0 - 1.0) * 6.0);
        if (fill == .nonfinite) lbuf[0] = std.math.nan(f64);
        self.logits_arr = try self.rig.input(.bfloat16, &.{ w, stride }, lbuf);
        self.mask_arr = try self.rig.inputRaw(.bool_, &.{1}, &[_]u8{0});
        const inv_t: f64 = if (self.stage == .accept) 1.0 else (1.0 / 0.7);
        self.scaled_logits = try a.alloc(f64, shape.rows * shape.n);
        self.row_max = try a.alloc(f64, shape.rows);
        self.row_argmax = try a.alloc(i32, shape.rows);
        self.row_top20_min = try a.alloc(f64, shape.rows);
        const sort_tmp = try a.alloc(f64, shape.n);
        for (0..shape.rows) |r| {
            var mx: f64 = -std.math.inf(f64);
            var arg: i32 = 0;
            var n_valid: usize = 0;
            for (0..shape.n) |c| {
                const raw = lbuf[r * shape.k + c];
                if (std.math.isNan(raw) or raw == -std.math.inf(f64)) {
                    self.scaled_logits[r * shape.n + c] = -std.math.inf(f64);
                    continue;
                }
                const scv = 30.0 * std.math.tanh(raw / 30.0) * inv_t;
                self.scaled_logits[r * shape.n + c] = scv;
                sort_tmp[n_valid] = scv;
                n_valid += 1;
                if (scv > mx) {
                    mx = scv;
                    arg = @intCast(c);
                }
            }
            self.row_max[r] = mx;
            self.row_argmax[r] = arg;
            std.mem.sort(f64, sort_tmp[0..n_valid], {}, std.sort.desc(f64));
            const k_idx = @min(n_valid, 20) - 1;
            self.row_top20_min[r] = sort_tmp[k_idx];
        }
        const lp = [_]f64{ if (self.stage == .accept) 0.0 else 0.7, 20.0, 0.95, 0.0 };
        self.lparams = try self.rig.input(.float32, &.{ 1, 4 }, &lp);
        const sc = [_]f64{ 30.0, 1.0 / 30.0 };
        self.sc_param = try self.rig.input(.float32, &.{2}, &sc);

        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const mass = try kernels.launchGrid(&g, &kernels.sample_mass_kernel, &.{ self.logits_arr, self.mask_arr, self.lparams, self.sc_param }, 3, .{
            .{ .shape = &.{ w, vsample.num_shards, 5 }, .dtype = .float32 },
            .{ .shape = &.{ w, vsample.num_shards, vsample.topk_cap }, .dtype = .float32 },
            .{ .shape = &.{ w, vsample.num_shards, vsample.topk_cap }, .dtype = .int32 },
        }, .{ vsample.num_shards * 256, w, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } },
            .{ "V", .{ .int = v } },
            .{ "STRIDE", .{ .int = stride } },
            .{ "SHARDS", .{ .int = vsample.num_shards } },
            .{ "W", .{ .int = w } },
            .{ "MASK", .{ .int = 0 } },
            .{ "SCAP", .{ .int = 1 } },
            .{ "FAST", .{ .int = 1 } },
            .{ "GREEDY", .{ .int = @intFromBool(self.stage == .accept) } },
            .{ "TOPK_CAP", .{ .int = vsample.topk_cap } },
        });
        self.pmass = try inputFromArray(&self.rig, mass[0]);
        self.pcval = try inputFromArray(&self.rig, mass[1]);
        self.pcid = try inputFromArray(&self.rig, mass[2]);

        const s_vals = [_]u32{ 12345, 67890 };
        self.seeds = try self.rig.inputRaw(.uint32, &.{ 1, 2 }, std.mem.sliceAsBytes(&s_vals));
        const z_tm = try a.alloc(i32, @intCast(w * 2));
        @memset(z_tm, 0);
        self.tmeta = try self.rig.inputRaw(.int32, &.{ w, 2 }, std.mem.sliceAsBytes(z_tm));
        const z_c = [_]i32{0};
        self.cands = try self.rig.inputRaw(.int32, &.{ 1, 1, 1 }, std.mem.sliceAsBytes(&z_c));
        self.next_q = try self.rig.input(.float32, &.{ 1, 1, 1 }, &[_]f64{0});
        const z_dr = try a.alloc(u8, @intCast(w * 4));
        @memset(z_dr, 255);
        self.draws = try self.rig.inputRaw(.uint8, &.{ w, 4 }, z_dr);

        const sf_buf = try a.alloc(i32, @intCast(w));
        @memset(sf_buf, -1);
        self.sel_fast = try self.rig.inputRaw(.int32, &.{w}, std.mem.sliceAsBytes(sf_buf));

        const fast = try kernels.launchGrid(&g, &vsample.vsample_fast_draw_kernel, &.{ self.lparams, self.pmass, self.pcval, self.pcid, self.seeds, self.tmeta, self.cands, self.next_q, self.draws }, 2, .{
            .{ .shape = &.{w}, .dtype = .int32 },
            .{ .shape = &.{ w, 4 }, .dtype = .float32 },
        }, .{ 256, w, 1 }, .{ 256, 1, 1 }, &.{
            .{ "V", .{ .int = v } },
            .{ "SHARDS", .{ .int = vsample.num_shards } },
            .{ "W", .{ .int = w } },
            .{ "TOPK_CAP", .{ .int = vsample.topk_cap } },
            .{ "TREE", .{ .int = 0 } },
            .{ "R", .{ .int = 1 } },
            .{ "K", .{ .int = 1 } },
        });
        self.rstats = try inputFromArray(&self.rig, fast[1]);

        const vr = (try kernels.launchGrid(&g, &kernels.sample_search_kernel, &.{ self.logits_arr, self.mask_arr, self.lparams, self.rstats, self.sc_param, self.sel_fast }, 1, .{.{ .shape = &.{ w, 4 }, .dtype = .float32 }}, .{ 256, w, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } },
            .{ "V", .{ .int = v } },
            .{ "STRIDE", .{ .int = stride } },
            .{ "SHARDS", .{ .int = 1 } },
            .{ "W", .{ .int = w } },
            .{ "MASK", .{ .int = 0 } },
            .{ "SCAP", .{ .int = 1 } },
            .{ "FAST", .{ .int = 1 } },
        }))[0];
        self.vrow = try inputFromArray(&self.rig, vr);

        const tok_buf = try a.alloc(i32, @intCast(w));
        const par_buf = try a.alloc(i32, @intCast(w));
        for (0..@intCast(w)) |i| {
            tok_buf[i] = if (i == 0) 5 else if (i <= 2 and i < shape.rows) self.row_argmax[i - 1] else @mod(self.row_argmax[i - 1] + 1, v);
            par_buf[i] = @as(i32, @intCast(i)) - 1;
        }
        // Compute expected greedy tree walk along the linear chain (cap = w - 1, no stops).
        var cur: usize = 0;
        var acc: i32 = 0;
        while (acc < w - 1) {
            const want_tok = self.row_argmax[cur];
            var found: ?usize = null;
            for (0..@intCast(w)) |j| {
                if (par_buf[j] == @as(i32, @intCast(cur)) and tok_buf[j] == want_tok) {
                    found = j;
                    break;
                }
            }
            if (found) |nxt| {
                acc += 1;
                cur = nxt;
            } else break;
        }
        self.want_accepted = acc;
        self.want_next = self.row_argmax[cur];
        self.tokens = try self.rig.inputRaw(.int32, &.{ 1, w }, std.mem.sliceAsBytes(tok_buf));
        self.parent = try self.rig.inputRaw(.int32, &.{ 1, w }, std.mem.sliceAsBytes(par_buf));
        const cap_v = [_]u32{@intCast(w - 1)};
        self.cap_arr = try self.rig.inputRaw(.uint32, &.{1}, std.mem.sliceAsBytes(&cap_v));
        const st_buf: [16]i32 = @splat(-1);
        self.stops = try self.rig.inputRaw(.int32, &.{16}, std.mem.sliceAsBytes(&st_buf));
        const ns_v = [_]u32{0};
        self.nstops = try self.rig.inputRaw(.uint32, &.{1}, std.mem.sliceAsBytes(&ns_v));

        self.fast_args = .{ self.lparams, self.pmass, self.pcval, self.pcid, self.seeds, self.tmeta, self.cands, self.next_q, self.draws };
        self.search_args = .{ self.logits_arr, self.mask_arr, self.lparams, self.rstats, self.sc_param, self.sel_fast };
        self.draw_args = .{ self.logits_arr, self.mask_arr, self.lparams, self.vrow, self.seeds, self.tmeta, self.cands, self.next_q, self.draws, self.sc_param, self.sel_fast };
        self.accept_args = .{ self.tokens, self.parent, self.pmass, self.cap_arr, self.stops, self.nstops };
        return true;
    }

    pub fn run(self: *Self) !void {
        const geom = self.geometry(self.shape).?;
        switch (self.stage) {
            .fast_draw => try self.rig.launch(self.launch, geom, &self.fast_args),
            .search => try self.rig.launch(self.launch, geom, &self.search_args),
            .draw => try self.rig.launch(self.launch, geom, &self.draw_args),
            .accept => try self.rig.launch(self.launch, geom, &self.accept_args),
        }
    }

    fn wrapper(self: *Self) ![]const u8 {
        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const w: c_int = @intCast(self.shape.rows);
        const v: c_int = @intCast(self.shape.n);
        const stride: c_int = @intCast(self.shape.k);
        return switch (self.stage) {
            .fast_draw => {
                const out = try kernels.launchGrid(&g, &vsample.vsample_fast_draw_kernel, &self.fast_args, 2, .{
                    .{ .shape = &.{w}, .dtype = .int32 },
                    .{ .shape = &.{ w, 4 }, .dtype = .float32 },
                }, .{ 256, w, 1 }, .{ 256, 1, 1 }, &.{
                    .{ "V", .{ .int = v } }, .{ "SHARDS", .{ .int = vsample.num_shards } }, .{ "W", .{ .int = w } },
                    .{ "TOPK_CAP", .{ .int = vsample.topk_cap } }, .{ "TREE", .{ .int = 0 } }, .{ "R", .{ .int = 1 } }, .{ "K", .{ .int = 1 } },
                });
                return self.rig.bytesOf(&.{ out[0], out[1] });
            },
            .search => {
                const out = try kernels.launchGrid(&g, &kernels.sample_search_kernel, &self.search_args, 1, .{.{ .shape = &.{ w, 4 }, .dtype = .float32 }}, .{ 256, w, 1 }, .{ 256, 1, 1 }, &.{
                    .{ "T", .{ .dtype = .bfloat16 } }, .{ "V", .{ .int = v } }, .{ "STRIDE", .{ .int = stride } },
                    .{ "SHARDS", .{ .int = 1 } }, .{ "W", .{ .int = w } }, .{ "MASK", .{ .int = 0 } }, .{ "SCAP", .{ .int = 1 } }, .{ "FAST", .{ .int = 1 } },
                });
                return self.rig.bytesOf(&.{out[0]});
            },
            .draw => {
                const out = try kernels.launchGrid(&g, &kernels.sample_draw_kernel, &self.draw_args, 1, .{.{ .shape = &.{w}, .dtype = .int32 }}, .{ 256, w, 1 }, .{ 256, 1, 1 }, &.{
                    .{ "T", .{ .dtype = .bfloat16 } }, .{ "V", .{ .int = v } }, .{ "STRIDE", .{ .int = stride } },
                    .{ "W", .{ .int = w } }, .{ "MASK", .{ .int = 0 } }, .{ "SCAP", .{ .int = 1 } }, .{ "FAST", .{ .int = 1 } },
                    .{ "TREE", .{ .int = 0 } }, .{ "R", .{ .int = 1 } }, .{ "K", .{ .int = 1 } },
                });
                return self.rig.bytesOf(&.{out[0]});
            },
            .accept => {
                const out = try kernels.launchGrid(&g, &vsample.vsample_accept_kernel, &self.accept_args, 1, .{.{ .shape = &.{ 1, 2 + 2 * w }, .dtype = .int32 }}, .{ 1, 1, 1 }, .{ 1, 1, 1 }, &.{
                    .{ "W", .{ .int = w } }, .{ "SHARDS", .{ .int = vsample.num_shards } },
                });
                return self.rig.bytesOf(&.{out[0]});
            },
        };
    }

    pub fn count(self: *const Self) usize {
        return self.shape.rows;
    }

    pub fn reference(self: *const Self, want: []f64, mag: []f64) !void {
        for (0..self.shape.rows) |r| {
            const v = if (self.stage == .search) self.row_max[r] else @as(f64, @floatFromInt(self.row_argmax[r]));
            want[r] = v;
            mag[r] = @abs(v);
        }
    }

    pub fn check(self: *Self, gate: kc.gates.Gate) !?[]const u8 {
        _ = gate;
        const v: i32 = @intCast(self.shape.n);
        switch (self.stage) {
            .fast_draw => {
                const ids = mlx.mlx_array_data_int32(self.rig.output(0)).?[0..self.shape.rows];
                const rs = mlx.mlx_array_data_float32(self.rig.output(1)).?[0 .. self.shape.rows * 4];
                for (0..self.shape.rows) |r| {
                    const id = ids[r];
                    if (id < 0 or id >= v) return std.fmt.bufPrint(&self.msg, "row {d} fast_draw missed or out of range: id={d}", .{ r, id }) catch "fast_draw invalid id";
                    const picked = self.scaled_logits[r * self.shape.n + @as(usize, @intCast(id))];
                    if (picked < self.row_top20_min[r] - 1e-3) {
                        return std.fmt.bufPrint(&self.msg, "row {d} fast_draw id={d} val={d:.4} below top-20 floor {d:.4}", .{ r, id, picked, self.row_top20_min[r] }) catch "fast_draw outside top-k";
                    }
                    const got_mx: f64 = rs[r * 4 + 0];
                    if (@abs(got_mx - self.row_max[r]) > 1e-4 * @max(1.0, @abs(self.row_max[r])) or !(rs[r * 4 + 1] > 0.0)) {
                        return std.fmt.bufPrint(&self.msg, "row {d} rstats max={d:.4} want={d:.4} sum={d:.4}", .{ r, got_mx, self.row_max[r], rs[r * 4 + 1] }) catch "rstats mismatch";
                    }
                }
            },
            .draw => {
                const ids = mlx.mlx_array_data_int32(self.rig.output(0)).?[0..self.shape.rows];
                for (0..self.shape.rows) |r| {
                    const id = ids[r];
                    if (id < 0 or id >= v) return "drawn token out of vocab range";
                    const picked = self.scaled_logits[r * self.shape.n + @as(usize, @intCast(id))];
                    if (picked < self.row_top20_min[r] - 1e-3) {
                        return std.fmt.bufPrint(&self.msg, "row {d} draw id={d} val={d:.4} below top-20 floor {d:.4}", .{ r, id, picked, self.row_top20_min[r] }) catch "draw outside top-k";
                    }
                }
            },
            .search => {
                const vr = mlx.mlx_array_data_float32(self.rig.output(0)).?[0 .. self.shape.rows * 4];
                for (0..self.shape.rows) |r| {
                    const got_mx: f64 = vr[r * 4 + 0];
                    const cut_l: f64 = vr[r * 4 + 1];
                    const cut_id: i32 = @bitCast(vr[r * 4 + 2]);
                    const kept: f64 = vr[r * 4 + 3];
                    if (@abs(got_mx - self.row_max[r]) > 1e-4 * @max(1.0, @abs(self.row_max[r]))) {
                        return std.fmt.bufPrint(&self.msg, "row {d} search rmax={d:.4} want={d:.4}", .{ r, got_mx, self.row_max[r] }) catch "search rmax mismatch";
                    }
                    if (!std.math.isFinite(cut_l) or cut_l > got_mx + 1e-4 or cut_id < 0 or cut_id > v or !std.math.isFinite(kept) or !(kept > 0.0)) {
                        return "invalid vrow stats";
                    }
                }
            },
            .accept => {
                const res = mlx.mlx_array_data_int32(self.rig.output(0)).?[0 .. 2 + 2 * self.shape.rows];
                if (res[0] != self.want_accepted or res[1] != self.want_next) {
                    return std.fmt.bufPrint(&self.msg, "accept got=({d},{d}) want=({d},{d})", .{ res[0], res[1], self.want_accepted, self.want_next }) catch "accept mismatch";
                }
            },
        }
        return null;
    }
};

pub fn register(set: *kc.Set) !void {
    const served = [_]Shape{ .{ .rows = 6, .n = 256, .k = 288 }, .{ .rows = 8, .n = 2048, .k = 2080 } };
    try set.add(VsampleMass, .init(set.a, true, true), .{
        .name = "inkling2 sample_tree_mass bf16 (greedy, inline softcap)",
        .accum = .none,
        .depth = host.depthOne,
        .out = .f32,
        .nan = .{ .stated = "NaN and -Inf logits are skipped as masked; remaining logits determine max/argmax" },
        .tiles = .{ .{}, .{}, .{} },
        .served = &served,
    }, null);
    try set.add(VsampleMass, .init(set.a, false, true), .{
        .name = "inkling2 sample_tree_mass bf16 (sampled, inline softcap)",
        .accum = .none,
        .depth = host.depthOne,
        .out = .f32,
        .nan = .{ .stated = "NaN and -Inf logits are skipped as masked; remaining logits determine mass and top-K" },
        .tiles = .{ .{}, .{}, .{} },
        .served = &served,
    }, null);
    inline for (.{
        .{ Stage.fast_draw, "vsample_tree_fast_draw" },
        .{ Stage.search, "sample_tree_search" },
        .{ Stage.draw, "sample_tree_draw" },
        .{ Stage.accept, "vsample_tree_accept" },
    }) |s| {
        try set.add(VsampleStage, .init(set.a, s[0]), .{
            .name = "inkling2 " ++ s[1],
            .accum = .none,
            .depth = host.depthOne,
            .out = .f32,
            .nan = .{ .stated = "NaN logits are excluded upstream; outputs stay within valid vocab and tree bounds" },
            .tiles = .{ .{}, .{}, .{} },
            .served = &served,
        }, null);
    }
}

// ── tests ──

test "kernel contract inkling2 vsample: each declared launch matches its shipped wrapper byte for byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    for (set.kernels.items) |k| {
        const shape = k.spec.served[0];
        if (std.mem.indexOf(u8, k.spec.name, "sample_tree_mass") != null) {
            const p: *VsampleMass = @ptrCast(@alignCast(k.ctx));
            try std.testing.expect(try p.prepare(shape, .random, 17));
            try p.run();
            const ours = if (p.greedy)
                try a.dupe(u8, try p.rig.bytesOf(&.{p.rig.output(0)}))
            else
                try a.dupe(u8, try p.rig.bytesOf(&.{ p.rig.output(0), p.rig.output(1), p.rig.output(2) }));
            defer a.free(ours);
            try std.testing.expectEqualSlices(u8, try p.wrapper(), ours);
        } else {
            const p: *VsampleStage = @ptrCast(@alignCast(k.ctx));
            try std.testing.expect(try p.prepare(shape, .random, 19));
            try p.run();
            const ours = if (p.stage == .fast_draw)
                try a.dupe(u8, try p.rig.bytesOf(&.{ p.rig.output(0), p.rig.output(1) }))
            else
                try a.dupe(u8, p.rig.outputBytes());
            defer a.free(ours);
            try std.testing.expectEqualSlices(u8, try p.wrapper(), ours);
        }
    }
}

test "kernel contract inkling2 vsample: gates 1-4" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    var t: kc.gates.Tally = .{};
    try kc.gates.runAll(a, set.kernels.items, 0xc0de, &t);
    try std.testing.expectEqual(@as(usize, 0), t.problems());
}
