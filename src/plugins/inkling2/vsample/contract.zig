//! Kernel contracts (Gates 1-5) for Inkling 2's fast verify-tree sampler kernels:
//! `vsample_tree_mass.metal`, `vsample_tree_fast_draw.metal`, `vsample_tree_search.metal`,
//! `vsample_tree_draw.metal`, and `vsample_tree_accept.metal`.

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

const vsample_mass_launch = metal.Launch{
    .name = "msv_inkling2_vsample_mass",
    .inputs = &.{ "LOGITS", "SUPPRESS", "LPARAMS", "SC_PARAM" },
    .outputs = &.{ "PMASS", "PCAND_VAL", "PCAND_ID" },
    .source = source("plugins/inkling2/kernels/vsample_tree_mass.metal"),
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

const vsample_search_launch = metal.Launch{
    .name = "msv_inkling2_vsample_search",
    .inputs = &.{ "LOGITS", "SUPPRESS", "LPARAMS", "SC_PARAM", "RSTATS", "SELECTED_FAST" },
    .outputs = &.{"VROW"},
    .source = source("plugins/inkling2/kernels/vsample_tree_search.metal"),
    .tg_bytes = 8320,
    .m1 = 1024,
    .m2 = 1024,
};

const vsample_draw_launch = metal.Launch{
    .name = "msv_inkling2_vsample_draw",
    .inputs = &.{ "LOGITS", "SUPPRESS", "LPARAMS", "SC_PARAM", "VROW", "SELECTED_FAST", "SEEDS", "TMETA", "CANDS", "NEXT_Q", "DRAWS" },
    .outputs = &.{"SELECTED"},
    .source = source("plugins/inkling2/kernels/vsample_tree_draw.metal"),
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

/// Contract harness for `vsample_tree_mass` (greedy + sampled, with inline bf16 softcap).
/// Shape: rows = B * W (W = 6), n = V (vocab), k = STRIDE (>= V).
const VsampleMass = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &vsample_mass_launch,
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

    const Self = @This();

    fn init(a: std.mem.Allocator, stage: Stage) Self {
        return .{
            .rig = metal.Rig.init(a),
            .launch = switch (stage) {
                .fast_draw => &vsample_fast_draw_launch,
                .search => &vsample_search_launch,
                .draw => &vsample_draw_launch,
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
                g.int("W", w);
                g.int("MASK", 0);
                g.int("SCAP", 1);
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
        const lp = [_]f64{ if (self.stage == .accept) 0.0 else 0.7, 20.0, 0.95, 0.0 };
        self.lparams = try self.rig.input(.float32, &.{ 1, 4 }, &lp);
        const sc = [_]f64{ 30.0, 1.0 / 30.0 };
        self.sc_param = try self.rig.input(.float32, &.{2}, &sc);

        var g = ops.Graph.init(self.rig.a, self.rig.stream());
        defer g.deinit();
        const mass = try kernels.launchGrid(&g, &vsample.vsample_mass_kernel, &.{ self.logits_arr, self.mask_arr, self.lparams, self.sc_param }, 3, .{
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

        const vr = (try kernels.launchGrid(&g, &vsample.vsample_search_kernel, &.{ self.logits_arr, self.mask_arr, self.lparams, self.sc_param, self.rstats, self.sel_fast }, 1, .{.{ .shape = &.{ w, 4 }, .dtype = .float32 }}, .{ 256, w, 1 }, .{ 256, 1, 1 }, &.{
            .{ "T", .{ .dtype = .bfloat16 } },
            .{ "V", .{ .int = v } },
            .{ "STRIDE", .{ .int = stride } },
            .{ "W", .{ .int = w } },
            .{ "MASK", .{ .int = 0 } },
            .{ "SCAP", .{ .int = 1 } },
        }))[0];
        self.vrow = try inputFromArray(&self.rig, vr);

        const tok_buf = try a.alloc(i32, @intCast(w));
        const par_buf = try a.alloc(i32, @intCast(w));
        for (0..@intCast(w)) |i| {
            tok_buf[i] = @intCast(i + 1);
            par_buf[i] = @as(i32, @intCast(i)) - 1;
        }
        self.tokens = try self.rig.inputRaw(.int32, &.{ 1, w }, std.mem.sliceAsBytes(tok_buf));
        self.parent = try self.rig.inputRaw(.int32, &.{ 1, w }, std.mem.sliceAsBytes(par_buf));
        const cap_v = [_]u32{@intCast(w - 1)};
        self.cap_arr = try self.rig.inputRaw(.uint32, &.{1}, std.mem.sliceAsBytes(&cap_v));
        const st_buf: [16]i32 = @splat(-1);
        self.stops = try self.rig.inputRaw(.int32, &.{16}, std.mem.sliceAsBytes(&st_buf));
        const ns_v = [_]u32{0};
        self.nstops = try self.rig.inputRaw(.uint32, &.{1}, std.mem.sliceAsBytes(&ns_v));

        self.fast_args = .{ self.lparams, self.pmass, self.pcval, self.pcid, self.seeds, self.tmeta, self.cands, self.next_q, self.draws };
        self.search_args = .{ self.logits_arr, self.mask_arr, self.lparams, self.sc_param, self.rstats, self.sel_fast };
        self.draw_args = .{ self.logits_arr, self.mask_arr, self.lparams, self.sc_param, self.vrow, self.sel_fast, self.seeds, self.tmeta, self.cands, self.next_q, self.draws };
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

    pub fn count(self: *const Self) usize {
        return self.shape.rows;
    }

    pub fn reference(_: *const Self, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *Self, gate: kc.gates.Gate) !?[]const u8 {
        _ = gate;
        const v: i32 = @intCast(self.shape.n);
        switch (self.stage) {
            .fast_draw, .draw => {
                const ids = mlx.mlx_array_data_int32(self.rig.output(0)).?[0..self.shape.rows];
                for (ids) |id| {
                    if (self.stage == .fast_draw and id == -1) continue;
                    if (id < 0 or id >= v) return "drawn token out of vocab range";
                }
            },
            .search => {
                const vr = mlx.mlx_array_data_float32(self.rig.output(0)).?[0 .. self.shape.rows * 4];
                for (0..self.shape.rows) |r| {
                    if (std.math.isNan(vr[r * 4 + 0]) or !(vr[r * 4 + 3] > 0.0)) return "invalid vrow stats";
                }
            },
            .accept => {
                const res = mlx.mlx_array_data_int32(self.rig.output(0)).?[0 .. 2 + 2 * self.shape.rows];
                if (res[0] < 0 or res[0] >= @as(i32, @intCast(self.shape.rows))) return "invalid accepted count";
                if (res[1] < 0 or res[1] >= v) return "invalid next_token";
            },
        }
        return null;
    }
};

pub fn register(set: *kc.Set) !void {
    const served = [_]Shape{ .{ .rows = 6, .n = 256, .k = 288 }, .{ .rows = 8, .n = 2048, .k = 2080 } };
    try set.add(VsampleMass, .init(set.a, true, true), .{
        .name = "inkling2 vsample_tree_mass bf16 (greedy, inline softcap)",
        .accum = .none,
        .depth = host.depthOne,
        .out = .f32,
        .nan = .{ .stated = "NaN and -Inf logits are skipped as masked; remaining logits determine max/argmax" },
        .tiles = .{ .{}, .{}, .{} },
        .served = &served,
    }, null);
    try set.add(VsampleMass, .init(set.a, false, true), .{
        .name = "inkling2 vsample_tree_mass bf16 (sampled, inline softcap)",
        .accum = .none,
        .depth = host.depthOne,
        .out = .f32,
        .nan = .{ .stated = "NaN and -Inf logits are skipped as masked; remaining logits determine mass and top-K" },
        .tiles = .{ .{}, .{}, .{} },
        .served = &served,
    }, null);
    inline for (.{
        .{ Stage.fast_draw, "vsample_tree_fast_draw" },
        .{ Stage.search, "vsample_tree_search" },
        .{ Stage.draw, "vsample_tree_draw" },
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
