//! Shared TRELLIS v1 `SparseStructureDecoder` (conv3d ResBlocks + 3D pixel-shuffle upsamples).
//!
//! Used by both `trellis2` (`prefix = ""`, PyTorch `[O, I, 3, 3, 3]` weights, channels-first I/O)
//! and `flito` (`prefix = "ss_dec"`, pre-transposed `[O, 3, 3, 3, I]` weights, channels-last I/O).
//! Both checkpoints keep `middle_block.{0..N-1}` separate from `blocks.{0..M-1}` (ResBlocks and
//! upsample Conv3d layers in execution order).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const scope_mod = @import("../../mlx/scope.zig");
const resident = @import("../weights/resident.zig");

const A = mlx.mlx_array;
const Scope = scope_mod.Scope;
const Weights = resident.Weights;

pub const FINAL_LN_EPS: f32 = 1e-5;

pub const LoadOpts = struct {
    /// When true, `Conv3d` weights are already channels-last `[O, 3, 3, 3, I]` (e.g. FLiTo packs).
    /// When false (default), weights are PyTorch `[O, I, 3, 3, 3]` and transposed on load.
    pre_transposed: bool = false,
};

const Conv3d = struct {
    w: A, // channels-last [O, 3, 3, 3, I]
    b: A, // [O]
};

const ResBlock = struct {
    n1w: A,
    n1b: A,
    c1: Conv3d,
    n2w: A,
    n2b: A,
    c2: Conv3d,
};

const Block = union(enum) {
    res: ResBlock,
    up: Conv3d,
};

fn asDtype(sc: *Scope, x: A, dt: mlx.mlx_dtype) !A {
    return if (mlx.mlx_array_dtype(x) == dt) x else sc.astype(x, dt);
}

fn asLike(sc: *Scope, x: A, like: A) !A {
    return asDtype(sc, x, mlx.mlx_array_dtype(like));
}

fn normFp32(sc: *Scope, x: A, w: A, b: A) !A {
    const dt = mlx.mlx_array_dtype(x);
    const y = try sc.layerNorm(
        try asDtype(sc, x, .float32),
        try asDtype(sc, w, .float32),
        try asDtype(sc, b, .float32),
        FINAL_LN_EPS,
    );
    return asDtype(sc, y, dt);
}

fn fmtKey(buf: []u8, prefix: []const u8, comptime suffix: []const u8, args: anytype) ![]const u8 {
    const clean = std.mem.trimEnd(u8, prefix, ".");
    if (clean.len == 0) return std.fmt.bufPrint(buf, suffix, args);
    var tail: [192]u8 = undefined;
    const t = try std.fmt.bufPrint(&tail, suffix, args);
    return std.fmt.bufPrint(buf, "{s}.{s}", .{ clean, t });
}

fn getKey(w: *const Weights, prefix: []const u8, comptime suffix: []const u8, args: anytype) !A {
    var buf: [256]u8 = undefined;
    const key = try fmtKey(&buf, prefix, suffix, args);
    return w.get(key) orelse {
        std.log.err("ss_decoder: missing weight {s}", .{key});
        return error.MissingWeight;
    };
}

fn hasKey(w: *const Weights, prefix: []const u8, comptime suffix: []const u8, args: anytype) !bool {
    var buf: [256]u8 = undefined;
    const key = try fmtKey(&buf, prefix, suffix, args);
    return w.get(key) != null;
}

pub const SsDecoder = struct {
    gpa: std.mem.Allocator,
    act: mlx.mlx_dtype,
    input: Conv3d,
    middle: []ResBlock,
    blocks: []Block,
    out_norm_w: A,
    out_norm_b: A,
    out_conv: Conv3d,
    owned: std.ArrayList(A) = .empty,

    /// Default loader for `trellis2`: empty prefix, PyTorch `[O, I, 3, 3, 3]` conv weights.
    pub fn load(gpa: std.mem.Allocator, w: *const Weights, act: mlx.mlx_dtype) !SsDecoder {
        return loadPrefixed(gpa, w, "", act, .{});
    }

    /// Load `SsDecoder` with an optional key prefix (e.g. `""` or `"ss_dec"`) and layout options.
    pub fn loadPrefixed(
        gpa: std.mem.Allocator,
        w: *const Weights,
        prefix: []const u8,
        act: mlx.mlx_dtype,
        opts: LoadOpts,
    ) !SsDecoder {
        var d = SsDecoder{
            .gpa = gpa,
            .act = act,
            .input = undefined,
            .middle = &.{},
            .blocks = &.{},
            .out_norm_w = undefined,
            .out_norm_b = undefined,
            .out_conv = undefined,
        };
        errdefer d.deinit();

        d.input = try d.loadConv(w, prefix, "input_layer", .{}, opts.pre_transposed);
        d.out_norm_w = try getKey(w, prefix, "out_layer.0.weight", .{});
        d.out_norm_b = try getKey(w, prefix, "out_layer.0.bias", .{});
        d.out_conv = try d.loadConv(w, prefix, "out_layer.2", .{}, opts.pre_transposed);

        var n_mid: usize = 0;
        while (try hasKey(w, prefix, "middle_block.{d}.norm1.weight", .{n_mid})) n_mid += 1;

        var n_blk: usize = 0;
        while (try hasKey(w, prefix, "blocks.{d}.norm1.weight", .{n_blk}) or
            try hasKey(w, prefix, "blocks.{d}.conv.weight", .{n_blk})) n_blk += 1;

        d.middle = try gpa.alloc(ResBlock, n_mid);
        for (d.middle, 0..) |*m, i| {
            m.* = try d.loadResBlock(w, prefix, "middle_block.{d}", i, opts.pre_transposed);
        }

        d.blocks = try gpa.alloc(Block, n_blk);
        for (d.blocks, 0..) |*b, i| {
            if (try hasKey(w, prefix, "blocks.{d}.conv.weight", .{i})) {
                b.* = .{ .up = try d.loadConv(w, prefix, "blocks.{d}.conv", .{i}, opts.pre_transposed) };
            } else {
                b.* = .{ .res = try d.loadResBlock(w, prefix, "blocks.{d}", i, opts.pre_transposed) };
            }
        }
        return d;
    }

    fn loadConv(
        self: *SsDecoder,
        w: *const Weights,
        prefix: []const u8,
        comptime name_fmt: []const u8,
        args: anytype,
        pre_transposed: bool,
    ) !Conv3d {
        const src = try getKey(w, prefix, name_fmt ++ ".weight", args);
        const b = try getKey(w, prefix, name_fmt ++ ".bias", args);
        if (pre_transposed) return .{ .w = src, .b = b };

        const s = mlx.gpuStream();
        defer _ = mlx.mlx_stream_free(s);
        var o = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(o);
        try mlx.check(mlx.mlx_transpose_axes(&o, src, &[_]c_int{ 0, 2, 3, 4, 1 }, 5, s));
        try mlx.check(mlx.mlx_array_eval(o));
        try self.owned.append(self.gpa, o);
        return .{ .w = o, .b = b };
    }

    fn loadResBlock(
        self: *SsDecoder,
        w: *const Weights,
        prefix: []const u8,
        comptime fmt: []const u8,
        i: usize,
        pre_transposed: bool,
    ) !ResBlock {
        return .{
            .n1w = try getKey(w, prefix, fmt ++ ".norm1.weight", .{i}),
            .n1b = try getKey(w, prefix, fmt ++ ".norm1.bias", .{i}),
            .c1 = try self.loadConv(w, prefix, fmt ++ ".conv1", .{i}, pre_transposed),
            .n2w = try getKey(w, prefix, fmt ++ ".norm2.weight", .{i}),
            .n2b = try getKey(w, prefix, fmt ++ ".norm2.bias", .{i}),
            .c2 = try self.loadConv(w, prefix, fmt ++ ".conv2", .{i}, pre_transposed),
        };
    }

    pub fn deinit(self: *SsDecoder) void {
        self.gpa.free(self.middle);
        self.gpa.free(self.blocks);
        for (self.owned.items) |a| _ = mlx.mlx_array_free(a);
        self.owned.deinit(self.gpa);
        self.* = undefined;
    }

    fn applyConv(sc: *Scope, c: Conv3d, x: A) !A {
        var o = mlx.mlx_array_new();
        const y = try sc.res(mlx.mlx_conv3d(&o, x, try asLike(sc, c.w, x), 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, sc.s), &o);
        return sc.add(y, try asLike(sc, c.b, x));
    }

    fn resForward(sc: *Scope, r: ResBlock, x: A) !A {
        var h = try applyConv(sc, r.c1, try sc.silu(try normFp32(sc, x, r.n1w, r.n1b)));
        h = try applyConv(sc, r.c2, try sc.silu(try normFp32(sc, h, r.n2w, r.n2b)));
        return sc.add(h, x);
    }

    /// 3D pixel shuffle in channels-last layout:
    /// `[B, D, H, W, 8*C] -> [B, 2*D, 2*H, 2*W, C]`.
    /// Channel `c*8 + (a*4 + b*2 + e)` lands at spatial offset `(a, b, e)` of output channel `c`.
    pub fn pixelShuffle(sc: *Scope, x: A) !A {
        const sh = mlx.getShape(x);
        const c = @divExact(sh[4], 8);
        const split = try sc.reshape(x, &.{ sh[0], sh[1], sh[2], sh[3], c, 2, 2, 2 });
        const moved = try sc.transpose(split, &.{ 0, 1, 5, 2, 6, 3, 7, 4 });
        // Materialize contiguous row-major layout so downstream reshape/reads match indices.
        var out = mlx.mlx_array_new();
        const contig = try sc.res(mlx.mlx_contiguous(&out, moved, false, sc.s), &out);
        return sc.reshape(contig, &.{ sh[0], sh[1] * 2, sh[2] * 2, sh[3] * 2, c });
    }

    /// Forward over channels-last `x` `[B, D, H, W, C]`. Returns `[B, D', H', W', C_out]` fp32.
    pub fn forwardChannelsLast(self: *const SsDecoder, sc: *Scope, x: A) !A {
        var lsc = Scope.init(sc.a, sc.s);
        defer lsc.deinit();

        var h = try asDtype(&lsc, try applyConv(&lsc, self.input, try asDtype(&lsc, x, .float32)), self.act);
        for (self.middle) |m| h = try resForward(&lsc, m, h);
        try mlx.check(mlx.mlx_array_eval(h));
        lsc.releaseExcept(&.{h});

        for (self.blocks) |b| {
            switch (b) {
                .res => |r| h = try resForward(&lsc, r, h),
                .up => |u| {
                    h = try pixelShuffle(&lsc, try applyConv(&lsc, u, h));
                    try mlx.check(mlx.mlx_array_eval(h));
                    lsc.releaseExcept(&.{h});
                },
            }
        }

        h = try asDtype(&lsc, h, .float32);
        h = try applyConv(&lsc, self.out_conv, try lsc.silu(try normFp32(&lsc, h, self.out_norm_w, self.out_norm_b)));
        const out_f32 = try asDtype(&lsc, h, .float32);
        return sc.keep(lsc.out(out_f32));
    }

    /// Forward over channels-first `z` `[B, C, D, H, W]` (the layout TRELLIS.2's flow produces).
    /// Returns `[B, D', H', W']` fp32.
    pub fn forward(self: *const SsDecoder, sc: *Scope, z: A) !A {
        const x = try sc.transpose(z, &.{ 0, 2, 3, 4, 1 });
        const h = try self.forwardChannelsLast(sc, x);
        const sh = mlx.getShape(h);
        return sc.reshape(h, &.{ sh[0], sh[1], sh[2], sh[3] });
    }
};

// ── Unit tests ───────────────────────────────────────────────────────────────

const testing = std.testing;

test "ss_decoder: pixelShuffle maps c*8 + a*4 + b*2 + e to offset (a, b, e) of channel c" {
    const gpa = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(gpa, s);
    defer sc.deinit();

    var src: [16]f32 = undefined;
    for (&src, 0..) |*v, i| v.* = @floatFromInt(i);
    const x = try sc.fromF32(&src, &.{ 1, 1, 1, 1, 16 });
    const y = try SsDecoder.pixelShuffle(&sc, x);
    try mlx.check(mlx.mlx_array_eval(y));

    try testing.expectEqualSlices(c_int, &.{ 1, 2, 2, 2, 2 }, mlx.getShape(y));
    const data = mlx.mlx_array_data_float32(y) orelse return error.NoData;
    for (0..2) |a| for (0..2) |b| for (0..2) |e| for (0..2) |c| {
        const out_idx = ((a * 2 + b) * 2 + e) * 2 + c;
        const expected: f32 = @floatFromInt(c * 8 + a * 4 + b * 2 + e);
        try testing.expectEqual(expected, data[out_idx]);
    };
}

fn putTinyConv(
    w: *Weights,
    rng: *u32,
    prefix: []const u8,
    co: c_int,
    ci: c_int,
    pre_transposed: bool,
    s: mlx.mlx_stream,
) !void {
    const gpa = testing.allocator;
    const n: usize = @intCast(co * ci * 27);
    const buf = try gpa.alloc(f32, n);
    defer gpa.free(buf);
    for (buf) |*v| {
        rng.* = rng.* *% 1664525 +% 1013904223;
        v.* = (@as(f32, @floatFromInt(rng.* >> 8)) / 16777216.0 - 0.5) * 0.2;
    }
    const shape_pt = [_]c_int{ co, ci, 3, 3, 3 };
    var arr = mlx.mlx_array_new_data(buf.ptr, &shape_pt, 5, .float32);
    if (pre_transposed) {
        var tr = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_transpose_axes(&tr, arr, &[_]c_int{ 0, 2, 3, 4, 1 }, 5, s));
        try mlx.check(mlx.mlx_array_eval(tr));
        _ = mlx.mlx_array_free(arr);
        arr = tr;
    }
    const wk = try std.fmt.allocPrint(w.allocator, "{s}.weight", .{prefix});
    try w.map.put(wk, arr);

    const bbuf = try gpa.alloc(f32, @intCast(co));
    defer gpa.free(bbuf);
    @memset(bbuf, 0.01);
    const barr = mlx.mlx_array_new_data(bbuf.ptr, &[_]c_int{co}, 1, .float32);
    const bk = try std.fmt.allocPrint(w.allocator, "{s}.bias", .{prefix});
    try w.map.put(bk, barr);
}

fn putConst1d(w: *Weights, name: []const u8, len: c_int, val: f32) !void {
    const buf = try testing.allocator.alloc(f32, @intCast(len));
    defer testing.allocator.free(buf);
    @memset(buf, val);
    const arr = mlx.mlx_array_new_data(buf.ptr, &[_]c_int{len}, 1, .float32);
    try w.map.put(try w.allocator.dupe(u8, name), arr);
}

test "ss_decoder: prefixed pre-transposed and unprefixed PyTorch layouts match exactly" {
    const gpa = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var w_pt = Weights.init(gpa);
    defer w_pt.deinit();
    var w_cl = Weights.init(gpa);
    defer w_cl.deinit();

    var seed_pt: u32 = 42;
    var seed_cl: u32 = 42;
    // input (2->8), 1 middle resblock (8->8), 1 upsample conv (8->16 -> pixelShuffle -> 2), out (2->1)
    inline for (.{
        .{ &w_pt, &seed_pt, "", false },
        .{ &w_cl, &seed_cl, "ss_dec.", true },
    }) |cfg| {
        const w = cfg[0];
        const rng = cfg[1];
        const p = cfg[2];
        const pre = cfg[3];
        try putTinyConv(w, rng, p ++ "input_layer", 8, 2, pre, s);
        try putConst1d(w, p ++ "middle_block.0.norm1.weight", 8, 1.0);
        try putConst1d(w, p ++ "middle_block.0.norm1.bias", 8, 0.0);
        try putTinyConv(w, rng, p ++ "middle_block.0.conv1", 8, 8, pre, s);
        try putConst1d(w, p ++ "middle_block.0.norm2.weight", 8, 1.0);
        try putConst1d(w, p ++ "middle_block.0.norm2.bias", 8, 0.0);
        try putTinyConv(w, rng, p ++ "middle_block.0.conv2", 8, 8, pre, s);
        try putTinyConv(w, rng, p ++ "blocks.0.conv", 16, 8, pre, s);
        try putConst1d(w, p ++ "out_layer.0.weight", 2, 1.0);
        try putConst1d(w, p ++ "out_layer.0.bias", 2, 0.0);
        try putTinyConv(w, rng, p ++ "out_layer.2", 1, 2, pre, s);
    }

    var d_pt = try SsDecoder.load(gpa, &w_pt, .float32);
    defer d_pt.deinit();
    var d_cl = try SsDecoder.loadPrefixed(gpa, &w_cl, "ss_dec", .float32, .{ .pre_transposed = true });
    defer d_cl.deinit();

    var sc = Scope.init(gpa, s);
    defer sc.deinit();
    var z_host: [1 * 2 * 2 * 2 * 2]f32 = undefined;
    for (&z_host, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.5);
    const z_nchw = try sc.fromF32(&z_host, &.{ 1, 2, 2, 2, 2 });
    const z_nhwc = try sc.transpose(z_nchw, &.{ 0, 2, 3, 4, 1 });

    // Share one caller Scope across both calls to verify internal releaseExcept does not free caller tensors.
    const out_pt = try d_pt.forward(&sc, z_nchw);
    const out_cl = try d_cl.forwardChannelsLast(&sc, z_nhwc);
    try mlx.check(mlx.mlx_array_eval(out_pt));
    try mlx.check(mlx.mlx_array_eval(out_cl));

    try testing.expectEqualSlices(c_int, &.{ 1, 4, 4, 4 }, mlx.getShape(out_pt));
    try testing.expectEqualSlices(c_int, &.{ 1, 4, 4, 4, 1 }, mlx.getShape(out_cl));

    const p_pt = mlx.mlx_array_data_float32(out_pt) orelse return error.NoData;
    const p_cl = mlx.mlx_array_data_float32(out_cl) orelse return error.NoData;
    for (0..64) |i| try testing.expectApproxEqAbs(p_pt[i], p_cl[i], 1e-6);
}

test "ss_decoder: fp16 input_layer weights keep f32 input precision when act is float32" {
    const gpa = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var w = Weights.init(gpa);
    defer w.deinit();

    // Identity-like center tap (1, 1, 1) = 1.0 in fp16 for input_layer (3->3) and out_layer.2 (3->3).
    var w_in_host: [3 * 3 * 3 * 3 * 3]f32 = @splat(0.0);
    for (0..3) |c| w_in_host[(((c * 3 + 1) * 3 + 1) * 3 + 1) * 3 + c] = 1.0;
    const w_in_f32 = mlx.mlx_array_new_data(&w_in_host, &[_]c_int{ 3, 3, 3, 3, 3 }, 5, .float32);
    defer _ = mlx.mlx_array_free(w_in_f32);
    var w_in_f16 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&w_in_f16, w_in_f32, .float16, s));
    try mlx.check(mlx.mlx_array_eval(w_in_f16));
    try w.map.put(try w.allocator.dupe(u8, "input_layer.weight"), w_in_f16);
    try putConst1d(&w, "input_layer.bias", 3, 0.0);

    try putConst1d(&w, "out_layer.0.weight", 3, 1.0);
    try putConst1d(&w, "out_layer.0.bias", 3, 0.0);
    const w_out_f32 = mlx.mlx_array_new_data(&w_in_host, &[_]c_int{ 3, 3, 3, 3, 3 }, 5, .float32);
    try w.map.put(try w.allocator.dupe(u8, "out_layer.2.weight"), w_out_f32);
    try putConst1d(&w, "out_layer.2.bias", 3, 0.0);

    var dec = try SsDecoder.loadPrefixed(gpa, &w, "", .float32, .{ .pre_transposed = true });
    defer dec.deinit();

    var sc = Scope.init(gpa, s);
    defer sc.deinit();
    // 1.0 and 1.0 + 1e-4 round identically in fp16 (step ~9.77e-4 at 1.0) but stay distinct in f32.
    // Use 3 channels so LayerNorm does not collapse all distinct inputs to {-1, +1}.
    var x_a_host: [1 * 1 * 1 * 1 * 3]f32 = .{ 1.0, 2.0, 5.0 };
    var x_b_host: [1 * 1 * 1 * 1 * 3]f32 = .{ 1.0 + 1e-4, 2.0, 5.0 };
    const x_a = try sc.fromF32(&x_a_host, &.{ 1, 1, 1, 1, 3 });
    const x_b = try sc.fromF32(&x_b_host, &.{ 1, 1, 1, 1, 3 });
    const y_a = try dec.forwardChannelsLast(&sc, x_a);
    const y_b = try dec.forwardChannelsLast(&sc, x_b);
    try mlx.check(mlx.mlx_array_eval(y_a));
    try mlx.check(mlx.mlx_array_eval(y_b));
    const pa = mlx.mlx_array_data_float32(y_a) orelse return error.NoData;
    const pb = mlx.mlx_array_data_float32(y_b) orelse return error.NoData;
    try testing.expect(pa[0] != pb[0]);
}
