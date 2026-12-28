//! `format.zig`'s tests, out of its import graph: a plugin unit that reaches it never compiles them. The reference is
//! float64 on the CPU (`sdk/testing/oqh.zig`).

const std = @import("std");
const abi = @import("../../../abi/quant.zig");
const mlx = @import("../../../mlx/ffi.zig");
const resident = @import("../../weights/resident.zig");
const ref = @import("../../testing/oqh.zig");
const Tensors = @import("../../testing/tensors.zig").Tensors;
const format = @import("format.zig");
const codes_mod = @import("codes.zig");
const all_codes = codes_mod.codes;
const device = @import("../../../mlx/device.zig");
const table = format.table;
const testing = std.testing;

fn weighted(v: anytype) u32 {
    var sum: u32 = 0;
    for (v, 1..) |x, i| sum +%= @as(u32, @truncate(i)) *% x;
    return sum;
}

test "quant oqh: the seven codes decode FITQ's vectors, and a pack's words lie in oMLX's order" {
    // `check` of FORMAT.md 6.8 and the code's center; the packs' word order at K 640, 2560, 4096 as a separate Python writes it.
    const want = [_]struct { u32, f32, [3]u32 }{
        .{ 0x0043D88E, 32347.0 / 256.0, .{ 0x8C33E1D6, 0xCFE464A3, 0xD9C038FC } },
        .{ 0x003F11F1, 32347.0 / 256.0, .{ 0x2C9D23D0, 0x28F403FE, 0xF24C800A } },
        .{ 0x0040FF36, 32347.0 / 256.0, .{ 0xBEA3C430, 0x8AE69B8C, 0xB943E020 } },
        .{ 0x000A6906, 21, .{ 0x331766E3, 0xFA0AA8EE, 0xFFE83408 } },
        .{ 0x000E8E63, 28.5, .{ 0xD81E9456, 0xB947D787, 0xC0DBA1D8 } },
        .{ 0x00395CEA, 114.5, .{ 0x175D1878, 0xEF8135AF, 0x19336CDB } },
        .{ 0x0038D490, 112.5, .{ 0x053760CF, 0x41D86907, 0x97F31D6D } },
    };
    const a = testing.allocator;
    for (all_codes, want) |c, w| for ([_]usize{ 640, 2560, 4096 }, w[2]) |k, order| {
        const tiles = try a.alloc(u32, 32 * k / 256 * c.words);
        defer a.free(tiles);
        var x: u32 = 0x12345678;
        for (tiles) |*t| t.* = ref.xorshift(&x);
        try testing.expectEqual(w[1] * 256, @as(f32, @floatFromInt(c.center256)));
        try testing.expectEqual(w[0], weighted(ref.decodeTile(c, tiles[0..c.words])));
        const words = try ref.arrange(a, c, tiles, k);
        defer a.free(words);
        try testing.expectEqual(order, weighted(words));
    };
}

/// Largest error of `got` against `want`, over `want`'s RMS.
fn miss(got: abi.Array, want: []const f64) !f64 {
    defer _ = mlx.mlx_array_free(.{ .ctx = got.ctx });
    var y = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_astype(&y, .{ .ctx = got.ctx }, .float32, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(y));
    try testing.expectEqual(want.len, mlx.mlx_array_size(y));
    var worst: f64 = 0;
    var sq: f64 = 0;
    for (want, mlx.mlx_array_data_float32(y).?[0..want.len]) |w, v| {
        worst = @max(worst, @abs(w - v));
        sq += w * w;
    }
    return worst / @sqrt(sq / @as(f64, @floatFromInt(want.len)));
}

/// f32 sums straight from the codes; f16 matrices and rows past the codes' reach.
const direct_miss = 5e-6;
const wide_miss = 5e-3;
/// A bf16 output's last rounding, of values up to four times their RMS.
const bf16_miss = 2e-2;

/// This machine, with or without NAX.
fn pinNax(nax: bool) void {
    device.device_override = null;
    var d = device.device();
    d.nax = nax;
    device.device_override = d;
}

fn randomRows(a: std.mem.Allocator, len: usize, seed: u64) !struct { []f64, []f32 } {
    var prng = std.Random.DefaultPrng.init(seed);
    const x = try a.alloc(f64, len);
    const f = try a.alloc(f32, len);
    for (x, f) |*d, *s| {
        s.* = prng.random().floatNorm(f32);
        d.* = s.*;
    }
    return .{ x, f };
}

fn adopted(t: *const Tensors) !resident.Resident {
    var weights = resident.Weights.init(testing.allocator);
    for (t.list.items) |e| {
        var sh: [3]c_int = undefined;
        for (sh[0..e.shape.len], e.shape) |*d, v| d.* = @intCast(v);
        try weights.put(e.name, mlx.mlx_array_new_data(e.bytes.ptr, &sh, @intCast(e.shape.len), if (e.dtype == .F32) .float32 else .uint32));
    }
    return .adopt(weights);
}

const bank_config = "{\"text_config\":{\"num_experts\":3,\"hidden_size\":512,\"moe_intermediate_size\":128}}";

fn opened(src: *const abi.Source) !abi.LoadCtx {
    var ctx: abi.LoadCtx = .{ .block_json = .of("{\"bits\":2,\"group_size\":64}"), .source = src, .stream = .{ .ctx = mlx.gpuStream().ctx }, .config_json = .of(bank_config) };
    try testing.expect(table.open(&ctx).isOk());
    return ctx;
}

test "quant oqh: a linear, and the halves of a joined gate and up, multiply as their float64 matrices" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const saved = device.device_override;
    defer device.device_override = saved;
    for (all_codes, [_]usize{ 640, 512, 1536, 128, 640, 1024, 768 }, [_]usize{ 16, 16, 16, 12, 8, 10, 8 }, 1..) |c, k, off_nax, seed| {
        const n = 256;
        var t = Tensors.init(a, 0);
        const m = try ref.Matrix.init(&t, "l.gate_up_proj", c, 0, n, k, @intCast(seed));
        var r = try adopted(&t);
        defer r.deinit();
        const src = r.source();
        var ctx = try opened(&src);
        defer table.close(&ctx);
        for ([_][]const u8{ "l.gate_up_proj", "l.gate_proj", "l.up_proj" }, [_]usize{ 0, 0, n / 2 }, [_]usize{ n, n / 2, n }) |name, lo, hi| {
            var w: abi.Weight = .{};
            try testing.expect(table.load_tensor(&ctx, .of(name), 0, &w).isOk());
            defer table.release(&w);
            for ([_]bool{ true, true, true, false, false }, [_]usize{ 1, 0, 1, 0, 1 }, 0..) |nax, past, step| {
                pinNax(nax);
                const last = if (nax) 16 else off_nax;
                const rows = if (step == 0) 1 else last + past;
                const x, const xf = try randomRows(a, rows * k, seed);
                const want = try a.alloc(f64, rows * (hi - lo));
                for (0..rows) |i| {
                    var y: [n]f64 = undefined;
                    try m.apply(0, x[i * k ..][0..k], &y);
                    @memcpy(want[i * (hi - lo) ..][0 .. hi - lo], y[lo..hi]);
                }
                const xa = mlx.mlx_array_new_data(xf.ptr, &[_]c_int{ 1, @intCast(rows), @intCast(k) }, 3, .float32);
                defer _ = mlx.mlx_array_free(xa);
                var got: abi.Array = .{};
                try testing.expect(table.matmul(&w, .{ .ctx = xa.ctx }, ctx.stream, &got).isOk());
                const off = try miss(got, want);
                errdefer std.debug.print("{s} {s} k {d}, {d} rows: {e}\n", .{ c.name, name, k, rows, off });
                try testing.expect(if (rows <= last) off < direct_miss else off > direct_miss and off < wide_miss);
            }
        }
        var none: abi.Weight = .{};
        try testing.expectEqualStrings("MissingWeight", table.load_tensor(&ctx, .of("other.up_proj"), 0, &none).why.slice());
    }
}

test "quant oqh: routed experts sum as their float64 matrices, straight from the codes and written out" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const e = 3;
    const d = 512;
    const inter = 128;
    var t = Tensors.init(a, 0);
    const gu = try ref.Matrix.init(&t, "b.gate_up_proj", all_codes[1], e, 2 * inter, d, 11);
    const down = try ref.Matrix.init(&t, "b.down_proj", all_codes[4], e, d, inter, 12);
    var r = try adopted(&t);
    defer r.deinit();
    const src = r.source();
    var ctx = try opened(&src);
    defer table.close(&ctx);
    var bank: [3]abi.Weight = @splat(.{});
    defer for (&bank) |*w| table.release(w);
    for (&bank, [_][]const u8{ "b.gate_proj", "b.up_proj", "b.down_proj" }) |*w, name| try testing.expect(table.load_bank(&ctx, .of(name), 0, w).isOk());
    const saved = device.device_override;
    defer device.device_override = saved;
    // Flash-Next serves 10 experts a token in bf16. Off NAX the t4 down takes the t2p5 gate and up along at 24 pairs.
    for ([_]usize{ 1, 5, 40, 12, 13, 4, 5 }, [_]usize{ 2, 2, 2, 2, 2, 10, 10 }, [_]mlx.mlx_dtype{ .float32, .float32, .float32, .float32, .float32, .bfloat16, .bfloat16 }) |rows, top, dt| for ([_]bool{ true, false }) |nax| {
        pinNax(nax);
        const last: usize = if (nax) 16 * e else 8 * e;
        const x, const xf = try randomRows(a, rows * d, rows);
        for (x, xf) |*v, *f| {
            f.* = @bitCast(@as(u32, @bitCast(f.* * 8)) & 0xffff0000); // exact in bf16
            v.* = f.*;
        }
        const inds = try a.alloc(u32, rows * top);
        const scores = try a.alloc(f32, rows * top);
        const want = try a.alloc(f64, rows * d);
        @memset(want, 0);
        for (inds, scores, 0..) |*ix, *s, p| {
            ix.* = @intCast((p * 7 + p / 2) % e);
            s.* = 0.25 + 0.5 * @as(f32, @floatFromInt(p % 2));
            var h: [2 * inter]f64 = undefined;
            try gu.apply(ix.*, x[p / top * d ..][0..d], &h);
            for (h[0..inter], h[inter..]) |*g, u| g.* = g.* / (1 + @exp(-g.*)) * u;
            var y: [d]f64 = undefined;
            try down.apply(ix.*, h[0..inter], &y);
            for (want[p / top * d ..][0..d], y) |*o, v| o.* += s.* * v;
        }
        const row_n: c_int = @intCast(rows);
        const top_n: c_int = @intCast(top);
        const x32 = mlx.mlx_array_new_data(xf.ptr, &[_]c_int{ 1, row_n, d }, 3, .float32);
        defer _ = mlx.mlx_array_free(x32);
        var xa = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xa);
        try mlx.check(mlx.mlx_astype(&xa, x32, dt, mlx.gpuStream()));
        const ia = mlx.mlx_array_new_data(inds.ptr, &[_]c_int{ 1, row_n, top_n }, 3, .uint32);
        defer _ = mlx.mlx_array_free(ia);
        const sa = mlx.mlx_array_new_data(scores.ptr, &[_]c_int{ 1, row_n, top_n }, 3, .float32);
        defer _ = mlx.mlx_array_free(sa);
        var got: abi.Array = .{};
        try testing.expect(table.swiglu.?(&bank[0], &bank[1], &bank[2], .{ .ctx = xa.ctx }, .{ .ctx = ia.ctx }, .{ .ctx = sa.ctx }, &.{}, ctx.stream, &got).isOk());
        try testing.expectEqual(dt, mlx.mlx_array_dtype(.{ .ctx = got.ctx }));
        const off = try miss(got, want);
        errdefer std.debug.print("{d} rows of {d}: {e}\n", .{ rows, top, off });
        try testing.expect(off < if (dt == .bfloat16) @as(f64, bf16_miss) else if (rows * top <= last) @as(f64, direct_miss) else wide_miss);
        if (dt == .float32) try testing.expectEqual(rows * top > last, off > direct_miss);
    };
}

test "quant oqh: a pack's experts count at the fewest rows of their codes, and a bank past the buffer pool at 16" {
    const Case = struct { json: []const u8, rows: u32 };
    for ([_]Case{
        .{ .json = "{}", .rows = 0 },
        .{ .json = "{\"omlx_oqh\":{\"version\":2}}", .rows = 8 },
        .{ .json = "{\"omlx_oqh\":{\"tensors\":{\"l.0.self_attn.o_proj\":{\"code\":\"t3\"}}}}", .rows = 8 },
        .{ .json = "{\"omlx_oqh\":{\"tensors\":{\"l.0.self_attn.o_proj\":{\"code\":\"t6\"},\"l.0.mlp.switch_mlp.down_proj\":{\"code\":\"t3\"}}}}", .rows = 16 },
        .{ .json = "{\"omlx_oqh\":{\"tensors\":{\"l.0.mlp.switch_mlp.down_proj\":{\"code\":\"t3p5\"},\"l.1.mlp.switch_mlp.down_proj\":{\"code\":\"t5\"}}}}", .rows = 10 },
    }) |c| {
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, c.json, .{});
        defer parsed.deinit();
        try testing.expectEqual(c.rows, codes_mod.expertRows(parsed.value.object));
    }
    // The smallest pool MLX is given, on a Mac of any size.
    const pool = @import("../../../mlx/state.zig").mlxCacheLimitBytes(1);
    try testing.expectEqual(pool, codes_mod.pooled_bytes);
    for ([_]u64{ pool, pool + 1 }, [_]u32{ 8, 16 }) |written, rows| {
        try testing.expectEqual(rows, codes_mod.directRows(8, written, false));
        try testing.expectEqual(16, codes_mod.directRows(8, written, true));
    }
}

test "quant oqh pack: a tensor that is not its matrix's or the config's shape is refused by its name" {
    const Case = struct { name: []const u8, shapes: [4][]const c_int, want: []const u8 };
    const cases = [_]Case{
        .{ .name = "m.gate_proj", .shapes = .{ &.{32}, &.{ 3, 256 }, &.{ 1, 16 }, &.{ 3, 2, 4 } }, .want = "tq_words" },
        .{ .name = "m.gate_proj", .shapes = .{ &.{ 3, 512, 32 }, &.{ 3, 512 }, &.{ 1, 16 }, &.{ 3, 4, 4 } }, .want = "tq_words" },
        .{ .name = "m.gate_proj", .shapes = .{ &.{ 3, 256, 32 }, &.{ 1, 256 }, &.{ 1, 16 }, &.{ 1, 2, 4 } }, .want = "tq_rscale" },
        .{ .name = "m.gate_proj", .shapes = .{ &.{ 3, 256, 32 }, &.{ 3, 256 }, &.{ 3, 1, 16 }, &.{ 3, 2, 4 } }, .want = "tq_isign" },
        .{ .name = "m.down_proj", .shapes = .{ &.{ 3, 512, 16 }, &.{ 3, 512 }, &.{ 3, 1, 8 }, &.{ 3, 4, 4 } }, .want = "tq_isign" },
        .{ .name = "m.down_proj", .shapes = .{ &.{ 3, 512, 16 }, &.{ 3, 512 }, &.{ 3, 2, 2 }, &.{ 3, 4, 4 } }, .want = "tq_isign" },
        .{ .name = "w.down_proj", .shapes = .{ &.{ 3, 512, 128 }, &.{ 3, 512 }, &.{ 3, 1, 32 }, &.{ 3, 4, 4 } }, .want = "tq_isign" },
        .{ .name = "l.o_proj", .shapes = .{ &.{ 256, 33 }, &.{256}, &.{ 1, 16 }, &.{ 2, 4 } }, .want = "tq_words" },
        .{ .name = "l.o_proj", .shapes = .{ &.{ 256, 24 }, &.{256}, &.{ 1, 12 }, &.{ 2, 4 } }, .want = "tq_isign" },
        .{ .name = "l.o_proj", .shapes = .{ &.{ 256, 512 }, &.{256}, &.{ 1, 256 }, &.{ 2, 4 } }, .want = "tq_isign" },
        .{ .name = "l.gate_proj", .shapes = .{ &.{ 128, 32 }, &.{128}, &.{ 1, 16 }, &.{ 1, 4 } }, .want = "tq_words" },
    };
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var wrong: usize = 0;
    for (cases, 0..) |c, i| {
        const base = if (!std.mem.endsWith(u8, c.name, ".gate_proj")) c.name else if (c.name[0] == 'm') "m.gate_up_proj" else "l.gate_up_proj";
        var weights = resident.Weights.init(testing.allocator);
        for ([_][]const u8{ "tq_words", "tq_rscale", "tq_isign", "tq_osign" }, c.shapes, [_]mlx.mlx_dtype{ .uint32, .float32, .uint32, .uint32 }) |leaf, sh, dt| {
            var x = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&x, sh.ptr, sh.len, dt, s));
            var nb: [64]u8 = undefined;
            try weights.put(try std.fmt.bufPrint(&nb, "{s}.{s}", .{ base, leaf }), x);
        }
        var r = resident.Resident.adopt(weights);
        defer r.deinit();
        const src = r.source();
        const ctx: abi.LoadCtx = .{ .block_json = .{}, .config_json = .of(if (c.name[0] == 'w') "{\"num_experts\":3,\"hidden_size\":512,\"moe_intermediate_size\":1024}" else bank_config), .source = &src, .stream = .{ .ctx = s.ctx } };
        var w: abi.Weight = .{};
        defer table.release(&w);
        const v = (if (c.name[0] != 'l') table.load_bank else table.load_tensor)(&ctx, .of(c.name), 0, &w);
        if (std.mem.indexOf(u8, v.why.slice(), c.want) != null) continue;
        wrong += 1;
        std.debug.print("case {d} {s}: {s} (want {s})\n", .{ i, c.name, if (v.isOk()) "loaded" else v.why.slice(), c.want });
    }
    try testing.expectEqual(0, wrong);
}
