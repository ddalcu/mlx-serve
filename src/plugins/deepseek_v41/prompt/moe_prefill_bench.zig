//! Opt-in resident TP=2-rank prefill comparison; includes host planning and the served combine.
const std = @import("std");
const d = @import("../deepseek_v41.zig");
const mlx = @import("../../../mlx/ffi.zig");
const simd = @import("moe_simd.zig");
const amx_mod = @import("moe_amx.zig");
const decode = @import("../decode/decode.zig");
const fixture = @import("../decode/fixture.zig");
const iou = @import("../../../sdk/util/io_util.zig");

const Pair = struct {
    expert: u32,
    token: u32,
    original: u32,

    fn less(_: void, a: Pair, b: Pair) bool {
        return if (a.expert == b.expert) a.original < b.original else a.expert < b.expert;
    }
};

test "dsv41 prefill ubench: GPU tiles versus CPU planner versus AMX" {
    if (!decode.ubenchOn() or !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !simd.available())
        return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const fx = try fixture.Fixture.init(a, .{
        .lo = 20,
        .hi = 21,
        .experts = 384,
        .ctx = 0,
        .experts_fp4 = true,
        .fused = true,
        .tp = .{ .rank = 0, .size = 2 },
    });
    defer fx.deinit();
    const layer = fx.layer(20);
    const hidden: usize = fx.m.cfg.hidden_size;
    const kernels = try simd.Kernels.init();
    defer kernels.deinit();
    const amx = (try amx_mod.MoeAmx.init(a, mlx.gpuStream(), hidden, 0, 0)) orelse return error.SkipZigTest;
    defer amx.deinit();
    const names = [_][]const u8{ "gpu-auto", "cpu-tiles-bm48", "gpu-amx-auto" };

    for ([_]usize{ 2048, 8192 }) |tokens| {
        for ([_]bool{ false, true }) |hot| {
            var inputs = d.Scope.init(a, mlx.gpuStream());
            defer inputs.deinit();
            const pairs = tokens * 6;
            const route = try a.alloc(Pair, pairs);
            defer a.free(route);
            var rng = std.Random.DefaultPrng.init(751 + tokens + @as(usize, @intFromBool(hot)));
            for (0..tokens) |row| {
                var picked: [6]u32 = undefined;
                for (0..6) |j| {
                    while (true) {
                        const e = rng.random().uintLessThan(u32, if (hot and j < 3) 12 else 384);
                        if (std.mem.indexOfScalar(u32, picked[0..j], e) != null) continue;
                        picked[j] = e;
                        route[row * 6 + j] = .{ .expert = e, .token = @intCast(row), .original = @intCast(row * 6 + j) };
                        break;
                    }
                }
            }
            std.mem.sort(Pair, route, {}, Pair.less);
            const rows = try a.alloc(u32, pairs);
            defer a.free(rows);
            const ids = try a.alloc(u32, pairs);
            defer a.free(ids);
            const inverse = try a.alloc(u32, pairs);
            defer a.free(inverse);
            for (route, 0..) |p, i| {
                rows[i] = p.token;
                ids[i] = p.expert;
                inverse[p.original] = @intCast(i);
            }
            const shape = [_]c_int{@intCast(pairs)};
            const r = try inputs.keep(mlx.mlx_array_new_data(rows.ptr, &shape, 1, .uint32));
            const s = try inputs.keep(mlx.mlx_array_new_data(ids.ptr, &shape, 1, .uint32));
            const inv = try inputs.keep(mlx.mlx_array_new_data(inverse.ptr, &shape, 1, .uint32));
            const x = try inputs.keep(try fx.normal(&.{ @intCast(tokens), 1, @intCast(hidden) }, .bfloat16, 0, 1));
            const weights = try a.alloc(f32, pairs);
            defer a.free(weights);
            @memset(weights, 1.0 / 6.0);
            const w = try inputs.keep(mlx.mlx_array_new_data(weights.ptr, &shape, 1, .float32));
            const shared = try inputs.zeros(&.{ @intCast(tokens), @intCast(hidden) }, .bfloat16);
            try d.evalAll(&.{ x, r, s, inv, w, shared });
            var samples: [3][5]f64 = undefined;
            var reference: ?[]f32 = null;
            defer if (reference) |ref| a.free(ref);
            var amx_pairs: usize = 0;
            for (0..7) |rep| {
                for (0..3) |offset| {
                    const arm = if (rep % 2 == 0) offset else 2 - offset;
                    var sc = d.Scope.init(a, mlx.gpuStream());
                    defer sc.deinit();
                    const worker: ?*amx_mod.MoeAmx = if (arm == 0) null else amx;
                    const begin = iou.nowUsMonotonic(io);
                    const job = (try simd.startAsync(&sc, kernels, worker, &layer.experts, x, r, s, w, fx.m.cfg.dsv4_swiglu_limit, if (arm == 1) 48 else null)) orelse return error.Declined;
                    try simd.waitAsync(worker, job);
                    const out = (try simd.combineSplit(&sc, kernels, job, inv, shared, @intCast(tokens), @intCast(hidden), 6)) orelse return error.Declined;
                    try d.evalAll(&.{out});
                    const elapsed: f64 = @floatFromInt(iou.nowUsMonotonic(io) - begin);
                    if (rep >= 2) samples[arm][rep - 2] = elapsed;
                    if (arm == 2) {
                        try std.testing.expect(job.used_amx);
                        amx_pairs = job.tail_pairs;
                    }
                    if (rep == 0) {
                        const values = try d.hostF32(out);
                        if (arm == 0) {
                            reference = values;
                        } else {
                            defer a.free(values);
                            for (values) |v| try std.testing.expect(std.math.isFinite(v));
                            const err = decode.relRms(values, reference.?);
                            std.debug.print("[prefill-ubench] parity rows={d} hot={} arm={s} rel_rms={e:.3}\n", .{ tokens, hot, names[arm], err });
                            try std.testing.expect(err < 0.02);
                        }
                    }
                }
            }
            for (&samples, 0..) |*times, arm| {
                std.mem.sort(f64, times, {}, std.sort.asc(f64));
                std.debug.print("[prefill-ubench] rows={d} hot={} arm={s} median_ms={d:.3} min_ms={d:.3} max_ms={d:.3} amx_pairs={d}/{d}\n", .{
                    tokens,                         hot,   names[arm], times[2] / 1000, times[0] / 1000, times[4] / 1000,
                    if (arm == 2) amx_pairs else 0, pairs,
                });
            }
        }
    }
}
