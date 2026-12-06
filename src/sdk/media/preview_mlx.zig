//! Shared MLX → Latent2RGB JPEG bridge for per-step image denoise previews.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const log = @import("../util/log.zig");
const preview = @import("preview.zig");
const sdk_progress = @import("progress.zig");

/// Predicted clean latent `x0` after an Euler flow step `x_next = x + v * (sigma_next - sigma)`.
/// Returns a graph-owned float32 array.
pub fn predictedClean(g: *ops.Graph, x_next: ops.Array, v: ops.Array, sigma_next: f32) !ops.Array {
    var sg = g.scope();
    defer sg.deinit();
    const xf = try sg.astype(x_next, .float32);
    if (sigma_next == 0.0) return g.keep(xf);
    const vf = try sg.astype(v, .float32);
    const s_next = try sg.scalar(sigma_next, .float32);
    return g.keep(try sg.sub(xf, try sg.mul(vf, s_next)));
}

/// Pass-through unpacker for callers whose clean latent `x0` is already `[1, C, H, W]` or `[1, C, T, H, W]`.
pub fn identity(_: *ops.Graph, x0: ops.Array, _: void) !ops.Array {
    return x0;
}

/// Shared per-step preview emitter: predicts `x0` when `v` is provided, unpacks via `toNchw`,
/// encodes a Latent2RGB JPEG, and always emits progress (falling back to `p.emit` on disabled or error).
pub fn step(
    p: sdk_progress.Progress,
    g: *const ops.Graph,
    x_next: ops.Array,
    v: ?ops.Array,
    sigma_next: f32,
    map: preview.Map,
    ctx: anytype,
    comptime toNchw: anytype,
    stage: []const u8,
    step_num: u32,
    total: u32,
) void {
    if (!p.wantsPreview()) {
        p.emit(stage, step_num, total);
        return;
    }
    const enc = renderStep(g, x_next, v, sigma_next, map, ctx, toNchw, p.preview_opts) catch |err| {
        log.warn("[preview] {s} step {d}/{d} failed: {any}\n", .{ map.name, step_num, total, err });
        p.emit(stage, step_num, total);
        return;
    };
    defer g.a.free(enc.jpeg);
    p.emitPreview(stage, step_num, total, enc);
}

fn renderStep(
    g: *const ops.Graph,
    x_next: ops.Array,
    v: ?ops.Array,
    sigma_next: f32,
    map: preview.Map,
    ctx: anytype,
    comptime toNchw: anytype,
    opts: preview.Opts,
) !preview.Encoded {
    var pg = g.scope();
    defer pg.deinit();
    const x0 = if (v) |vel| try predictedClean(&pg, x_next, vel, sigma_next) else x_next;
    const lat = try toNchw(&pg, x0, ctx);
    return encodeLatent(&pg, map, lat, opts);
}

/// Encode `[1, C, H, W]` or `[1, C, T, H, W]` predicted clean latent `x0` into a JPEG preview and
/// emit it on `p`. Returns `true` when emitted, `false` when disabled or invalid so callers fall
/// back to `p.emit(stage, step, total)`.
pub fn emitImage2d(
    allocator: std.mem.Allocator,
    p: sdk_progress.Progress,
    map: preview.Map,
    x0_nchw: ops.Array,
    stage: []const u8,
    step_num: u32,
    total: u32,
    s: mlx.mlx_stream,
) bool {
    if (!p.wantsPreview()) return false;
    var g = ops.Graph.init(allocator, s);
    defer g.deinit();
    const enc = encodeLatent(&g, map, x0_nchw, p.preview_opts) catch |err| {
        log.warn("[preview] failed to encode {s} step preview: {any}\n", .{ map.name, err });
        return false;
    };
    defer allocator.free(enc.jpeg);
    p.emitPreview(stage, step_num, total, enc);
    return true;
}

fn encodeLatent(
    g: *ops.Graph,
    map: preview.Map,
    lat: ops.Array,
    opts: preview.Opts,
) !preview.Encoded {
    const ndim = mlx.mlx_array_ndim(lat);
    const sh = mlx.mlx_array_shape(lat);
    var c_dim: c_int = 0;
    var t_dim: c_int = 1;
    var h_dim: c_int = 0;
    var w_dim: c_int = 0;
    if (ndim == 4 and sh[0] == 1) {
        c_dim = sh[1];
        h_dim = sh[2];
        w_dim = sh[3];
    } else if (ndim == 5 and sh[0] == 1) {
        c_dim = sh[1];
        t_dim = sh[2];
        h_dim = sh[3];
        w_dim = sh[4];
    } else {
        return error.UnsupportedLatentShape;
    }
    if (c_dim != @as(c_int, @intCast(map.channels())) or t_dim <= 0 or h_dim <= 0 or w_dim <= 0) {
        return error.LatentChannelMismatch;
    }
    const c: u32 = @intCast(c_dim);
    const t: u32 = @intCast(t_dim);
    const h: u32 = @intCast(h_dim);
    const w: u32 = @intCast(w_dim);

    const f32_arr = if (mlx.mlx_array_dtype(lat) == .float32) lat else try g.astype(lat, .float32);
    const contig = try g.contiguous(f32_arr);
    try mlx.check(mlx.mlx_array_eval(contig));
    const n: usize = @as(usize, c) * @as(usize, t) * @as(usize, h) * @as(usize, w);
    const raw = mlx.mlx_array_data_float32(contig) orelse return error.NoPreviewData;
    return preview.jpegFromLatent(g.a, map, raw[0..n], t, h, w, opts, true);
}

// ── tests ──

const testing = std.testing;

test "preview_mlx predictedClean recovers x0 at sigma_next > 0 and sigma_next == 0" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = ops.Graph.init(a, s);
    defer g.deinit();

    const x0_data = [_]f32{ 0.25, -0.5, 1.0, -1.25 };
    const v_data = [_]f32{ 0.5, 0.25, -0.5, 1.5 };
    const sigma: f32 = 0.8;
    const sigma_next: f32 = 0.4;
    var x_next_data: [4]f32 = undefined;
    for (0..4) |i| {
        const x_curr = x0_data[i] + sigma * v_data[i];
        x_next_data[i] = x_curr + (sigma_next - sigma) * v_data[i];
    }

    const x_next = try g.adopt(mlx.mlx_array_new_data(&x_next_data, &.{ 1, 4 }, 2, .float32));
    const v = try g.adopt(mlx.mlx_array_new_data(&v_data, &.{ 1, 4 }, 2, .float32));

    const rec = try predictedClean(&g, x_next, v, sigma_next);
    try mlx.check(mlx.mlx_array_eval(rec));
    const got = mlx.mlx_array_data_float32(rec).?;
    for (x0_data, 0..) |want, i| try testing.expectApproxEqAbs(want, got[i], 1e-5);

    const rec_zero = try predictedClean(&g, x_next, v, 0.0);
    try mlx.check(mlx.mlx_array_eval(rec_zero));
    const got_zero = mlx.mlx_array_data_float32(rec_zero).?;
    for (x_next_data, 0..) |want, i| try testing.expectApproxEqAbs(want, got_zero[i], 1e-5);
}

test "preview_mlx emitImage2d encodes JPEG on 4D and 5D latents and skips when disabled" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const State = struct {
        alloc: std.mem.Allocator,
        count: u32 = 0,
        last_w: u32 = 0,
        last_h: u32 = 0,
        last_step: u32 = 0,
        last_total: u32 = 0,
        plain_count: u32 = 0,
        first_bytes: [2]u8 = .{ 0, 0 },

        fn onPlain(ctx: ?*anyopaque, _: []const u8, _: u32, _: u32) void {
            const st: *@This() = @ptrCast(@alignCast(ctx.?));
            st.plain_count += 1;
        }
        fn onPreview(ctx: ?*anyopaque, _: []const u8, step_num: u32, total: u32, frame: preview.Encoded) void {
            const st: *@This() = @ptrCast(@alignCast(ctx.?));
            st.count += 1;
            st.last_w = frame.w;
            st.last_h = frame.h;
            st.last_step = step_num;
            st.last_total = total;
            if (frame.jpeg.len >= 2) st.first_bytes = .{ frame.jpeg[0], frame.jpeg[1] };
        }
    };

    const c = preview.wan21.channels();
    const h: u32 = 8;
    const w: u32 = 12;
    const buf = try a.alloc(f32, @as(usize, c) * h * w);
    defer a.free(buf);
    for (buf, 0..) |*slot, i| slot.* = @as(f32, @floatFromInt(@as(u32, @intCast(i % 17)))) * 0.05;

    var g = ops.Graph.init(a, s);
    defer g.deinit();
    const arr4 = try g.adopt(mlx.mlx_array_new_data(buf.ptr, &.{ 1, @intCast(c), @intCast(h), @intCast(w) }, 4, .float32));
    const arr5 = try g.adopt(mlx.mlx_array_new_data(buf.ptr, &.{ 1, @intCast(c), 1, @intCast(h), @intCast(w) }, 5, .float32));

    var st = State{ .alloc = a };
    const off: sdk_progress.Progress = .{ .ctx = &st, .cb = State.onPlain };
    try testing.expect(!emitImage2d(a, off, preview.wan21, arr4, "Generating", 1, 4, s));
    try testing.expectEqual(@as(u32, 0), st.count);

    const on: sdk_progress.Progress = .{
        .ctx = &st,
        .cb = State.onPlain,
        .preview_cb = State.onPreview,
        .preview_opts = .{ .enabled = true, .max_side = 0 },
    };
    try testing.expect(emitImage2d(a, on, preview.wan21, arr4, "Generating", 2, 4, s));
    try testing.expect(emitImage2d(a, on, preview.wan21, arr5, "Generating", 3, 4, s));
    try testing.expectEqual(@as(u32, 2), st.count);
    try testing.expectEqual(@as(u32, 0), st.plain_count);
    try testing.expectEqual(w, st.last_w);
    try testing.expectEqual(h, st.last_h);
    try testing.expectEqual(@as(u32, 3), st.last_step);
    try testing.expectEqual(@as(u32, 4), st.last_total);
    try testing.expectEqualSlices(u8, &.{ 0xFF, 0xD8 }, &st.first_bytes);
}

test "preview_mlx step emits plain when disabled, unpacks via ctx with or without v, and falls back on errors" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const State = struct {
        plain_count: u32 = 0,
        preview_count: u32 = 0,
        last_w: u32 = 0,
        last_h: u32 = 0,
        first_bytes: [2]u8 = .{ 0, 0 },

        fn onPlain(ctx: ?*anyopaque, _: []const u8, _: u32, _: u32) void {
            const st: *@This() = @ptrCast(@alignCast(ctx.?));
            st.plain_count += 1;
        }
        fn onPreview(ctx: ?*anyopaque, _: []const u8, _: u32, _: u32, frame: preview.Encoded) void {
            const st: *@This() = @ptrCast(@alignCast(ctx.?));
            st.preview_count += 1;
            st.last_w = frame.w;
            st.last_h = frame.h;
            if (frame.jpeg.len >= 2) st.first_bytes = .{ frame.jpeg[0], frame.jpeg[1] };
        }
    };

    const Unpack = struct {
        called: bool = false,
        fail: bool = false,
        h: c_int,
        w: c_int,
        c: c_int,

        fn run(pg: *ops.Graph, x0: ops.Array, self: *@This()) !ops.Array {
            self.called = true;
            if (self.fail) return error.MockUnpackFailed;
            return pg.transpose(try pg.reshape(x0, &.{ 1, self.h, self.w, self.c }), &.{ 0, 3, 1, 2 });
        }
    };

    const c = preview.wan21.channels();
    const h: u32 = 6;
    const w: u32 = 8;
    const n: usize = @as(usize, c) * h * w;
    const buf = try a.alloc(f32, n);
    defer a.free(buf);
    for (buf, 0..) |*slot, i| slot.* = @as(f32, @floatFromInt(@as(u32, @intCast(i % 13)))) * 0.04;

    var g = ops.Graph.init(a, s);
    defer g.deinit();
    const flat = try g.adopt(mlx.mlx_array_new_data(buf.ptr, &.{ 1, @intCast(h * w), @intCast(c) }, 3, .float32));
    const v = try g.adopt(mlx.mlx_array_new_data(buf.ptr, &.{ 1, @intCast(h * w), @intCast(c) }, 3, .float32));
    const nchw = try g.adopt(mlx.mlx_array_new_data(buf.ptr, &.{ 1, @intCast(c), @intCast(h), @intCast(w) }, 4, .float32));

    var st = State{};
    const off: sdk_progress.Progress = .{ .ctx = &st, .cb = State.onPlain };
    var ctx_off = Unpack{ .h = @intCast(h), .w = @intCast(w), .c = @intCast(c) };
    step(off, &g, flat, v, 0.5, preview.wan21, &ctx_off, Unpack.run, "Generating", 1, 4);
    try testing.expect(!ctx_off.called);
    try testing.expectEqual(@as(u32, 1), st.plain_count);
    try testing.expectEqual(@as(u32, 0), st.preview_count);

    const on: sdk_progress.Progress = .{
        .ctx = &st,
        .cb = State.onPlain,
        .preview_cb = State.onPreview,
        .preview_opts = .{ .enabled = true, .max_side = 0 },
    };

    var ctx_ok = Unpack{ .h = @intCast(h), .w = @intCast(w), .c = @intCast(c) };
    step(on, &g, flat, v, 0.5, preview.wan21, &ctx_ok, Unpack.run, "Generating", 2, 4);
    try testing.expect(ctx_ok.called);
    try testing.expectEqual(@as(u32, 1), st.plain_count);
    try testing.expectEqual(@as(u32, 1), st.preview_count);
    try testing.expectEqual(w, st.last_w);
    try testing.expectEqual(h, st.last_h);
    try testing.expectEqualSlices(u8, &.{ 0xFF, 0xD8 }, &st.first_bytes);

    step(on, &g, nchw, null, 0.0, preview.wan21, {}, identity, "Generating", 3, 4);
    try testing.expectEqual(@as(u32, 1), st.plain_count);
    try testing.expectEqual(@as(u32, 2), st.preview_count);

    var ctx_fail = Unpack{ .fail = true, .h = @intCast(h), .w = @intCast(w), .c = @intCast(c) };
    step(on, &g, flat, v, 0.5, preview.wan21, &ctx_fail, Unpack.run, "Generating", 4, 4);
    try testing.expect(ctx_fail.called);
    try testing.expectEqual(@as(u32, 2), st.plain_count);
    try testing.expectEqual(@as(u32, 2), st.preview_count);

    // Channel mismatch (wan21 has 16 channels, flux2 expects 32) falls back to plain progress.
    step(on, &g, nchw, null, 0.0, preview.flux2, {}, identity, "Generating", 4, 4);
    try testing.expectEqual(@as(u32, 3), st.plain_count);
    try testing.expectEqual(@as(u32, 2), st.preview_count);
}
