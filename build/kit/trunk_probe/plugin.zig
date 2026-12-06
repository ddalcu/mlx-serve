//! A kit check, not an example (`checks/trunk_probe`): a media plugin built from the staged kit whose load runs the
//! pack's trunk through the model table the host serves it with (`Host.model_claimant`, `Trunk.parseVia`), reads a
//! prompt both ways (`Forward.bidirectional`) and loads only when a changed last token moved row 0. Its own dylib
//! holds no model table, so `plugins/qwen3_5/bidirectional_test.zig` shows the table arriving through the host. It
//! serves nothing.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.media;
const mlx = kit.mlx;
const Trunk = kit.bases.trunk.Trunk;
pub const config = @import("config.zig");

pub const version = "0.1.0";

pub const plugin = kit.sdk.Plugin{
    .name = "_trunk_probe",
    .kind = .media,
    .claims = &config.model_types,
};

pub const table = abi.MediaTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .required_file = abi.Str.of("config.json"),
    .modality = .decision,
    .caps = &config.caps,
    .bill_load = &config.billLoad,
    .bill_request = &config.billRequest,
    .load = &load,
    .unload = &unload,
    .step = &step,
    .encode = &encode,
};

const gpa = std.heap.c_allocator;

fn load(ctx: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    const moved = probe(ctx) catch |e| {
        out.* = abi.Verdict.named(.unsupported, @errorName(e));
        return null;
    };
    if (!moved) {
        out.* = abi.Verdict.refuse(.failed, "_trunk_probe: row 0 did not see the last token");
        return null;
    }
    return gpa.create(u8) catch {
        out.* = abi.Verdict.refuse(.failed, "_trunk_probe: out of memory");
        return null;
    };
}

/// Whether row 0 of a 16-token prompt read both ways changes with its last token.
fn probe(ctx: *const abi.LoadCtx) !bool {
    const io = std.Io.Threaded.global_single_threaded.io();
    const host = ctx.host orelse return error.NoHost;
    const dir = ctx.model_dir.slice();
    var t = try Trunk.parseVia(io, gpa, dir, host, "{}");
    var loaded = false;
    defer t.close(loaded);
    try t.load(io, gpa, dir, .{ .ctx = ctx.stream.ctx }, null);
    loaded = true;
    var ids: [16]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(40 + 7 * i);
    const first = try rowZero(&t, &ids);
    ids[15] += 1;
    return first != try rowZero(&t, &ids);
}

fn rowZero(t: *Trunk, ids: []const u32) !f32 {
    var cache = try kit.bases.trunk.Cache.init(gpa, t.parsed.shell.num_hidden_layers);
    defer cache.deinit();
    const shape = [_]c_int{ 1, @intCast(ids.len) };
    const arr = mlx.mlx_array_new_data(ids.ptr, &shape, 2, .uint32);
    defer _ = mlx.mlx_array_free(arr);
    const h = try t.forward(&cache, arr, .{ .bidirectional = true });
    defer _ = mlx.mlx_array_free(h);
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, h, .float32, t.s));
    try mlx.check(mlx.mlx_array_eval(f));
    const data = mlx.mlx_array_data_float32(f) orelse return error.MlxError;
    return data[0];
}

fn unload(h: *anyopaque) callconv(.c) void {
    gpa.destroy(@as(*u8, @ptrCast(h)));
}

fn step(_: *anyopaque, _: *const abi.Request, _: *const abi.Progress) callconv(.c) abi.Verdict {
    return abi.Verdict.refuse(.unsupported, "_trunk_probe: serves nothing");
}

fn encode(_: *anyopaque, _: *abi.Str) callconv(.c) abi.Verdict {
    return abi.Verdict.refuse(.unsupported, "_trunk_probe: serves nothing");
}

pub fn conformanceFixture(_: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    return .{ .files = &.{} };
}
