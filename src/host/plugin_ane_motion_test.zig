//! `stella_gnm_motion` on this machine's Neural Engine against the same chunks through MLX, by way of its table. Here
//! and not beside the plugin: only the core tests link the Neural Engine's runtime.

const std = @import("std");
const abi = @import("../abi/media.zig");
const host_abi = @import("../abi/host.zig");
const mlx = @import("../mlx/ffi.zig");
const fixture = @import("../sdk/testing/fixture.zig");
const host_process = @import("../sdk/host_process.zig");
const http = @import("media_jobs/plugin/http.zig");
const motion = @import("../plugins/stella_gnm_motion/plugin.zig");
const noise = @import("../plugins/stella_gnm_motion/noise.zig");

const testing = std.testing;
const Chunk = struct { from: usize, to: usize, extra: []const u8 = "" };
/// 24 kHz: a young session, the chunks a page sends, and the end.
const plan = [_]Chunk{
    .{ .from = 0, .to = 9600 },
    .{ .from = 9600, .to = 28800 },
    .{ .from = 28800, .to = 48000 },
    .{ .from = 48000, .to = 67200 },
    .{ .from = 67200, .to = 86400 },
    .{ .from = 86400, .to = 86400, .extra = ",\"final\":true" },
};

fn body(buf: []u8, id: usize, extra: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{{\"session\":\"s{d}\",\"sample_rate\":24000,\"cfg\":1.75{s}}}", .{ id, extra });
}

const Taken = struct {
    a: std.mem.Allocator,
    v: abi.Verdict = .{},
    out: []u8 = &.{},
    calls: u32 = 0,

    fn take(ctx: *anyopaque, v: abi.Verdict, result: abi.Str) callconv(.c) void {
        const t: *Taken = @ptrCast(@alignCast(ctx));
        t.calls += 1;
        t.v = v;
        t.out = t.a.dupe(u8, result.slice()) catch unreachable;
    }
};

/// Session `id`'s frames, every chunk of `plan` beside the inference thread.
fn talk(e: *anyopaque, a: std.mem.Allocator, speech: []const f32, id: usize, out: *std.ArrayList(f32)) !void {
    for (plan) |c| {
        var buf: [128]u8 = undefined;
        const req: abi.Request = .{ .body = .of(try body(&buf, id, c.extra)), .inputs = .of(&.{abi.Str.of(std.mem.sliceAsBytes(speech[c.from..c.to]))}) };
        var t: Taken = .{ .a = a };
        try testing.expect(motion.table.beside.?(e, &req, &http.no_yield, &t, Taken.take));
        try testing.expect(t.v.isOk() and t.calls == 1);
        try out.appendSlice(a, @alignCast(std.mem.bytesAsSlice(f32, t.out[12..])));
    }
}

/// The machine's own table, whose runs fail while `failing`.
var failing: std.atomic.Value(bool) = .init(false);
var evaluate: @FieldType(host_abi.HostAne, "request_eval") = undefined;
fn failable(ctx: ?*anyopaque, r: *host_abi.AneRequest, err: [*]u8, err_len: usize) callconv(.c) bool {
    return !failing.load(.monotonic) and evaluate(ctx, r, err, err_len);
}

test "stella on the Neural Engine: a session's frames are MLX's, alone, eight at a time and after a failed run" {
    var table = (@import("plugin_ane.zig").table() orelse return error.SkipZigTest).*;
    evaluate = table.request_eval;
    table.request_eval = failable;
    if (mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cache = testing.tmpDir(.{});
    defer cache.cleanup();
    const env = @import("../env.zig");
    env.set(.MLX_SERVE_ANE_CACHE_DIR, try cache.dir.realPathFileAlloc(testing.io, ".", a));
    defer env.unset(.MLX_SERVE_ANE_CACHE_DIR);

    const fx = try motion.aneFixture(a);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for (fx.files) |f| try tmp.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
    var host: host_process.Builtin = undefined;
    host.init(.{ .allocator = testing.allocator, .ane = &table });
    defer host.deinit();
    const mem: fixture.MemDir = .{ .files = fx.files };
    var why: abi.Verdict = .{};
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const e = motion.table.load(&.{ .model_dir = .of(try tmp.dir.realPathFileAlloc(testing.io, ".", a)), .dir = &mem.packDir(), .stream = .{ .ctx = s.ctx }, .host = host.host() }, &why) orelse return error.LoadFailed;
    defer motion.table.unload(e);

    const speech = try a.alloc(f32, 86400);
    noise.normal(7, speech);
    for (speech, 0..) |*x, i| {
        const t = @as(f32, @floatFromInt(i)) / 24000;
        x.* = 0.1 * (1 + @sin(9 * t)) * (@sin(1100 * t) + 0.4 * @sin(5200 * t) + 0.2 * x.*);
    }

    // The programs load beside the plugin; MLX serves until they are there.
    var buf: [128]u8 = undefined;
    const probe: abi.Request = .{ .body = .of(try body(&buf, 99, ",\"final\":true")), .inputs = .of(&.{abi.Str{}}) };
    var t: Taken = .{ .a = a };
    const began = std.Io.Timestamp.now(testing.io, .boot);
    while (!motion.table.beside.?(e, &probe, &http.no_yield, &t, Taken.take)) {
        if (began.untilNow(testing.io, .boot).toSeconds() > 60) return error.NeverLoaded;
        try std.Io.sleep(testing.io, .fromMilliseconds(5), .boot);
    }

    var want: std.ArrayList(f32) = .empty;
    var by_fourth: usize = 0;
    for (plan, 0..) |c, i| {
        const req: abi.Request = .{ .body = .of(try body(&buf, 0, c.extra)), .inputs = .of(&.{abi.Str.of(std.mem.sliceAsBytes(speech[c.from..c.to]))}) };
        const v = motion.table.step(e, &req, &http.no_yield);
        try testing.expect(v.isOk());
        var out: abi.Str = .{};
        try testing.expect(motion.table.encode(e, &out).isOk());
        try want.appendSlice(a, @alignCast(std.mem.bytesAsSlice(f32, try a.dupe(u8, out.slice()[12..]))));
        if (i == 3) by_fourth = want.items.len / 6;
    }
    var alone: std.ArrayList(f32) = .empty;
    try talk(e, a, speech, 1, &alone);
    try testing.expectEqual(@as(usize, 108 * 6), want.items.len);
    try testing.expectEqual(want.items.len, alone.items.len);
    var worst: f32 = 0;
    var square: f32 = 0;
    for (want.items, alone.items) |w, g| {
        worst = @max(worst, @abs(w - g));
        square += w * w;
    }
    const size = @sqrt(square / @as(f32, @floatFromInt(want.items.len)));
    std.debug.print("  stella on the Neural Engine: worst difference {d:.4}, typical value {d:.3}\n", .{ worst, size });
    try testing.expect(size > 0.1 and worst < 0.03 * size);

    // A whole reply in one request comes back whole.
    const reply: abi.Request = .{ .body = .of(try body(&buf, 60, ",\"reset\":true,\"final\":true")), .inputs = .of(&.{abi.Str.of(std.mem.sliceAsBytes(speech))}) };
    try testing.expect(motion.table.beside.?(e, &reply, &http.no_yield, &t, Taken.take));
    try testing.expect(t.v.isOk());
    try testing.expectEqual(want.items.len, (t.out.len - 12) / 4);

    // A step count the program was not built for stays with MLX.
    const other: abi.Request = .{ .body = .of("{\"session\":\"x\",\"steps\":2}"), .inputs = probe.inputs };
    try testing.expect(!motion.table.beside.?(e, &other, &http.no_yield, &t, Taken.take));

    var outs: [8]std.ArrayList(f32) = @splat(.empty);
    var threads: [outs.len]std.Thread = undefined;
    const Run = struct {
        fn run(engine: *anyopaque, x: []const f32, id: usize, out: *std.ArrayList(f32)) void {
            var own = std.heap.ArenaAllocator.init(std.heap.c_allocator);
            defer own.deinit();
            var mine: std.ArrayList(f32) = .empty;
            talk(engine, own.allocator(), x, id, &mine) catch return;
            out.appendSlice(std.heap.c_allocator, mine.items) catch return;
        }
    };
    for (&threads, &outs, 2..) |*th, *out, id| th.* = try std.Thread.spawn(.{}, Run.run, .{ e, speech, id, out });
    for (threads) |th| th.join();
    defer for (&outs) |*o| o.deinit(std.heap.c_allocator);
    for (outs) |o| try testing.expectEqualSlices(f32, alone.items, o.items);

    // The Neural Engine fails on the third chunk: MLX's next answer starts where the second ended, its own frames and the missing.
    var got: usize = 0;
    for (plan[0..4], 0..) |c, i| {
        const req: abi.Request = .{ .body = .of(try body(&buf, 50, "")), .inputs = .of(&.{abi.Str.of(std.mem.sliceAsBytes(speech[c.from..c.to]))}) };
        failing.store(i == 2, .monotonic);
        if (i < 3) {
            try testing.expect(motion.table.beside.?(e, &req, &http.no_yield, &t, Taken.take));
            try testing.expectEqual(if (i < 2) abi.Verdict.Code.ok else .failed, t.v.code);
            if (i < 2) got += (t.out.len - 12) / 24;
            continue;
        }
        try testing.expect(!motion.table.beside.?(e, &req, &http.no_yield, &t, Taken.take));
        try testing.expect(motion.table.step(e, &req, &http.no_yield).isOk());
        var out: abi.Str = .{};
        try testing.expect(motion.table.encode(e, &out).isOk());
        try testing.expectEqual(@as(u32, @intCast(got)), std.mem.readInt(u32, out.slice()[4..8], .little));
        got += (out.len - 12) / 24;
        try testing.expectEqual(by_fourth, got);
    }
}
