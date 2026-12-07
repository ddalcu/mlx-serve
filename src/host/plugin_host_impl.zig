//! The server's `Host` table: the process's table (`sdk/host_process.zig`, its one builder) with what only the server
//! has: `--metrics`' counters, the Neural Engine (`plugin_ane.zig`) and the model table that serves a pack
//! (`model_claimant`).

const std = @import("std");
const abi = @import("../abi/host.zig");
const table = @import("../sdk/host_process.zig");
const metrics = @import("metrics/metrics.zig");

/// The table's options in the server: `m` = `--metrics` (null = off).
pub fn options(allocator: std.mem.Allocator, m: ?*metrics.Metrics) table.Options {
    return .{
        .allocator = allocator,
        .counter = if (m != null) &counter else null,
        .counter_ctx = m,
        .ane = @import("plugin_ane.zig").table(),
        .model_claimant = modelClaimant,
    };
}

/// The process's `Host` table with the server's parts, published at the server's start, before any plugin code runs.
pub fn processHost() *const abi.Host {
    return table.install(options(std.heap.c_allocator, null));
}

/// The model table serving a pack: a loaded outside plugin's that wins it, else the built-in that claims it.
fn modelClaimant(_: ?*anyopaque, model_type: abi.Str, config_json: abi.Str, dir: *const @import("../abi/common.zig").PackDir) callconv(.c) ?*const @import("../abi/plugin.zig").ModelTable {
    return @import("plugins/loader.zig").modelClaimant(model_type.slice(), config_json.slice(), dir);
}

fn counter(ctx: ?*anyopaque, name: []const u8) ?*u64 {
    const m: *metrics.Metrics = @ptrCast(@alignCast(ctx.?));
    const info = @typeInfo(metrics.Metrics).@"struct";
    inline for (info.field_names, info.field_types) |f, T| {
        if (T == metrics.Counter and std.mem.eql(u8, f, name)) return &@field(m, f).value.raw;
    }
    return null;
}

const testing = std.testing;
const sdk = @import("../sdk/host.zig");

test {
    _ = table;
    _ = @import("no_globals.zig");
    // HostGpu.alias's GPU checks (behind _GPU_WINDOW_LOCKED) and command_buffer_limits' round trip.
    _ = @import("host_gpu_alias_test.zig");
}

// Bar: a process with no server (a plugin's own test executable) gets the server's answer from every facility but the
// server's own (`ane`, `model_claimant`): `format_claimant` names the same table for an Inkling 2 pack's blocks and each
// built-in format's.
test "process host: a serverless process's table answers format_claimant and every facility but the server's own as the server's does" {
    const u = table.Unbuilt.init();
    defer u.restore();
    const bare = try table.process();
    var server: table.Builtin = undefined;
    server.init(options(testing.allocator, null));
    defer server.deinit();
    const s = server.host();

    inline for (@typeInfo(abi.Host).@"struct".field_names) |name| {
        const server_only = comptime std.mem.eql(u8, name, "ctx") or std.mem.eql(u8, name, "ane") or std.mem.eql(u8, name, "model_claimant");
        if (!server_only and @field(bare.*, name) != @field(s.*, name)) {
            std.debug.print("Host.{s} differs in a serverless process\n", .{name});
            return error.FacilityDiffers;
        }
    }
    const want = abi.formatClaimantOf(s).?;
    const got = abi.formatClaimantOf(bare) orelse return error.NoFormatClaimant;
    const cases = [_][2][]const u8{
        .{ "{\"group_size\":16,\"bits\":4,\"mode\":\"nvfp4\"}", "{}" }, // Inkling 2: routed experts
        .{ "{\"group_size\":32,\"bits\":8,\"mode\":\"mxfp8\"}", "{}" }, // Inkling 2: the rest
        .{ "{\"bits\":4,\"group_size\":64}", "{}" },
        .{ "{\"quant_method\":\"fp8\",\"weight_block_size\":[128,128]}", "{}" },
        .{ "{\"bits\":2,\"group_size\":128}", "{\"modules\":[{\"path\":\"lm_head\",\"block\":1024}]}" },
        .{ "{\"group_size\":32,\"bits\":4,\"mode\":\"gguf\"}", "{}" },
        .{ "{}", "{}" },
    };
    for (cases) |c| try testing.expectEqual(want(s.ctx, .of(c[0]), .of(c[1])).?, got(bare.ctx, .of(c[0]), .of(c[1])).?);
    try testing.expectEqualStrings("nvfp4", got(bare.ctx, .of(cases[0][0]), .of("{}")).?.name.slice());
    try testing.expectEqualStrings("mxfp8", got(bare.ctx, .of(cases[1][0]), .of("{}")).?.name.slice());
}

// Bar: the server's start puts its parts into the process's one table even after a bare `process()` built it (a test
// binary's order); `process()` afterwards does not take them out.
test "process host: a bare process() before the server's install leaves the server's table answering what the server's options say" {
    const u = table.Unbuilt.init();
    defer u.restore();
    const bare = try table.process();
    try testing.expect(abi.modelClaimantOf(bare) == null);
    const served = table.install(options(std.heap.c_allocator, null));
    try testing.expectEqual(bare, served);
    try testing.expectEqual(served, try table.process());

    var want: table.Builtin = undefined;
    want.init(options(testing.allocator, null));
    defer want.deinit();
    try testing.expect(abi.modelClaimantOf(served) != null);
    try testing.expectEqual(abi.modelClaimantOf(want.host()), abi.modelClaimantOf(served));
    try testing.expectEqual(want.host().ane, served.ane);
    try testing.expectEqual(abi.formatClaimantOf(want.host()), abi.formatClaimantOf(served));
}

// Bar: what only the server has is null in a serverless process's table, and a plugin that needs it is refused by name.
test "process host: a serverless process's table has no model_claimant or ane, and a trunk run through it is refused by name" {
    const u = table.Unbuilt.init();
    defer u.restore();
    const bare = try table.process();
    try testing.expect(abi.modelClaimantOf(bare) == null);
    try testing.expect(abi.aneOf(bare) == null);
    const Trunk = @import("../sdk/bases/trunk.zig").Trunk;
    try testing.expectError(error.HostHasNoModelClaimant, Trunk.parseVia(testing.io, testing.allocator, "/nonexistent-pack", bare, "{}"));
}

// Bar: `model_scope` needs no server: a serverless process's table has it, the same function as the server's, and both
// reach the engine's scope where the engine put one; with none (no engine, or its accounts off) nothing changes.
test "process host: model_scope answers in a serverless process as in the server: the engine's scope where it put one, else nothing" {
    const u = table.Unbuilt.init();
    defer u.restore();
    const cell = table.model_scope.get();
    const saved = cell.*;
    defer cell.* = saved;
    cell.* = .{};

    const bare = try table.process();
    var server: table.Builtin = undefined;
    server.init(options(testing.allocator, null));
    defer server.deinit();
    const s = server.host();
    const got = abi.modelScopeOf(bare) orelse return error.NoModelScope;
    try testing.expectEqual(abi.modelScopeOf(s) orelse return error.NoModelScope, got);

    // No engine side: enter says it changed nothing (maxInt), so the leave restores nothing.
    var prev: u32 = 7;
    got(bare.ctx, true, &prev);
    try testing.expectEqual(@as(u32, std.math.maxInt(u32)), prev);
    got(bare.ctx, false, &prev);

    // The engine's side, once it put one, answers through both tables.
    const Engine = struct {
        var calls: u32 = 0;
        fn scope(enter: bool, p: *u32) callconv(.c) void {
            calls += 1;
            if (enter) p.* = 3;
        }
    };
    cell.f = Engine.scope;
    for ([_]*const abi.Host{ bare, s }) |h| {
        prev = 0;
        abi.modelScopeOf(h).?(h.ctx, true, &prev);
        try testing.expectEqual(@as(u32, 3), prev);
    }
    try testing.expectEqual(@as(u32, 2), Engine.calls);
}

test "builtin host: metrics are no-ops when off and reach the named counter when on" {
    var off: table.Builtin = undefined;
    off.init(options(testing.allocator, null));
    defer off.deinit();
    const h_off = try sdk.Host.of(off.host());
    const c_off = h_off.counter("generation_tokens_total");
    try testing.expect(c_off.word == null);
    c_off.add(5); // nothing to write

    var m = metrics.Metrics.init();
    var on: table.Builtin = undefined;
    on.init(options(testing.allocator, &m));
    defer on.deinit();
    const h = try sdk.Host.of(on.host());
    const c = h.counter("generation_tokens_total");
    c.add(3);
    c.add(4);
    try testing.expectEqual(@as(u64, 7), m.generation_tokens_total.load());
    try testing.expect(h.counter("no_such_counter").word == null);
    try testing.expect(h.counter("requests_running").word == null); // a gauge, not a counter
}
