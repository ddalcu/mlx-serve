//! A request's bytes are a function of R: the build, the OS build, the pack, the settings, the machine class and the
//! request. `inputsDigest` hashes R's boot terms once a load (`ModelConfig.repro_inputs`); a `Plan` holds what this
//! request's numerics read; the `[repro]` line prints both per request, plus a `moved` event where the request ran at
//! another width than its model's pin (live memory narrowed it, or other requests did). Two runs with equal digests
//! and no `moved` event that give different bytes name a kernel that reads unwritten bytes or races, never a decision.

const std = @import("std");
const builtin = @import("builtin");
const round_cost = @import("spec/round_cost.zig");
const system = @import("../../sdk/util/system.zig");
const log = @import("../../sdk/util/log.zig");

/// R's boot terms: the build (executable digest), the OS build (the Metal compiler ships with it), the machine (chip
/// and RAM in GB), the pack (its folder and its index file's bytes) and the settings (every `MLX_` variable).
pub fn inputsDigest(io: std.Io, allocator: std.mem.Allocator, pack_dir: []const u8) u64 {
    var h = std.hash.Fnv1a_64.init();
    h.update(round_cost.engineBuildId());
    h.update("\x00");
    h.update(osBuild());
    h.update("\x00");
    h.update(chip());
    const ram_gb: u64 = system.getTotalMemBytes() >> 30;
    h.update(std.mem.asBytes(&ram_gb));
    h.update(pack_dir);
    h.update("\x00");
    mixIndex(io, allocator, &h, pack_dir);
    h.update(&mlxVars());
    return h.final();
}

/// Every `MLX_` variable but the diagnostics, order-free: each entry's sha256, XORed.
fn mlxVars() [32]u8 {
    var acc: [32]u8 = @splat(0);
    if (comptime builtin.os.tag == .windows) return acc; // no C `environ` to walk
    var i: usize = 0;
    while (std.c.environ[i]) |e| : (i += 1) {
        const entry = std.mem.span(e);
        if (!std.mem.startsWith(u8, entry, "MLX_") or std.mem.indexOf(u8, entry, "DIAG") != null) continue;
        var d: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(entry, &d, .{});
        for (&acc, d) |*x, y| x.* ^= y;
    }
    return acc;
}

fn osBuild() []const u8 {
    if (comptime builtin.os.tag != .macos) return @tagName(builtin.os.tag);
    const S = struct {
        var buf: [64]u8 = undefined;
        var len: usize = 0;
    };
    if (S.len == 0) {
        var n: usize = S.buf.len;
        if (std.c.sysctlbyname("kern.osversion", &S.buf, &n, null, 0) == 0) S.len = n;
    }
    return S.buf[0..S.len];
}

fn chip() []const u8 {
    if (comptime builtin.os.tag != .macos) return "";
    const S = struct {
        var buf: [128]u8 = undefined;
        var len: usize = 0;
    };
    if (S.len == 0) {
        var n: usize = S.buf.len;
        if (std.c.sysctlbyname("machdep.cpu.brand_string", &S.buf, &n, null, 0) == 0) S.len = n;
    }
    return S.buf[0..S.len];
}

/// The pack's index and config: what names the loader's tensors and the model's shape, not every file in the folder.
fn mixIndex(io: std.Io, allocator: std.mem.Allocator, h: *std.hash.Fnv1a_64, pack_dir: []const u8) void {
    var dir = std.Io.Dir.openDirAbsolute(io, pack_dir, .{}) catch return;
    defer dir.close(io);
    for ([_][]const u8{ "model.safetensors.index.json", "config.json" }) |name| {
        const bytes = dir.readFileAlloc(io, name, allocator, .limited(64 << 20)) catch continue;
        defer allocator.free(bytes);
        h.update(name);
        h.update(bytes);
    }
}

/// What this request's numerics read: the width its model pinned (`planned`) and the width it runs at (`width`, which
/// live memory or company narrows), the KV scheme, the sampling that keys its draws, the spec mode and whether its
/// rounds run alone.
pub const Plan = struct {
    planned: u32,
    width: u32,
    kv_bits: u8,
    repeats: bool,
    seed: ?u64,
    spec: Spec,
    solo_rounds: bool,

    pub const Spec = enum(u8) { off, pld, drafter, mtp, dflash };

    /// The plan with its `moved` event undone: the part that must equal across fresh servers.
    pub fn digest(p: Plan) u64 {
        var h = std.hash.Fnv1a_64.init();
        h.update(std.mem.asBytes(&p.planned));
        h.update(std.mem.asBytes(&p.kv_bits));
        h.update(std.mem.asBytes(&p.repeats));
        const seed: u64 = p.seed orelse 0;
        const seeded: u8 = @intFromBool(p.seed != null);
        const spec: u8 = @intFromEnum(p.spec);
        h.update(std.mem.asBytes(&seed));
        h.update(std.mem.asBytes(&seeded));
        h.update(std.mem.asBytes(&spec));
        h.update(std.mem.asBytes(&p.solo_rounds));
        return h.final();
    }
};

/// The `[repro]` line: `inputs=<R's boot terms> plan=<the plan>`, then a `moved` event where the request ran at another
/// width than its pin.
pub fn line(buf: []u8, inputs: u64, plan: Plan) []const u8 {
    var w = std.Io.Writer.fixed(buf);
    w.print("[repro] inputs={x:0>16} plan={x:0>16} width={d}", .{ inputs, plan.digest(), plan.planned }) catch return w.buffered();
    if (plan.width != plan.planned) w.print(" moved=width:{d}", .{plan.width}) catch {};
    return w.buffered();
}

pub fn logLine(inputs: u64, plan: Plan) void {
    var buf: [160]u8 = undefined;
    log.info("{s}\n", .{line(&buf, inputs, plan)});
}

// ── tests ──

const testing = std.testing;

// Bar: equal plans print equal digests; a decision that changes numerics (width, KV, seed, spec, rounds) changes the
// digest, and a run at another width than the pin is a `moved` event that leaves it.
test "repro: the plan digest follows the request's numerics, and a width off the pin is a moved event" {
    const base = Plan{ .planned = 8192, .width = 8192, .kv_bits = 16, .repeats = true, .seed = 7, .spec = .off, .solo_rounds = false };
    try testing.expectEqual(base.digest(), (Plan{ .planned = 8192, .width = 8192, .kv_bits = 16, .repeats = true, .seed = 7, .spec = .off, .solo_rounds = false }).digest());
    var narrowed = base;
    narrowed.width = 2048;
    try testing.expectEqual(base.digest(), narrowed.digest());
    for ([_]Plan{
        .{ .planned = 4096, .width = 4096, .kv_bits = 16, .repeats = true, .seed = 7, .spec = .off, .solo_rounds = false },
        .{ .planned = 8192, .width = 8192, .kv_bits = 8, .repeats = true, .seed = 7, .spec = .off, .solo_rounds = false },
        .{ .planned = 8192, .width = 8192, .kv_bits = 16, .repeats = true, .seed = 8, .spec = .off, .solo_rounds = false },
        .{ .planned = 8192, .width = 8192, .kv_bits = 16, .repeats = true, .seed = null, .spec = .off, .solo_rounds = false },
        .{ .planned = 8192, .width = 8192, .kv_bits = 16, .repeats = true, .seed = 7, .spec = .dflash, .solo_rounds = false },
        .{ .planned = 8192, .width = 8192, .kv_bits = 16, .repeats = true, .seed = 7, .spec = .off, .solo_rounds = true },
    }) |other| try testing.expect(other.digest() != base.digest());

    var buf: [160]u8 = undefined;
    try testing.expect(std.mem.indexOf(u8, line(&buf, 0xab, base), "moved") == null);
    try testing.expect(std.mem.endsWith(u8, line(&buf, 0xab, narrowed), " width=8192 moved=width:2048"));
}
