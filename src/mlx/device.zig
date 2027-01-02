//! mlx/device.
//! Owns naxArchGeneration, DeviceGen, device_gen_cache, deviceGeneration, naxArchSupportedFrom, naxArchIsG17, and 11 more.

const std = @import("std");
const env = @import("../env.zig");
const builtin = @import("builtin");
const mlx = @import("ffi.zig");
const ane_offload = @import("../sdk/ane/offload.zig");
const testing = std.testing;

// ── NAX m16 verify tile (M5-class matrix units; see the section comment
// above for provenance, gating, and the never-build-off-probe rule) ──

/// Case-insensitive prefix match on the M5-class GPU family identifier.
/// Prefix (not equality) is MTPLX's shipping behavior — device variants
/// report suffixed forms ("applegpu_g17s", "applegpu_g17d").
pub fn naxArchGeneration(arch: []const u8) struct { gen: u32, phone: bool } {
    if (arch.len < 3) return .{ .gen = 0, .phone = false };
    var buf: [128]u8 = undefined;
    const n = @min(arch.len, buf.len);
    for (arch[0..n], 0..) |c, i| buf[i] = std.ascii.toLower(c);
    const a = buf[0..n];
    // Generic compiler targets such as air64_v27 do not name a GPU generation.
    const suffix = if (std.mem.startsWith(u8, a, "applegpu_g")) a[10..] else if (a[0] == 'g') a[1..] else return .{ .gen = 0, .phone = false };
    var digits: usize = 0;
    while (digits < suffix.len and std.ascii.isDigit(suffix[digits])) digits += 1;
    if (digits == 0 or suffix.len - digits > 1) return .{ .gen = 0, .phone = false };
    if (digits < suffix.len and !std.ascii.isAlphabetic(suffix[digits])) return .{ .gen = 0, .phone = false };
    return .{
        .gen = std.fmt.parseInt(u32, suffix[0..digits], 10) catch 0,
        .phone = digits < suffix.len and suffix[digits] == 'p',
    };
}

pub const DeviceGen = struct { gen: u32, phone: bool };

var device_gen_cache: ?DeviceGen = null;

/// The device's GPU generation, parsed once. Kernel plans keyed on generation (`qmv2.planFor`, the
/// down+reduce lane count) read this one cache.
pub fn deviceGeneration() DeviceGen {
    if (device_gen_override) |g| return g;
    if (device_gen_cache) |g| return g;
    var buf: [128]u8 = undefined;
    const parsed = naxArchGeneration(gpuArchitecture(&buf) orelse "");
    const g: DeviceGen = .{ .gen = parsed.gen, .phone = parsed.phone };
    device_gen_cache = g;
    return g;
}

pub fn naxArchSupportedFrom(arch: []const u8) bool {
    const parsed = naxArchGeneration(arch);
    const floor: u32 = if (parsed.phone) 18 else 17;
    return parsed.gen >= floor;
}

pub fn naxArchIsG17(arch: []const u8) bool {
    return naxArchSupportedFrom(arch);
}

/// "26.4"/"26.4.1"-style product version at least req_major.req_minor.
/// Unparseable components read as 0 (mirrors MTPLX: int() failures fall
/// back to 0, so garbage can never satisfy the floor).
pub fn macosVersionAtLeast(ver: []const u8, req_major: u32, req_minor: u32) bool {
    var it = std.mem.splitScalar(u8, ver, '.');
    const major = std.fmt.parseInt(u32, it.first(), 10) catch 0;
    const minor: u32 = if (it.next()) |mn| (std.fmt.parseInt(u32, mn, 10) catch 0) else 0;
    return major > req_major or (major == req_major and minor >= req_minor);
}

/// The whole availability gate, pure over its inputs (mirror of MTPLX's
/// nax_available()): not force-fallback, G17-class GPU, macOS >= 26.2 (the
/// MetalPerformancePrimitives floor).
pub fn naxAvailableFrom(force_fallback: bool, arch: []const u8, os_ver: []const u8) bool {
    if (force_fallback) return false;
    if (!naxArchIsG17(arch)) return false;
    return macosVersionAtLeast(os_ver, 26, 2);
}

/// Human-readable NAX status for `--version` / the app's Settings ("nax"
/// line, first token on/off, remainder the reason). Hardware + OS is the
/// whole story for OUR binaries: the bundled MLX always ships the NAX
/// kernels (build-mlx.sh + tests/test_mlx_staged_nax.sh assert them), so
/// this mirrors MLX's stock-op is_nax_available() gate (GPU gen >= 17,
/// macOS >= 26.2 — that symbol is not exported, hence the mirror).
/// Deliberately ignores the verifyQmm-lane QA env switches: those scope
/// our custom kernel lane, not MLX's stock dispatch.
pub fn naxStatusFrom(arch: []const u8, os_ver: []const u8) []const u8 {
    if (!naxArchIsG17(arch)) return "off (requires M5-class GPU)";
    if (!macosVersionAtLeast(os_ver, 26, 2)) return "off (requires macOS 26.2+)";
    return "on (M5 neural accelerators)";
}

/// naxStatusFrom over the real device: mlx device-info arch + sysctl OS
/// version (same sources as the verifyQmm probe).
pub fn naxStatus() []const u8 {
    var arch_buf: [128]u8 = undefined;
    const arch = gpuArchitecture(&arch_buf) orelse "";
    var ver_buf: [64]u8 = undefined;
    const ver = macosProductVersion(&ver_buf) orelse "";
    return naxStatusFrom(arch, ver);
}

extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: ?*usize, newp: ?*const anyopaque, newlen: usize) c_int;

/// "kern.osproductversion" → "26.4"-style string (the sysctl mirror of
/// Python's platform.mac_ver()[0]).
pub fn macosProductVersion(buf: []u8) ?[]const u8 {
    if (comptime !builtin.os.tag.isDarwin()) return null;
    var len: usize = buf.len;
    if (sysctlbyname("kern.osproductversion", buf.ptr, &len, null, 0) != 0) return null;
    var n = @min(len, buf.len);
    while (n > 0 and buf[n - 1] == 0) n -= 1;
    if (n == 0) return null;
    return buf[0..n];
}

/// GPU architecture identifier off mlx device info ("applegpu_g16" on the
/// M4 Max). The returned pointer from mlx is borrowed from the info object,
/// so the string is copied into the caller's buffer before the info frees.
pub fn gpuArchitecture(buf: []u8) ?[]const u8 {
    var dev = mlx.mlx_device{ .ctx = null };
    if (mlx.mlx_get_default_device(&dev) != 0) return null;
    var info = mlx.mlx_device_info_new();
    defer _ = mlx.mlx_device_info_free(info);
    if (mlx.mlx_device_info_get(&info, dev) != 0) return null;
    var cstr: [*:0]const u8 = undefined;
    if (mlx.mlx_device_info_get_string(&cstr, info, "architecture") != 0) return null;
    const arch = std.mem.span(cstr);
    if (arch.len == 0 or arch.len > buf.len) return null;
    @memcpy(buf[0..arch.len], arch);
    return buf[0..arch.len];
}

pub fn forceGpuFamilyFallback() bool {
    const v = env.span(.FORCE_GPU_FAMILY_FALLBACK) orelse return false;
    return v.len > 0 and v[0] == '1';
}

pub fn computeNaxAvailable() bool {
    const force = forceGpuFamilyFallback();
    var arch_buf: [128]u8 = undefined;
    const arch = gpuArchitecture(&arch_buf) orelse "";
    var ver_buf: [64]u8 = undefined;
    const ver = macosProductVersion(&ver_buf) orelse "";
    return naxAvailableFrom(force, arch, ver);
}

var nax_avail_cache: ?bool = null;
/// MLX's own NAX gate (M5-class GPU AND macOS >= 26.2), read once.
pub fn naxAvailable() bool {
    if (nax_avail_cache == null) nax_avail_cache = computeNaxAvailable();
    return nax_avail_cache.?;
}

/// Whether MLX's f32 matmuls round their operands to TF32 (~1e-3 relative): on NAX unless `MLX_ENABLE_TF32` is off.
pub fn tf32Matmul() bool {
    if (!naxAvailable()) return false;
    const raw = env.get(.MLX_ENABLE_TF32) orelse return true;
    return tf32ValueOn(std.mem.sliceTo(raw, 0));
}

/// MLX's reading of `MLX_ENABLE_TF32` (`std::stoi`): a leading integer, on when nonzero; anything else is off.
pub fn tf32ValueOn(raw: []const u8) bool {
    var i: usize = 0;
    while (i < raw.len and std.ascii.isWhitespace(raw[i])) : (i += 1) {}
    if (i >= raw.len) return false;
    var sign: i32 = 1;
    if (raw[i] == '-') {
        sign = -1;
        i += 1;
    } else if (raw[i] == '+') {
        i += 1;
    }
    var val: i64 = 0;
    var any = false;
    while (i < raw.len) : (i += 1) {
        const c = raw[i];
        if (c < '0' or c > '9') break;
        any = true;
        val = val * 10 + @as(i64, c - '0');
    }
    if (!any) return false;
    return (if (sign < 0) -val else val) != 0;
}

/// Total physical RAM (`hw.memsize`); 0 when the read fails (gates that
/// consume this must treat 0 as "unknown", never as "tiny machine").
pub fn totalMemBytes() u64 {
    return ane_offload.totalMemBytes();
}

/// Test seam: pin the GPU generation every generation-keyed plan reads (null = the device's).
pub var device_gen_override: ?DeviceGen = null;

/// What this machine is, probed once. A new hardware gate reads `device()`: never the arch string, never its own override.
pub const Device = struct {
    gen: u32 = 0, // Apple GPU generation (17 = M5); 0 off Apple or unknown
    phone: bool = false,
    dies: u8 = 1, // 2 on a dual-die GPU (the Ultra: the arch ends in `d`)
    nax: bool = false, // `naxAvailable()`
    os: [2]u16 = .{ 0, 0 }, // Darwin product version, major.minor (iOS's on a phone); 0.0 off Darwin
    ram_bytes: u64 = 0, // 0 = unknown, never "tiny"
    gpu_cores: u32 = 0, // 0 = unknown
    cuda_cc: [2]u8 = .{ 0, 0 }, // compute capability; 0.0 off CUDA

    pub fn osAtLeast(self: Device, major: u16, minor: u16) bool {
        return self.os[0] > major or (self.os[0] == major and self.os[1] >= minor);
    }

    /// Apple M3 Ultra: dual-die generation 15 (applegpu_g15d).
    pub fn isM3Ultra(self: Device) bool {
        return self.gen == 15 and self.dies == 2 and !self.phone;
    }

    /// The 512 GiB M3 Ultra profile this fork tunes for (hw.memsize = 512 GiB).
    pub fn isM3Ultra512(self: Device) bool {
        return self.isM3Ultra() and self.ram_bytes >= 512 << 30;
    }
};

pub const Probes = struct {
    arch: []const u8,
    os_ver: []const u8,
    nax: bool = false,
    ram_bytes: u64 = 0,
    gpu_cores: u32 = 0,
    cuda_cc: [2]u8 = .{ 0, 0 },
};

/// `Device` from raw probe readings (pure).
pub fn deviceFrom(p: Probes) Device {
    const g = naxArchGeneration(p.arch);
    var it = std.mem.splitScalar(u8, p.os_ver, '.');
    const major = std.fmt.parseInt(u16, it.first(), 10) catch 0;
    const minor = if (it.next()) |s| std.fmt.parseInt(u16, s, 10) catch 0 else 0;
    const last = if (p.arch.len > 0) std.ascii.toLower(p.arch[p.arch.len - 1]) else 0;
    return .{
        .gen = g.gen,
        .phone = g.phone,
        .dies = if (g.gen > 0 and last == 'd') 2 else 1,
        .nax = p.nax,
        .os = .{ major, if (major == 0) 0 else minor },
        .ram_bytes = p.ram_bytes,
        .gpu_cores = p.gpu_cores,
        .cuda_cc = p.cuda_cc,
    };
}

var device_cache: ?Device = null;
/// Test seam: pretend to be another machine (null = this one).
pub var device_override: ?Device = null;

/// The first call reads MLX device info: make it from the inference thread (the sole MLX caller).
pub fn device() Device {
    if (device_override) |d| return d;
    if (device_cache) |d| return d;
    var arch_buf: [128]u8 = undefined;
    var ver_buf: [64]u8 = undefined;
    const cuda = comptime !builtin.os.tag.isDarwin();
    device_cache = deviceFrom(.{
        .arch = gpuArchitecture(&arch_buf) orelse "",
        .os_ver = macosProductVersion(&ver_buf) orelse "",
        .nax = naxAvailable(),
        .ram_bytes = totalMemBytes(),
        .gpu_cores = @import("../sdk/util/system.zig").gpuCoreCount(),
        .cuda_cc = if (cuda) .{ @truncate(mlx.cudaComputeCapability(.major)), @truncate(mlx.cudaComputeCapability(.minor)) } else .{ 0, 0 },
    });
    return device_cache.?;
}

// ── tests ──

test "NAX availability rejects compiler versions and malformed GPU identifiers" {
    for ([_][]const u8{ "air64_v27", "AIR64_V27", "metal_27", "foo17", "gfoobar27", "g17dd", "applegpu_g", "applegpu_g17_extra" }) |arch| {
        try testing.expect(!naxAvailableFrom(false, arch, "26.6.2"));
    }
    try testing.expect(naxAvailableFrom(false, "AppleGPU_G17S", "26.6.2"));
    try testing.expect(naxAvailableFrom(false, "g18p", "26.6.2"));
    try testing.expect(!naxAvailableFrom(false, "g17p", "26.6.2"));
}

test "NAX availability probe: G17 prefix + macOS 26.2 floor + fallback rehearsal (pure parts)" {
    // Mirrors MTPLX's shipping nax_available() gate exactly (nax_verify.py).
    // Arch: case-insensitive prefix match on "applegpu_g17".
    try testing.expect(naxArchIsG17("applegpu_g17s"));
    try testing.expect(naxArchIsG17("AppleGPU_G17"));
    try testing.expect(naxArchIsG17("applegpu_g17"));
    try testing.expect(!naxArchIsG17("applegpu_g16")); // M4-class
    try testing.expect(!naxArchIsG17("applegpu_g13"));
    try testing.expect(!naxArchIsG17(""));
    try testing.expect(naxArchIsG17("g17"));

    // macOS floor: >= 26.2 (where MetalPerformancePrimitives ships).
    try testing.expect(macosVersionAtLeast("26.2", 26, 2));
    try testing.expect(macosVersionAtLeast("26.4.1", 26, 2));
    try testing.expect(macosVersionAtLeast("27.0", 26, 2));
    try testing.expect(macosVersionAtLeast("27", 26, 2));
    try testing.expect(!macosVersionAtLeast("26.1", 26, 2));
    try testing.expect(!macosVersionAtLeast("26", 26, 2));
    try testing.expect(!macosVersionAtLeast("25.5", 26, 2));
    // Unparseable components read as 0 and never satisfy the floor (MTPLX
    // semantics: int() failures fall back to 0).
    try testing.expect(!macosVersionAtLeast("", 26, 2));
    try testing.expect(!macosVersionAtLeast("garbage", 26, 2));
    try testing.expect(!macosVersionAtLeast("26.x", 26, 2));

    // The combined gate.
    try testing.expect(naxAvailableFrom(false, "applegpu_g17d", "26.2"));
    try testing.expect(!naxAvailableFrom(false, "applegpu_g16", "26.2"));
    try testing.expect(!naxAvailableFrom(false, "applegpu_g17d", "26.1"));
    // diag force-gpu-family-fallback QA rehearsal: an M5 pretends the
    // units are absent so the exact M1-M4 plain-SIMD path runs there.
    try testing.expect(!naxAvailableFrom(true, "applegpu_g17d", "26.4"));
}

test "naxStatusFrom: on for G17 + 26.2, off names the missing leg (--version / Settings display)" {
    // Hardware + OS both satisfied → active. Kernels-present is a build-time
    // invariant for our binaries (build-mlx.sh + tests/test_mlx_staged_nax.sh),
    // so hardware capability == MLX's stock-op is_nax_available() gate.
    try testing.expectEqualStrings("on (M5 neural accelerators)", naxStatusFrom("applegpu_g17s", "26.2"));
    try testing.expectEqualStrings("on (M5 neural accelerators)", naxStatusFrom("applegpu_g17d", "27.0"));
    // Pre-M5 GPU: the GPU is the blocker regardless of OS.
    try testing.expectEqualStrings("off (requires M5-class GPU)", naxStatusFrom("applegpu_g16s", "26.4"));
    try testing.expectEqualStrings("off (requires M5-class GPU)", naxStatusFrom("", "26.4"));
    // M5 on an old OS: the OS is the blocker (bundle min is 26.2 anyway, but
    // a dev build can run anywhere).
    try testing.expectEqualStrings("off (requires macOS 26.2+)", naxStatusFrom("applegpu_g17s", "26.1"));
}

test "naxArchSupportedFrom: desktop gen>=17, phone gen>=18" {
    try std.testing.expect(naxArchSupportedFrom("applegpu_g17s"));
    try std.testing.expect(naxArchSupportedFrom("applegpu_g17"));
    try std.testing.expect(naxArchSupportedFrom("g17"));
    try std.testing.expect(naxArchSupportedFrom("applegpu_g18s"));
    try std.testing.expect(naxArchSupportedFrom("g18"));
    try std.testing.expect(!naxArchSupportedFrom("applegpu_g16s"));
    try std.testing.expect(!naxArchSupportedFrom("g16"));
    try std.testing.expect(!naxArchSupportedFrom("applegpu_g17p"));
    try std.testing.expect(!naxArchSupportedFrom("g17p"));
    try std.testing.expect(naxArchSupportedFrom("applegpu_g18p"));
    try std.testing.expect(naxArchSupportedFrom("g18p"));
    try std.testing.expect(!naxArchSupportedFrom("garbage"));
    try std.testing.expect(!naxArchSupportedFrom(""));
}

test "MLX_ENABLE_TF32 reads as MLX's stoi does" {
    try std.testing.expect(tf32ValueOn("1"));
    try std.testing.expect(tf32ValueOn(" 1"));
    try std.testing.expect(!tf32ValueOn("0"));
    try std.testing.expect(!tf32ValueOn("00"));
    try std.testing.expect(!tf32ValueOn("false"));
    try std.testing.expect(!tf32ValueOn(" 0"));
    try std.testing.expect(!tf32ValueOn("0x0"));
}

test "deviceFrom: generation, dies, phone and the OS version from the probes" {
    const ultra = deviceFrom(.{ .arch = "applegpu_g17d", .os_ver = "26.2", .nax = true, .ram_bytes = 256 << 30, .gpu_cores = 80 });
    try testing.expectEqual(@as(u32, 17), ultra.gen);
    try testing.expectEqual(@as(u8, 2), ultra.dies);
    try testing.expect(ultra.nax and !ultra.phone);
    try testing.expectEqual(@as(u64, 256 << 30), ultra.ram_bytes);
    try testing.expectEqual(@as(u32, 80), ultra.gpu_cores);
    try testing.expect(ultra.osAtLeast(26, 2) and !ultra.osAtLeast(26, 3) and !ultra.osAtLeast(27, 0));

    try testing.expectEqual(@as(u8, 2), deviceFrom(.{ .arch = "APPLEGPU_G17D", .os_ver = "" }).dies);
    try testing.expectEqual(@as(u8, 1), deviceFrom(.{ .arch = "applegpu_g17s", .os_ver = "" }).dies);
    try testing.expectEqual(@as(u8, 1), deviceFrom(.{ .arch = "metal_d", .os_ver = "" }).dies); // no GPU generation, no Ultra
    try testing.expect(deviceFrom(.{ .arch = "applegpu_g18p", .os_ver = "" }).phone);
    const vm = deviceFrom(.{ .arch = "air64_v27", .os_ver = "26.2" });
    try testing.expect(vm.gen == 0 and vm.dies == 1);

    const m3_ultra = deviceFrom(.{ .arch = "applegpu_g15d", .os_ver = "27.2", .nax = false, .ram_bytes = 512 << 30, .gpu_cores = 80 });
    try testing.expectEqual(@as(u32, 15), m3_ultra.gen);
    try testing.expectEqual(@as(u8, 2), m3_ultra.dies);
    try testing.expect(m3_ultra.isM3Ultra() and m3_ultra.isM3Ultra512());
    try testing.expect(!ultra.isM3Ultra());
    try testing.expect(!deviceFrom(.{ .arch = "applegpu_g15d", .os_ver = "27.2", .ram_bytes = 256 << 30 }).isM3Ultra512());
    try testing.expect(!deviceFrom(.{ .arch = "applegpu_g15s", .os_ver = "27.2", .ram_bytes = 512 << 30 }).isM3Ultra512());

    try testing.expectEqual([2]u16{ 26, 0 }, deviceFrom(.{ .arch = "", .os_ver = "26" }).os);
    try testing.expectEqual([2]u16{ 26, 2 }, deviceFrom(.{ .arch = "", .os_ver = "26.2.1" }).os);
    try testing.expectEqual([2]u16{ 0, 0 }, deviceFrom(.{ .arch = "", .os_ver = "x.5" }).os);
    const cuda = deviceFrom(.{ .arch = "", .os_ver = "", .cuda_cc = .{ 12, 0 } });
    try testing.expect(cuda.gen == 0 and cuda.cuda_cc[0] == 12 and !cuda.osAtLeast(1, 0));
}

test "device(): the real probe agrees with the existing readers, and the override wins" {
    const real = device();
    var arch_buf: [128]u8 = undefined;
    try testing.expectEqual(naxArchGeneration(gpuArchitecture(&arch_buf) orelse "").gen, real.gen);
    try testing.expectEqual(totalMemBytes(), real.ram_bytes);
    const saved = device_override;
    defer device_override = saved;
    device_override = deviceFrom(.{ .arch = "applegpu_g17d", .os_ver = "26.2" });
    try testing.expectEqual(@as(u8, 2), device().dies);
}
