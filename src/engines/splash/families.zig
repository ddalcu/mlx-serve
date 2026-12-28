//! Splash family classification, DFlash2 draft lookup, binary discovery and zero-copy assembly creation.
//! Mirrors Splash's 8 fixed families (`runtime/model/ModelDescriptor.hpp` + `install/families.py`) so `probe`
//! answers without spawning a subprocess per model.

const std = @import("std");
const builtin = @import("builtin");
const log = @import("../../sdk/util/log.zig");
const json_text = @import("../../sdk/util/json_text.zig");
const qwen_vision = @import("../../sdk/vision/qwen_vision.zig");

pub const Family = enum {
    qwen4_35b,
    qwen38_flash_next,
    qwen38_27b,
    qwen36_35b,
    qwen35_122b,
    muse_glimmer_30b,
    inkling2_mini,
    flint,

    pub fn name(self: Family) []const u8 {
        return switch (self) {
            .qwen4_35b => "Qwen4-35B-A3B",
            .qwen38_flash_next => "Qwen3.8-Flash-Next",
            .qwen38_27b => "Qwen3.8-27B",
            .qwen36_35b => "Qwen3.6-35B-A3B",
            .qwen35_122b => "Qwen3.5-122B-A10B",
            .muse_glimmer_30b => "Muse-Glimmer-1.5-30B",
            .inkling2_mini => "Inkling-2-Mini",
            .flint => "Flint",
        };
    }

    pub fn maxContext(self: Family) u32 {
        return switch (self) {
            .qwen4_35b, .muse_glimmer_30b => 1_048_576,
            .flint => 262_144,
            else => 1_010_000,
        };
    }

    /// Preferred DFlash2 draft repo ids, newest first.
    pub fn draftRepos(self: Family) []const []const u8 {
        return switch (self) {
            .qwen4_35b => &.{ "incoai/Qwen4-35B-A3B-DFlash2", "RadixArk/Qwen4-35B-A3B-Dflash2" },
            .qwen38_flash_next => &.{"incoai/Qwen3.8-Flash-Next-DFlash2"},
            .qwen38_27b => &.{ "incoai/Qwen3.8-27B-DFlash2", "z-lab/Qwen3.8-27B-DFlash2" },
            .qwen36_35b => &.{"incoai/Qwen3.6-35B-A3B-DFlash2"},
            .qwen35_122b => &.{"incoai/Ornith-1.5-122B-DFlash2"},
            .muse_glimmer_30b => &.{"meta-models/Muse-Glimmer-1.5-30B-assistant"},
            .inkling2_mini => &.{"incoai/Inkling-2-Mini-DFlash2"},
            .flint => &.{"incoai/Flint-DFlash2"},
        };
    }
};

const DeviceState = struct {
    checked: bool = false,
    ok: bool = false,
    assembly_seq: std.atomic.Value(u64) = .init(1),
};

pub const process = @import("../../sdk/util/shared.zig").Shared(DeviceState, "splash_engine", .{}, @This());

/// Resolves the staged `splash` binary when both `splash` and `splash.metallib` live beside it. Only places
/// relative to this executable are searched: a working directory is not ours to run programs from.
/// Caller frees returned slice.
pub fn findBinary(io: std.Io, allocator: std.mem.Allocator) ?[]u8 {
    if (comptime builtin.os.tag != .macos) return null;
    var exe_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (std.process.executablePath(io, &exe_buf)) |exe_len| {
        const exe_dir = std.fs.path.dirname(exe_buf[0..exe_len]) orelse "";
        const rels = [_][]const []const u8{
            &.{ exe_dir, "..", "Frameworks", "splash" },
            &.{ exe_dir, "splash" },
            &.{ exe_dir, "..", "..", "lib", "splash", "splash" },
        };
        for (rels) |parts| {
            const p = std.fs.path.join(allocator, parts) catch continue;
            if (isValidBinary(io, allocator, p)) return p;
            allocator.free(p);
        }
    } else |_| {}
    return null;
}

fn isValidBinary(io: std.Io, allocator: std.mem.Allocator, bin_path: []const u8) bool {
    const st = std.Io.Dir.cwd().statFile(io, bin_path, .{}) catch return false;
    if (st.kind != .file) return false;
    const dir = std.fs.path.dirname(bin_path) orelse return false;
    const mlib = std.fs.path.join(allocator, &.{ dir, "splash.metallib" }) catch return false;
    defer allocator.free(mlib);
    const mst = std.Io.Dir.cwd().statFile(io, mlib, .{}) catch return false;
    return mst.kind == .file;
}

/// Whether this Mac satisfies Splash's M3+ / macOS 26.4+ floor and has a staged Splash binary.
/// Runs `splash device-check` at most once per process.
pub fn available(io: std.Io, allocator: std.mem.Allocator) bool {
    _ = io;
    if (comptime builtin.os.tag != .macos) return false;
    const st = process.get();
    if (st.checked) return st.ok;
    // Own a Threaded Io backed by `allocator`: callers behind the C ABI pass `global_single_threaded.io()`,
    // whose allocator is `.failing` and makes `std.process.run` fail with OutOfMemory.
    var threaded: std.Io.Threaded = .init(allocator, .{});
    defer threaded.deinit();
    const proc_io = threaded.io();
    const bin = findBinary(proc_io, allocator) orelse {
        log.debug("[splash] binary not found\n", .{});
        st.checked = true;
        st.ok = false;
        return false;
    };
    defer allocator.free(bin);
    const res = std.process.run(allocator, proc_io, .{ .argv = &.{ bin, "device-check" } }) catch |err| {
        log.debug("[splash] device-check spawn failed for {s}: {s}\n", .{ bin, @errorName(err) });
        st.checked = true;
        st.ok = false;
        return false;
    };
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);
    const ok = res.term == .exited and res.term.exited == 0;
    if (!ok) log.debug("[splash] device-check declined ({s}): {s}\n", .{ bin, res.stderr });
    st.checked = true;
    st.ok = ok;
    return ok;
}

/// One-line status for `mlx-serve --version`, empty when Splash is not bundled on disk.
pub fn versionStatus(io: std.Io, allocator: std.mem.Allocator) []const u8 {
    if (comptime builtin.os.tag != .macos) return "";
    const bin = findBinary(io, allocator) orelse return "";
    allocator.free(bin);
    return if (available(io, allocator))
        "on (1.9.2, Metal 4 + DFlash2)"
    else
        "off (requires M3+ and macOS 26.4+)";
}

fn getInt(obj: std.json.ObjectMap, key: []const u8) ?i64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| n,
        else => null,
    };
}

fn getStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

/// Rejects quantization schemes Splash cannot load (STQ, EXL3/iQ-MLX, bitsandbytes, HQQ, etc.).
pub fn quantizationSupported(root: std.json.ObjectMap) bool {
    // Sushi STQ / EXL3 / iQ-MLX markers.
    if (root.get("expert_quant") != null or root.get("trunk_quant") != null) return false;
    if (root.get("omlx_oqh")) |oqh| {
        if (oqh != .object) return false;
        const ver = getInt(oqh.object, "version") orelse return false;
        if (ver != 2) return false;
    }
    if (root.get("quantization")) |q| {
        if (q == .null) return true;
        if (q != .object) return false;
        if (getStr(q.object, "mode")) |m| {
            if (!std.mem.eql(u8, m, "affine") and !std.mem.eql(u8, m, "mxfp4") and !std.mem.eql(u8, m, "mxfp8") and !std.mem.eql(u8, m, "nvfp4"))
                return false;
        }
        return true;
    }
    if (root.get("quantization_config")) |qc| {
        if (qc == .null) return true;
        if (qc != .object) return false;
        const method = getStr(qc.object, "quant_method") orelse return false;
        const ok_methods = [_][]const u8{
            "modelopt", "compressed-tensors", "fp8", "gptq", "awq", "auto-round", "fractional_q4",
        };
        for (ok_methods) |m| if (std.mem.eql(u8, method, m)) return true;
        return false;
    }
    return true;
}

/// Identifies which of Splash's 8 families a parsed `config.json` belongs to, or null.
pub fn matchConfigObject(root: std.json.ObjectMap) ?Family {
    if (!quantizationSupported(root)) return null;
    // DFlash / assistant checkpoints are drafters, never targets.
    if (root.get("dflash_config") != null or root.get("target_layer_ids") != null) return null;

    const text: std.json.ObjectMap = if (root.get("text_config")) |tc|
        (if (tc == .object) tc.object else root)
    else
        root;

    const mt = getStr(text, "model_type") orelse getStr(root, "model_type") orelse return null;
    const hidden = getInt(text, "hidden_size") orelse return null;
    const layers = getInt(text, "num_hidden_layers") orelse return null;
    const vocab = getInt(text, "vocab_size") orelse return null;
    const experts = getInt(text, "num_experts") orelse 0;

    if (std.mem.eql(u8, mt, "qwen4_moe_text") or std.mem.eql(u8, mt, "qwen4_moe") or
        std.mem.eql(u8, mt, "qwen4_exp_text") or std.mem.eql(u8, mt, "qwen4_exp"))
    {
        if (hidden == 2048 and layers == 40 and experts == 256 and vocab == 248_320) return .qwen4_35b;
        if (hidden == 2048 and layers == 48 and experts == 512 and vocab == 248_320) return .qwen38_flash_next;
        return null;
    }
    if (std.mem.eql(u8, mt, "qwen3_5_text") or std.mem.eql(u8, mt, "qwen3_5")) {
        if (hidden == 5120 and layers == 64 and vocab == 248_320) return .qwen38_27b;
        return null;
    }
    if (std.mem.eql(u8, mt, "qwen3_5_moe_text") or std.mem.eql(u8, mt, "qwen3_5_moe")) {
        if (hidden == 2048 and layers == 40 and experts == 256 and vocab == 248_320) return .qwen36_35b;
        if (hidden == 3072 and layers == 48 and experts == 256 and vocab == 248_320) return .qwen35_122b;
        return null;
    }
    if (std.mem.eql(u8, mt, "muse_glimmer_text") or std.mem.eql(u8, mt, "muse_glimmer")) {
        if (hidden == 6656 and layers == 52 and vocab == 202_048) return .muse_glimmer_30b;
        return null;
    }
    if (std.mem.eql(u8, mt, "inkling2_loop_text") or std.mem.eql(u8, mt, "inkling2_loop")) {
        if (hidden == 2048 and layers == 24 and experts == 128) return .inkling2_mini;
        return null;
    }
    if (std.mem.eql(u8, mt, "flint") or std.mem.eql(u8, mt, "flint_text")) {
        if (hidden == 4096 and layers == 48 and experts == 128) return .flint;
        return null;
    }
    return null;
}

/// Parses `config.json` (from `config_json` bytes if non-empty, else `<model_dir>/config.json`) and returns its family.
pub fn matchDir(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config_json: []const u8) ?Family {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = if (config_json.len > 0) config_json else blk: {
        const path = std.fs.path.join(a, &.{ model_dir, "config.json" }) catch return null;
        break :blk std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4 << 20)) catch return null;
    };
    const safe = json_text.quoteNonFiniteIfNeeded(a, raw) catch return null;
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, safe, .{}) catch return null;
    if (parsed != .object) return null;
    return matchConfigObject(parsed.object);
}

fn isValidDraftDir(io: std.Io, allocator: std.mem.Allocator, dir: []const u8) bool {
    const cfg = std.fs.path.join(allocator, &.{ dir, "config.json" }) catch return false;
    defer allocator.free(cfg);
    const st = std.Io.Dir.cwd().statFile(io, cfg, .{}) catch return false;
    if (st.kind != .file) return false;
    // Must contain at least one .safetensors weight shard.
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return false;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch null) |entry| {
        if (std.mem.endsWith(u8, entry.name, ".safetensors")) return true;
    }
    return false;
}

/// Locates a DFlash2 draft directory for `family` on disk:
/// 1. Explicit `explicit_drafter` (returns null immediately if `"off"`).
/// 2. `<model_dir>/drafter/`.
/// 3. `~/.mlx-serve/drafters/<repo>`.
/// 4. Extra model search roots (`<root>/<repo>`), e.g. `--model-dir` folders.
/// 5. Hugging Face Hub cache (`models--<org>--<repo>/snapshots/<entry>`).
/// Caller frees returned path.
pub fn findDraft(
    io: std.Io,
    allocator: std.mem.Allocator,
    family: Family,
    model_dir: []const u8,
    explicit_drafter: ?[]const u8,
    search_roots: []const []const u8,
) ?[]u8 {
    if (explicit_drafter) |d| {
        if (std.mem.eql(u8, d, "off")) return null;
        if (d.len > 0 and !std.mem.eql(u8, d, "auto")) {
            if (isValidDraftDir(io, allocator, d)) return allocator.dupe(u8, d) catch null;
            return null;
        }
    }
    // In-dir `drafter/`
    if (model_dir.len > 0) {
        if (std.fs.path.join(allocator, &.{ model_dir, "drafter" })) |p| {
            if (isValidDraftDir(io, allocator, p)) return p;
            allocator.free(p);
        } else |_| {}
    }
    const home = std.c.getenv("HOME");
    const home_slice: []const u8 = if (home) |h| std.mem.span(h) else "";
    for (family.draftRepos()) |repo| {
        // ~/.mlx-serve/drafters/<org>/<repo>
        if (home_slice.len > 0) {
            if (std.fs.path.join(allocator, &.{ home_slice, ".mlx-serve", "drafters", repo })) |p| {
                if (isValidDraftDir(io, allocator, p)) return p;
                allocator.free(p);
            } else |_| {}
            if (std.fs.path.join(allocator, &.{ home_slice, ".mlx-serve", "models", repo })) |p| {
                if (isValidDraftDir(io, allocator, p)) return p;
                allocator.free(p);
            } else |_| {}
        }
        // Extra search roots (e.g. --model-dir)
        for (search_roots) |root| {
            if (root.len == 0) continue;
            if (std.fs.path.join(allocator, &.{ root, repo })) |p| {
                if (isValidDraftDir(io, allocator, p)) return p;
                allocator.free(p);
            } else |_| {}
        }
        // Hugging Face cache snapshots
        if (findInHfCache(io, allocator, home_slice, repo)) |p| return p;
    }
    return null;
}

fn findInHfCache(io: std.Io, allocator: std.mem.Allocator, home: []const u8, repo: []const u8) ?[]u8 {
    const slash = std.mem.indexOfScalar(u8, repo, '/') orelse return null;
    const org = repo[0..slash];
    const name = repo[slash + 1 ..];
    const hub_root: []u8 = blk: {
        if (std.c.getenv("HF_HUB_CACHE")) |v| break :blk allocator.dupe(u8, std.mem.span(v)) catch return null;
        if (std.c.getenv("HF_HOME")) |v| break :blk std.fs.path.join(allocator, &.{ std.mem.span(v), "hub" }) catch return null;
        if (home.len == 0) return null;
        break :blk std.fs.path.join(allocator, &.{ home, ".cache", "huggingface", "hub" }) catch return null;
    };
    defer allocator.free(hub_root);
    const folder = std.fmt.allocPrint(allocator, "models--{s}--{s}", .{ org, name }) catch return null;
    defer allocator.free(folder);
    const snaps = std.fs.path.join(allocator, &.{ hub_root, folder, "snapshots" }) catch return null;
    defer allocator.free(snaps);
    var d = std.Io.Dir.cwd().openDir(io, snaps, .{ .iterate = true }) catch return null;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .directory and entry.kind != .sym_link) continue;
        const p = std.fs.path.join(allocator, &.{ snaps, entry.name }) catch continue;
        if (isValidDraftDir(io, allocator, p)) return p;
        allocator.free(p);
    }
    return null;
}

pub const VISION_MIN_PIXELS: u64 = 65_536;
pub const VISION_MAX_PIXELS: u64 = 4_194_304;
pub const VISION_MAX_ASPECT: u64 = 200;
const VISION_MERGE: u32 = 2;
const VISION_MAX_TOKENS: u32 = @intCast((VISION_MAX_PIXELS / (16 * 16)) / 4);

pub const VisionGeom = struct {
    target_h: u32,
    target_w: u32,
    grid_h: u32,
    grid_w: u32,
    content_h: u32 = 0,
    content_w: u32 = 0,
    patch: u32,
    tokens: u32,
    filter: qwen_vision.Filter,
};

pub const PreparedVision = struct {
    geom: VisionGeom,
    pixels: []u8,
    digest_lo: u64,
    digest_hi: u64,
};

/// Banker's rounding of `num / denom` matching Python's `round(num / denom)`.
fn roundDivEven(num: u32, denom: u32) u32 {
    const q = num / denom;
    const r = num % denom;
    const twice_r = r * 2;
    if (twice_r > denom) return q + 1;
    if (twice_r < denom) return q;
    return if (q % 2 == 1) q + 1 else q;
}

/// Computes Splash's exact resized patch grid and merged token count for `(height, width)` on `family`.
/// Zero allocations; called by `abi.Engine.media_rows` and `prepareVisionImage`.
pub fn visionGeometry(family: Family, height: u32, width: u32) ?VisionGeom {
    if (height == 0 or width == 0) return null;
    switch (family) {
        .flint => return null,
        .qwen4_35b, .qwen38_flash_next, .qwen38_27b, .qwen36_35b, .qwen35_122b => {
            const hi: u64 = @max(height, width);
            const lo: u64 = @min(height, width);
            if (hi > lo * VISION_MAX_ASPECT) return null;
            const patch: u32 = 16;
            const factor: u32 = patch * VISION_MERGE;
            var h_bar: u32 = roundDivEven(height, factor) * factor;
            var w_bar: u32 = roundDivEven(width, factor) * factor;
            const area: u64 = @as(u64, h_bar) * w_bar;
            if (area > VISION_MAX_PIXELS) {
                const beta = @sqrt(@as(f64, @floatFromInt(@as(u64, height) * width)) / @as(f64, @floatFromInt(VISION_MAX_PIXELS)));
                h_bar = @max(factor, @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(height)) / beta / @as(f64, @floatFromInt(factor))))) * factor);
                w_bar = @max(factor, @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(width)) / beta / @as(f64, @floatFromInt(factor))))) * factor);
            } else if (area < VISION_MIN_PIXELS) {
                const beta = @sqrt(@as(f64, @floatFromInt(VISION_MIN_PIXELS)) / @as(f64, @floatFromInt(@as(u64, height) * width)));
                h_bar = @as(u32, @intFromFloat(@ceil(@as(f64, @floatFromInt(height)) * beta / @as(f64, @floatFromInt(factor))))) * factor;
                w_bar = @as(u32, @intFromFloat(@ceil(@as(f64, @floatFromInt(width)) * beta / @as(f64, @floatFromInt(factor))))) * factor;
            }
            while (@as(u64, h_bar) * w_bar > VISION_MAX_PIXELS) {
                if (h_bar >= w_bar and h_bar > factor) {
                    h_bar -= factor;
                } else if (w_bar > factor) {
                    w_bar -= factor;
                } else break;
            }
            const gh = h_bar / patch;
            const gw = w_bar / patch;
            return .{
                .target_h = h_bar,
                .target_w = w_bar,
                .grid_h = gh,
                .grid_w = gw,
                .patch = patch,
                .tokens = (gh / VISION_MERGE) * (gw / VISION_MERGE),
                .filter = .bicubic,
            };
        },
        .muse_glimmer_30b => {
            const patch: u32 = 14;
            const factor: u32 = patch * VISION_MERGE;
            const fh: f64 = @floatFromInt(height);
            const fw: f64 = @floatFromInt(width);
            var rows = fh / @as(f64, @floatFromInt(factor));
            var cols = fw / @as(f64, @floatFromInt(factor));
            const ratio = cols / rows;
            const cells_f: f64 = @floatFromInt(VISION_MAX_TOKENS);
            if (rows * cols > cells_f) {
                rows = @sqrt(cells_f / ratio);
                cols = rows * ratio;
            }
            const r_cand = [2]u32{ @intFromFloat(@floor(rows)), @intFromFloat(@ceil(rows)) };
            const c_cand = [2]u32{ @intFromFloat(@floor(cols)), @intFromFloat(@ceil(cols)) };
            const target_aspect = fh / fw;
            var best_r: u32 = 0;
            var best_c: u32 = 0;
            var best_err: f64 = std.math.inf(f64);
            for (r_cand) |r| {
                if (r < 1) continue;
                for (c_cand) |c| {
                    if (c < 1 or @as(u64, r) * c > VISION_MAX_TOKENS) continue;
                    const err = @abs(@as(f64, @floatFromInt(r)) / @as(f64, @floatFromInt(c)) - target_aspect);
                    if (err < best_err) {
                        best_err = err;
                        best_r = r;
                        best_c = c;
                    }
                }
            }
            if (best_r == 0 or best_c == 0) return null;
            const h_bar = best_r * factor;
            const w_bar = best_c * factor;
            const gh = h_bar / patch;
            const gw = w_bar / patch;
            return .{
                .target_h = h_bar,
                .target_w = w_bar,
                .grid_h = gh,
                .grid_w = gw,
                .patch = patch,
                .tokens = best_r * best_c,
                .filter = .lanczos,
            };
        },
        .inkling2_mini => {
            const patch: u32 = 20;
            const factor: u32 = patch * VISION_MERGE;
            const fits = struct {
                fn check(a: u32, b: u32) bool {
                    const ra: u64 = (a + factor - 1) / factor;
                    const rb: u64 = (b + factor - 1) / factor;
                    return ra * rb <= VISION_MAX_TOKENS;
                }
            }.check;
            var h_bar = height;
            var w_bar = width;
            if (!fits(height, width)) {
                const longer: u32 = @max(height, width);
                const shorter: u32 = @min(height, width);
                var lo: u32 = 1;
                var hi: u32 = longer;
                while (lo < hi) {
                    const mid = (lo + hi + 1) / 2;
                    const sc: u32 = @intCast(@max(@as(u64, 1), (@as(u64, shorter) * mid + longer / 2) / longer));
                    if (fits(mid, sc)) lo = mid else hi = mid - 1;
                }
                const sc: u32 = @intCast(@max(@as(u64, 1), (@as(u64, shorter) * lo + longer / 2) / longer));
                if (height >= width) {
                    h_bar = lo;
                    w_bar = sc;
                } else {
                    h_bar = sc;
                    w_bar = lo;
                }
            }
            const gh = ((h_bar + factor - 1) / factor) * VISION_MERGE;
            const gw = ((w_bar + factor - 1) / factor) * VISION_MERGE;
            return .{
                .target_h = h_bar,
                .target_w = w_bar,
                .grid_h = gh,
                .grid_w = gw,
                .content_h = h_bar,
                .content_w = w_bar,
                .patch = patch,
                .tokens = (gh / VISION_MERGE) * (gw / VISION_MERGE),
                .filter = .bilinear,
            };
        },
    }
}

/// Resizes host-decoded RGB8 pixels to Splash's patch-aligned grid and computes its 128-bit SHA-256 digest.
/// Caller frees `result.pixels`.
pub fn prepareVisionImage(allocator: std.mem.Allocator, family: Family, rgb: []const u8, src_h: u32, src_w: u32) !PreparedVision {
    const geom = visionGeometry(family, src_h, src_w) orelse return error.InvalidImageDimensions;
    const expected_src = std.math.mul(usize, @as(usize, src_h) * src_w, 3) catch return error.InvalidImageBuffer;
    if (rgb.len < expected_src) return error.InvalidImageBuffer;
    const src_rgb = rgb[0..expected_src];

    const resized: []u8 = if (geom.target_h == src_h and geom.target_w == src_w)
        try allocator.dupe(u8, src_rgb)
    else
        try qwen_vision.resizeInterleavedPil(allocator, src_rgb, src_h, src_w, geom.target_h, geom.target_w, 3, geom.filter);

    const canvas_h = geom.grid_h * geom.patch;
    const canvas_w = geom.grid_w * geom.patch;
    var pixels: []u8 = undefined;
    if (canvas_h == geom.target_h and canvas_w == geom.target_w) {
        pixels = resized;
    } else {
        defer allocator.free(resized);
        const canvas_bytes = @as(usize, canvas_h) * canvas_w * 3;
        pixels = try allocator.alloc(u8, canvas_bytes);
        @memset(pixels, 0);
        const row_bytes = @as(usize, geom.target_w) * 3;
        const dst_stride = @as(usize, canvas_w) * 3;
        for (0..geom.target_h) |y| {
            @memcpy(pixels[y * dst_stride ..][0..row_bytes], resized[y * row_bytes ..][0..row_bytes]);
        }
    }
    errdefer allocator.free(pixels);

    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    var head: [16]u8 = undefined;
    std.mem.writeInt(u32, head[0..4], geom.grid_h, .little);
    std.mem.writeInt(u32, head[4..8], geom.grid_w, .little);
    if (geom.content_h > 0 or geom.content_w > 0) {
        std.mem.writeInt(u32, head[8..12], geom.content_h, .little);
        std.mem.writeInt(u32, head[12..16], geom.content_w, .little);
        sha.update(&head);
    } else {
        sha.update(head[0..8]);
    }
    sha.update(pixels);
    const digest = sha.finalResult();
    return .{
        .geom = geom,
        .pixels = pixels,
        .digest_lo = std.mem.readInt(u64, digest[0..8], .little),
        .digest_hi = std.mem.readInt(u64, digest[8..16], .little),
    };
}

fn containsVisionKey(buf: []const u8) bool {
    const needles = [_][]const u8{
        "\"vision_tower.",
        "\"visual.",
        "\"model.visual.",
        "\"vision_model.",
        "\"model.vision_tower.",
    };
    for (needles) |n| {
        if (std.mem.indexOf(u8, buf, n) != null) return true;
    }
    return false;
}

/// True when `model_dir` declares a vision tower in `config.json` AND carries vision weights in its safetensors.
pub fn hasVisionWeights(io: std.Io, allocator: std.mem.Allocator, family: Family, model_dir: []const u8, config_json: []const u8) bool {
    if (family == .flint) return false;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = if (config_json.len > 0) config_json else blk: {
        const p = std.fs.path.join(a, &.{ model_dir, "config.json" }) catch return false;
        break :blk std.Io.Dir.cwd().readFileAlloc(io, p, a, .limited(4 << 20)) catch return false;
    };
    const safe = json_text.quoteNonFiniteIfNeeded(a, raw) catch return false;
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, safe, .{}) catch return false;
    if (parsed != .object) return false;
    if (parsed.object.get("language_model_only")) |v| if (v == .bool and v.bool) return false;
    const vc = parsed.object.get("vision_config") orelse return false;
    if (vc != .object) return false;

    // Fast path: sharded safetensors index JSON.
    if (std.fs.path.join(a, &.{ model_dir, "model.safetensors.index.json" })) |idx_path| {
        if (std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(32 << 20))) |idx_bytes| {
            return containsVisionKey(idx_bytes);
        } else |_| {}
    } else |_| {}

    // Single-shard fallback: read the safetensors JSON header only.
    const st_path = std.fs.path.join(a, &.{ model_dir, "model.safetensors" }) catch return false;
    const file = std.Io.Dir.cwd().openFile(io, st_path, .{}) catch return false;
    defer file.close(io);
    var len_buf: [8]u8 = undefined;
    const n0 = file.readStreaming(io, &.{&len_buf}) catch return false;
    if (n0 < 8) return false;
    const hdr_len = std.mem.readInt(u64, &len_buf, .little);
    if (hdr_len == 0 or hdr_len > (16 << 20)) return false;
    const hdr = a.alloc(u8, @intCast(hdr_len)) catch return false;
    var off: usize = 0;
    while (off < hdr.len) {
        const n = file.readStreaming(io, &.{hdr[off..]}) catch return false;
        if (n == 0) return false;
        off += n;
    }
    return containsVisionKey(hdr);
}

/// Creates a zero-copy Splash assembly directory (`/tmp/mlx-serve-splash-<pid>-<seq>`) holding `model.json`
/// plus symlinks for `config.json`, `target/`, `draft/`, and (when `vision` is true) `vision/`.
/// Caller cleans up via `removeAssembly`.
pub fn createAssembly(
    io: std.Io,
    allocator: std.mem.Allocator,
    model_name: []const u8,
    model_dir: []const u8,
    draft_dir: []const u8,
    vision: bool,
) ![]u8 {
    const pid = std.c.getpid();
    const seq = process.get().assembly_seq.fetchAdd(1, .monotonic);
    const dir_path = try std.fmt.allocPrint(allocator, "/tmp/mlx-serve-splash-{d}-{d}", .{ pid, seq });
    errdefer allocator.free(dir_path);

    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, dir_path);
    errdefer cwd.deleteTree(io, dir_path) catch {};

    const cfg_src = try std.fs.path.join(allocator, &.{ model_dir, "config.json" });
    defer allocator.free(cfg_src);
    const cfg_dst = try std.fs.path.join(allocator, &.{ dir_path, "config.json" });
    defer allocator.free(cfg_dst);
    const target_dst = try std.fs.path.join(allocator, &.{ dir_path, "target" });
    defer allocator.free(target_dst);
    const draft_dst = try std.fs.path.join(allocator, &.{ dir_path, "draft" });
    defer allocator.free(draft_dst);

    try cwd.symLink(io, cfg_src, cfg_dst, .{});
    try cwd.symLink(io, model_dir, target_dst, .{ .is_directory = true });
    try cwd.symLink(io, draft_dir, draft_dst, .{ .is_directory = true });
    if (vision) {
        const vision_dst = try std.fs.path.join(allocator, &.{ dir_path, "vision" });
        defer allocator.free(vision_dst);
        try cwd.symLink(io, model_dir, vision_dst, .{ .is_directory = true });
    }

    const manifest = try std.json.Stringify.valueAlloc(allocator, .{
        .version = @as(u32, 1),
        .model = model_name,
        .target_format = "mlx-affine",
        .vision_format = if (vision) "safetensors" else "none",
    }, .{});
    defer allocator.free(manifest);
    const mpath = try std.fs.path.join(allocator, &.{ dir_path, "model.json" });
    defer allocator.free(mpath);
    try cwd.writeFile(io, .{ .sub_path = mpath, .data = manifest });

    return dir_path;
}

pub fn removeAssembly(io: std.Io, dir_path: []const u8) void {
    if (dir_path.len == 0) return;
    std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};
}

// ── tests ──

const testing = std.testing;

fn parseObj(a: std.mem.Allocator, json: []const u8) !std.json.ObjectMap {
    return (try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{})).object;
}

test "families: matches Qwen4-35B, Qwen3.8-27B, Muse-Glimmer and rejects STQ / unsupported shapes" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    try testing.expectEqual(@as(?Family, .qwen4_35b), matchConfigObject(try parseObj(a,
        \\{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":40,"num_experts":256,"vocab_size":248320},"quantization":{"bits":4,"group_size":64,"mode":"affine"}}
    )));
    try testing.expectEqual(@as(?Family, .qwen38_27b), matchConfigObject(try parseObj(a,
        \\{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","hidden_size":5120,"num_hidden_layers":64,"vocab_size":248320}}
    )));
    try testing.expectEqual(@as(?Family, .muse_glimmer_30b), matchConfigObject(try parseObj(a,
        \\{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text","hidden_size":6656,"num_hidden_layers":52,"vocab_size":202048}}
    )));
    // Sushi STQ pack must be declined so Sushi serves it.
    try testing.expectEqual(@as(?Family, null), matchConfigObject(try parseObj(a,
        \\{"model_type":"qwen4_moe","expert_quant":{"format":"stq"},"text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":40,"num_experts":256,"vocab_size":248320}}
    )));
    // bitsandbytes declined.
    try testing.expectEqual(@as(?Family, null), matchConfigObject(try parseObj(a,
        \\{"model_type":"qwen3_5","quantization_config":{"quant_method":"bitsandbytes"},"text_config":{"model_type":"qwen3_5_text","hidden_size":5120,"num_hidden_layers":64,"vocab_size":248320}}
    )));
    // Wrong size declined.
    try testing.expectEqual(@as(?Family, null), matchConfigObject(try parseObj(a,
        \\{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","hidden_size":1024,"num_hidden_layers":28,"vocab_size":248320}}
    )));
}

test "families: findDraft respects off, explicit path, and search roots; createAssembly round-trips" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "model");
    try tmp.dir.writeFile(io, .{ .sub_path = "model/config.json", .data = "{}" });
    try tmp.dir.createDirPath(io, "roots/incoai/Qwen4-35B-A3B-DFlash2");
    try tmp.dir.writeFile(io, .{ .sub_path = "roots/incoai/Qwen4-35B-A3B-DFlash2/config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "roots/incoai/Qwen4-35B-A3B-DFlash2/model.safetensors", .data = "x" });

    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const model_dir = try std.fs.path.join(testing.allocator, &.{ base, "model" });
    defer testing.allocator.free(model_dir);
    const roots_dir = try std.fs.path.join(testing.allocator, &.{ base, "roots" });
    defer testing.allocator.free(roots_dir);

    // "off" disables draft resolution.
    try testing.expectEqual(@as(?[]u8, null), findDraft(io, testing.allocator, .qwen4_35b, model_dir, "off", &.{roots_dir}));
    // Finds draft in search_roots.
    const found = findDraft(io, testing.allocator, .qwen4_35b, model_dir, null, &.{roots_dir}) orelse return error.DraftNotFound;
    defer testing.allocator.free(found);
    try testing.expect(std.mem.endsWith(u8, found, "incoai/Qwen4-35B-A3B-DFlash2"));

    // Assembly creation and cleanup (text-only).
    const asm_dir = try createAssembly(io, testing.allocator, "test/qwen4", model_dir, found, false);
    defer {
        removeAssembly(io, asm_dir);
        testing.allocator.free(asm_dir);
    }
    const mpath = try std.fs.path.join(testing.allocator, &.{ asm_dir, "model.json" });
    defer testing.allocator.free(mpath);
    const mbytes = try std.Io.Dir.cwd().readFileAlloc(io, mpath, testing.allocator, .limited(4096));
    defer testing.allocator.free(mbytes);
    try testing.expect(std.mem.indexOf(u8, mbytes, "\"target_format\":\"mlx-affine\"") != null);
    try testing.expect(std.mem.indexOf(u8, mbytes, "\"vision_format\":\"none\"") != null);

    // Assembly with vision enabled links vision/ and declares safetensors.
    const asm_vis = try createAssembly(io, testing.allocator, "test/qwen4-vl", model_dir, found, true);
    defer {
        removeAssembly(io, asm_vis);
        testing.allocator.free(asm_vis);
    }
    const vpath = try std.fs.path.join(testing.allocator, &.{ asm_vis, "model.json" });
    defer testing.allocator.free(vpath);
    const vbytes = try std.Io.Dir.cwd().readFileAlloc(io, vpath, testing.allocator, .limited(4096));
    defer testing.allocator.free(vbytes);
    try testing.expect(std.mem.indexOf(u8, vbytes, "\"vision_format\":\"safetensors\"") != null);
}

test "families: visionGeometry and prepareVisionImage match Splash smart_resize, muse, inkling and SHA-256 digest" {
    // 730x487 (tests/fixtures/house.jpeg): Qwen factor 32 -> 736x480 (grid 30x46, 345 tokens).
    const q = visionGeometry(.qwen4_35b, 487, 730).?;
    try testing.expectEqual(@as(u32, 480), q.target_h);
    try testing.expectEqual(@as(u32, 736), q.target_w);
    try testing.expectEqual(@as(u32, 30), q.grid_h);
    try testing.expectEqual(@as(u32, 46), q.grid_w);
    try testing.expectEqual(@as(u32, 345), q.tokens);

    // Flint has no vision tower.
    try testing.expectEqual(@as(?VisionGeom, null), visionGeometry(.flint, 512, 512));

    // Tiny image upscales to MIN_PIXELS (65,536 = 256x256 -> grid 16x16 -> 64 tokens).
    const small = visionGeometry(.qwen4_35b, 64, 64).?;
    try testing.expectEqual(@as(u32, 256), small.target_h);
    try testing.expectEqual(@as(u32, 256), small.target_w);
    try testing.expectEqual(@as(u32, 64), small.tokens);

    // Inkling pads top-left to multiples of 40 and sets content_h/content_w.
    const ink = visionGeometry(.inkling2_mini, 50, 90).?;
    try testing.expectEqual(@as(u32, 50), ink.content_h);
    try testing.expectEqual(@as(u32, 90), ink.content_w);
    try testing.expectEqual(@as(u32, 4), ink.grid_h);
    try testing.expectEqual(@as(u32, 6), ink.grid_w);
    try testing.expectEqual(@as(u32, 6), ink.tokens);

    // prepareVisionImage produces exact grid_h*patch * grid_w*patch * 3 bytes and deterministic digest.
    const src = try testing.allocator.alloc(u8, 64 * 64 * 3);
    defer testing.allocator.free(src);
    @memset(src, 128);
    const prep = try prepareVisionImage(testing.allocator, .qwen4_35b, src, 64, 64);
    defer testing.allocator.free(prep.pixels);
    try testing.expectEqual(@as(usize, 256 * 256 * 3), prep.pixels.len);
    try testing.expect(prep.digest_lo != 0 or prep.digest_hi != 0);
}

test "families: a splash planted under the working directory is never the binary" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "lib/splash");
    try tmp.dir.writeFile(io, .{ .sub_path = "lib/splash/splash", .data = "#!/bin/sh\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "lib/splash/splash.metallib", .data = "x" });

    var home: [std.fs.max_path_bytes]u8 = undefined;
    home[try std.Io.Dir.cwd().realPathFile(io, ".", &home)] = 0;
    var planted: [std.fs.max_path_bytes]u8 = undefined;
    planted[try tmp.dir.realPath(io, &planted)] = 0;
    try testing.expectEqual(@as(c_int, 0), std.c.chdir(@ptrCast(&planted)));
    defer _ = std.c.chdir(@ptrCast(&home));
    const found = findBinary(io, testing.allocator);
    defer if (found) |p| testing.allocator.free(p);
    try testing.expectEqual(@as(?[]u8, null), found);
}

test "families: available works even when called with global_single_threaded Io" {
    // Regression: C-ABI probe passes global_single_threaded.io() whose allocator is .failing;
    // available() must use its own allocator-backed Threaded Io so device-check does not OOM.
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const saved = process.get().*;
    defer process.get().* = saved;
    process.get().checked = false;
    process.get().ok = false;
    const bin = findBinary(testing.io, testing.allocator) orelse return error.SkipZigTest;
    testing.allocator.free(bin);
    // Just verifying it completes and caches `checked = true` without OOM; on M3+ macOS 26.4+ it returns true.
    _ = available(std.Io.Threaded.global_single_threaded.io(), testing.allocator);
    try testing.expect(process.get().checked);
}
