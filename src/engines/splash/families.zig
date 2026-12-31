//! Splash family classification, DFlash2 draft lookup, binary discovery and zero-copy assembly creation.
//! Mirrors Splash's 9 fixed families (`runtime/model/ModelDescriptor.hpp` + `install/families.py`) so `probe`
//! answers without spawning a subprocess per model.

const std = @import("std");
const builtin = @import("builtin");
const log = @import("../../sdk/util/log.zig");
const env = @import("../../env.zig");
const json_text = @import("../../sdk/util/json_text.zig");
const qwen_vision = @import("../../sdk/vision/qwen_vision.zig");
const area_average = @import("area_average.zig");

pub const Family = enum {
    qwen4_35b,
    qwen38_flash_next,
    qwen38_27b,
    qwen36_35b,
    qwen35_122b,
    muse_glimmer_30b,
    inkling2_mini,
    flint,
    nemochonk_95b,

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
            .nemochonk_95b => "NemoChonk-Nano-95B-A7B",
        };
    }

    pub fn maxContext(self: Family) u32 {
        return switch (self) {
            .qwen4_35b, .muse_glimmer_30b, .nemochonk_95b => 1_048_576,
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
            .nemochonk_95b => &.{"tlwu/NemoChonk-Nano-95B-A7B-DFlash2"},
        };
    }

    /// The draft to offer a pack that has none: `draftRepos()[0]`, its license as Hugging Face states it and its
    /// download size. Null where no draft was seen loading.
    pub fn draftOffer(self: Family) ?DraftOffer {
        const apache = "Apache 2.0: commercial use allowed; keep its license and notices if you redistribute it";
        const license: []const u8, const bytes: u64 = @as(struct { []const u8, u64 }, switch (self) {
            .qwen4_35b => .{ apache, 790_630_903 },
            .qwen38_27b => .{ apache, 3_849_112_936 },
            .qwen36_35b => .{ apache, 1_052_819_737 },
            .muse_glimmer_30b => .{ "Apache 2.0 with Meta's Muse Glimmer Usage Policy: no unlawful, military or weapons use; 18+", 5_544_365_263 },
            .qwen38_flash_next, .qwen35_122b, .inkling2_mini, .flint, .nemochonk_95b => return null,
        });
        return .{ .repo = self.draftRepos()[0], .license = license, .bytes = bytes };
    }
};

/// What `/v1/models` and the load warning name when a pack lacks only its draft.
pub const DraftOffer = struct { repo: []const u8, license: []const u8, bytes: u64 };

const Device = enum(u8) { unchecked, served, declined };

const DeviceState = struct {
    device: std.atomic.Value(Device) = .init(.unchecked),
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
            &.{ exe_dir, "..", "Frameworks", "splash" }, // the app bundle
            &.{ exe_dir, "lib", "splash" }, // the CLI tarball
            &.{ exe_dir, "..", "libexec", "splash" }, // Homebrew, which installs the tarball's lib/ there
            &.{ exe_dir, "splash" },
            &.{ exe_dir, "..", "..", "lib", "splash", "splash" }, // a checkout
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

/// The variables a `splash` child may see: what it and Metal read, never the server's tokens or keys.
pub fn childEnviron(allocator: std.mem.Allocator) !std.process.Environ.Map {
    var map = std.process.Environ.Map.init(allocator);
    errdefer map.deinit();
    for ([_][*:0]const u8{ "HOME", "TMPDIR", "PATH", "USER", "LOGNAME" }) |name|
        if (env.byName(name)) |v| try map.put(std.mem.span(name), std.mem.span(v));
    return map;
}

/// How long `splash device-check` may take before this Mac counts as unserved.
const DEVICE_CHECK_MS = 10_000;

fn deviceCheck(allocator: std.mem.Allocator, bin: []const u8, timeout_ms: u32) bool {
    // Own a Threaded Io backed by `allocator`: callers behind the C ABI pass `global_single_threaded.io()`,
    // whose allocator is `.failing` and makes `std.process.run` fail with OutOfMemory.
    var threaded: std.Io.Threaded = .init(allocator, .{});
    defer threaded.deinit();
    var environ = childEnviron(allocator) catch return false;
    defer environ.deinit();
    const res = std.process.run(allocator, threaded.io(), .{
        .argv = &.{ bin, "device-check" },
        .environ_map = &environ,
        .timeout = .{ .duration = .{ .raw = .fromMilliseconds(timeout_ms), .clock = .awake } },
    }) catch |err| {
        log.debug("[splash] device-check failed for {s}: {s}\n", .{ bin, @errorName(err) });
        return false;
    };
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);
    const ok = res.term == .exited and res.term.exited == 0;
    if (!ok) log.debug("[splash] device-check declined ({s}): {s}\n", .{ bin, res.stderr });
    return ok;
}

/// Whether this Mac satisfies Splash's M3+ / macOS 26.4+ floor and has a staged Splash binary.
/// Runs `splash device-check` once per process.
pub fn available(io: std.Io, allocator: std.mem.Allocator) bool {
    if (comptime builtin.os.tag != .macos) return false;
    const st = process.get();
    switch (st.device.load(.acquire)) {
        .served => return true,
        .declined => return false,
        .unchecked => {},
    }
    const ok = if (findBinary(io, allocator)) |bin| blk: {
        defer allocator.free(bin);
        break :blk deviceCheck(allocator, bin, DEVICE_CHECK_MS);
    } else false;
    st.device.store(if (ok) .served else .declined, .release);
    return ok;
}

/// One-line status for `mlx-serve --version`, empty when Splash is not bundled on disk.
pub fn versionStatus(io: std.Io, allocator: std.mem.Allocator, buf: []u8) []const u8 {
    if (comptime builtin.os.tag != .macos) return "";
    const bin = findBinary(io, allocator) orelse return "";
    defer allocator.free(bin);
    if (!available(io, allocator)) return "off (requires M3+ and macOS 26.4+)";
    var version_buf: [64]u8 = undefined;
    const version = bundledVersion(io, allocator, bin, &version_buf) orelse return "on (Metal 4 + DFlash2)";
    return std.fmt.bufPrint(buf, "on ({s}, Metal 4 + DFlash2)", .{version}) catch "on (Metal 4 + DFlash2)";
}

/// The staged `splash.version` (scripts/stage-splash.sh): beside `bin`, or in the app bundle's Resources.
fn bundledVersion(io: std.Io, allocator: std.mem.Allocator, bin: []const u8, buf: []u8) ?[]const u8 {
    const dir = std.fs.path.dirname(bin) orelse return null;
    for ([_][]const []const u8{ &.{ dir, "splash.version" }, &.{ dir, "..", "Resources", "splash", "splash.version" } }) |parts| {
        const p = std.fs.path.join(allocator, parts) catch return null;
        defer allocator.free(p);
        const raw = std.Io.Dir.cwd().readFile(io, p, buf) catch continue;
        return std.mem.trim(u8, raw, " \r\n");
    }
    return null;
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
            if (!std.mem.eql(u8, m, "affine") and !std.mem.eql(u8, m, "mxfp4") and !std.mem.eql(u8, m, "mxfp8") and !std.mem.eql(u8, m, "nvfp4") and !std.mem.eql(u8, m, "gguf"))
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

/// Identifies which of Splash's 9 families a parsed `config.json` belongs to, or null.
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
    if (std.mem.eql(u8, mt, "mistral_large5")) {
        if (hidden == 3072 and layers == 40 and getInt(text, "n_routed_experts") == 512 and vocab == 262_144) return .nemochonk_95b;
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
    return matchConfigObject(parseConfig(a, raw) orelse return null);
}

fn parseConfig(arena: std.mem.Allocator, raw: []const u8) ?std.json.ObjectMap {
    const safe = json_text.quoteNonFiniteIfNeeded(arena, raw) catch return null;
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, safe, .{}) catch return null;
    return if (parsed == .object) parsed.object else null;
}

/// Whether Splash opens a GGUF of `family` trained for the context its derived `config_json` states. Splash compares a
/// Muse-Glimmer's and a NemoChonk's with its own (`nativeContextTokens`, runtime/model/) and refuses any other.
pub fn opensGgufContext(allocator: std.mem.Allocator, family: Family, config_json: []const u8) bool {
    if (family != .muse_glimmer_30b and family != .nemochonk_95b) return true;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const root = parseConfig(arena.allocator(), config_json) orelse return false;
    const text = if (root.get("text_config")) |t| (if (t == .object) t.object else root) else root;
    return getInt(text, "max_position_embeddings") == @as(i64, family.maxContext());
}

fn draftFilePresent(io: std.Io, d: std.Io.Dir, name: []const u8) bool {
    // HF snapshots link the config and weights to blobs outside the snapshot.
    const st = d.statFile(io, name, .{}) catch return false;
    return st.kind == .file and st.size > 0;
}

pub fn isValidDraftDir(io: std.Io, dir: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return false;
    defer d.close(io);
    if (!draftFilePresent(io, d, "config.json")) return false;

    // An interrupted local copy must not shadow a complete draft on another root.
    // The app can finish a CLI pull without removing its marker, or refetch a file in place.
    var weights = false;
    var it = d.iterate();
    entries: while (it.next(io) catch return false) |entry| {
        if (std.mem.cutSuffix(u8, entry.name, ".partial")) |final| {
            if (!draftFilePresent(io, d, final)) return false;
        } else if (std.mem.cutSuffix(u8, entry.name, ".safetensors")) |stem| {
            if (!draftFilePresent(io, d, entry.name)) return false;
            weights = true;
            const of = std.mem.lastIndexOf(u8, stem, "-of-") orelse continue;
            const sep = std.mem.lastIndexOfScalar(u8, stem[0..of], '-') orelse continue;
            const digits = stem[sep + 1 .. of];
            const count = stem[of + "-of-".len ..];
            if (digits.len == 0 or count.len == 0) continue;
            for (digits) |c| if (!std.ascii.isDigit(c)) continue :entries;
            for (count) |c| if (!std.ascii.isDigit(c)) continue :entries;
            const index = std.fmt.parseInt(usize, digits, 10) catch return false;
            const total = std.fmt.parseInt(usize, count, 10) catch return false;
            if (index == 0 or index > total) return false;
            if (total == 1) continue;

            // Each shard needs its own successor, with the last wrapping to the first.
            // This checks each set independently without looping up to a file's claimed total.
            const next = if (index == total) 1 else index + 1;
            const prefix = stem[0 .. sep + 1];
            const tail = entry.name[of..];
            var buf: [std.fs.max_name_bytes]u8 = undefined;
            const sibling = std.fmt.bufPrint(&buf, "{[0]s}{[1]d:0>[2]}{[3]s}", .{ prefix, next, digits.len, tail }) catch return false;
            if (draftFilePresent(io, d, sibling)) continue;
            // Unpadded sets like 1-of-12 wrap from two digits back to one.
            if (index != total or digits[0] == '0' or digits.len == 1) return false;
            const first = std.fmt.bufPrint(&buf, "{s}1{s}", .{ prefix, tail }) catch return false;
            if (!draftFilePresent(io, d, first)) return false;
        }
    }
    return weights;
}

/// Locates a DFlash2 draft directory for `family` on disk:
/// 1. Explicit `explicit_drafter` (returns null immediately if `"off"`).
/// 2. `drafter/` in each of the model's own `folders`, in order.
/// 3. `~/.mlx-serve/drafters/<repo>`.
/// 4. Extra model search roots (`<root>/<repo>`), e.g. `--model-dir` folders.
/// 5. Hugging Face Hub cache (`models--<org>--<repo>/snapshots/<entry>`).
/// Caller frees returned path.
pub fn findDraft(
    io: std.Io,
    allocator: std.mem.Allocator,
    family: Family,
    folders: []const []const u8,
    explicit_drafter: ?[]const u8,
    search_roots: []const []const u8,
) ?[]u8 {
    if (explicit_drafter) |d| {
        if (std.mem.eql(u8, d, "off")) return null;
        if (d.len > 0 and !std.mem.eql(u8, d, "auto")) {
            if (isValidDraftDir(io, d)) return allocator.dupe(u8, d) catch null;
            return null;
        }
    }
    for (folders) |folder| {
        const p = std.fs.path.join(allocator, &.{ folder, "drafter" }) catch continue;
        if (isValidDraftDir(io, p)) return p;
        allocator.free(p);
    }
    const home_slice: []const u8 = if (env.get(.HOME)) |h| std.mem.span(h) else "";
    for (family.draftRepos()) |repo| {
        // ~/.mlx-serve/drafters/<org>/<repo>
        if (home_slice.len > 0) {
            if (std.fs.path.join(allocator, &.{ home_slice, ".mlx-serve", "drafters", repo })) |p| {
                if (isValidDraftDir(io, p)) return p;
                allocator.free(p);
            } else |_| {}
            if (std.fs.path.join(allocator, &.{ home_slice, ".mlx-serve", "models", repo })) |p| {
                if (isValidDraftDir(io, p)) return p;
                allocator.free(p);
            } else |_| {}
        }
        // Extra search roots (e.g. --model-dir)
        for (search_roots) |root| {
            if (root.len == 0) continue;
            if (std.fs.path.join(allocator, &.{ root, repo })) |p| {
                if (isValidDraftDir(io, p)) return p;
                allocator.free(p);
            } else |_| {}
        }
        // Hugging Face cache snapshots
        if (findInHfCache(io, allocator, home_slice, repo)) |p| return p;
    }
    return null;
}

/// The folder of the pack at `dir`: itself, or the one a `.gguf` lies in.
pub fn packFolder(dir: []const u8) []const u8 {
    return if (isGguf(dir)) std.fs.path.dirname(dir) orelse "." else dir;
}

/// Whether the `drafter/` in `folder` is a whole draft. Filling one of its files in place moves no folder's stamp.
pub fn holdsDraft(io: std.Io, allocator: std.mem.Allocator, folder: []const u8) bool {
    const p = std.fs.path.join(allocator, &.{ folder, "drafter" }) catch return false;
    defer allocator.free(p);
    return isValidDraftDir(io, p);
}

/// Which draft of each family `findDraft` would find outside a pack's own folder, as one number.
pub fn draftsStamp(io: std.Io, allocator: std.mem.Allocator, search_roots: []const []const u8) u64 {
    var h = std.hash.Wyhash.init(0);
    for (std.enums.values(Family)) |family| {
        const draft = findDraft(io, allocator, family, &.{}, null, search_roots);
        defer if (draft) |d| allocator.free(d);
        h.update(draft orelse "-");
        h.update("\n");
    }
    return h.final();
}

fn findInHfCache(io: std.Io, allocator: std.mem.Allocator, home: []const u8, repo: []const u8) ?[]u8 {
    const slash = std.mem.indexOfScalar(u8, repo, '/') orelse return null;
    const org = repo[0..slash];
    const name = repo[slash + 1 ..];
    const hub_root: []u8 = blk: {
        if (env.get(.HF_HUB_CACHE)) |v| break :blk allocator.dupe(u8, std.mem.span(v)) catch return null;
        if (env.get(.HF_HOME)) |v| break :blk std.fs.path.join(allocator, &.{ std.mem.span(v), "hub" }) catch return null;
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
        if (isValidDraftDir(io, p)) return p;
        allocator.free(p);
    }
    return null;
}

pub const VISION_MIN_PIXELS: u64 = 65_536;
pub const VISION_MAX_PIXELS: u64 = 4_194_304;
pub const VISION_MAX_ASPECT: u64 = 200;
const VISION_MERGE: u32 = 2;
/// The longer side of the largest image NemoChonk's tower takes.
const PIXTRAL_SIDE: u32 = 1540;
const VISION_MAX_TOKENS: u32 = @intCast((VISION_MAX_PIXELS / (16 * 16)) / 4);

pub const VisionGeom = struct {
    target_h: u32,
    target_w: u32,
    grid_h: u32,
    grid_w: u32,
    content_h: u32 = 0,
    content_w: u32 = 0,
    patch: u32,
    /// Prompt tokens of the image, any between its rows included.
    tokens: u32,
    /// One more prompt token closes each row (`tokens` leaves out the last row's).
    row_ends: bool = false,
    /// Null: each pixel is the mean of the area it covers (`area_average.zig`).
    filter: ?qwen_vision.Filter,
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
        .nemochonk_95b => {
            const patch: u32 = 14;
            const factor: u32 = patch * VISION_MERGE;
            // In f64 as Splash's: dividing by the ratio, then a half to the even side.
            const ratio = @as(f64, @floatFromInt(@max(height, width))) / PIXTRAL_SIDE;
            const fit = struct {
                fn tokens(side: u32, over: f64) u32 {
                    const scaled = if (over > 1) @max(1, area_average.roundHalfEven(@as(f64, @floatFromInt(side)) / over)) else @as(f64, @floatFromInt(side));
                    return (@as(u32, @intFromFloat(scaled)) + factor - 1) / factor;
                }
            }.tokens;
            const rows = fit(height, ratio);
            const cols = fit(width, ratio);
            return .{
                .target_h = rows * factor,
                .target_w = cols * factor,
                .grid_h = rows * VISION_MERGE,
                .grid_w = cols * VISION_MERGE,
                .patch = patch,
                .tokens = rows * (cols + 1) - 1,
                .row_ends = true,
                .filter = null,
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
    else if (geom.filter) |filter|
        try qwen_vision.resizeInterleavedPil(allocator, src_rgb, src_h, src_w, geom.target_h, geom.target_w, 3, filter)
    else
        try area_average.resize(allocator, src_rgb, src_h, src_w, geom.target_h, geom.target_w);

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
    // Anywhere in a weight name: a pack nests its tower (`language_model.`, `model.`, ...).
    for ([_][]const u8{ "vision_tower.", "visual.", "vision_model." }) |n| {
        if (std.mem.indexOf(u8, buf, n) != null) return true;
    }
    return false;
}

/// Whether `config.json` says the pack carries a vision tower Splash's `family` could serve.
pub fn declaresVision(allocator: std.mem.Allocator, family: Family, config_json: []const u8) bool {
    if (family == .flint) return false;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const safe = json_text.quoteNonFiniteIfNeeded(a, config_json) catch return false;
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, safe, .{}) catch return false;
    if (parsed != .object) return false;
    if (parsed.object.get("language_model_only")) |v| if (v == .bool and v.bool) return false;
    const vc = parsed.object.get("vision_config") orelse return false;
    return vc == .object;
}

/// True when `model_dir` declares a vision tower in `config.json` AND carries vision weights in its safetensors.
pub fn hasVisionWeights(io: std.Io, allocator: std.mem.Allocator, family: Family, model_dir: []const u8, config_json: []const u8) bool {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = if (config_json.len > 0) config_json else blk: {
        const p = std.fs.path.join(a, &.{ model_dir, "config.json" }) catch return false;
        break :blk std.Io.Dir.cwd().readFileAlloc(io, p, a, .limited(4 << 20)) catch return false;
    };
    if (!declaresVision(allocator, family, raw)) return false;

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

/// A new directory under `$TMPDIR` only this user can enter. Creation is exclusive, so a directory someone
/// else made is never used. Caller frees the path.
pub fn createPrivateDir(io: std.Io, allocator: std.mem.Allocator) ![]u8 {
    const tmp = std.mem.trimEnd(u8, if (env.get(.TMPDIR)) |t| std.mem.span(t) else "/tmp", "/");
    const private: std.Io.File.Permissions = if (builtin.os.tag == .windows) .default_dir else .fromMode(0o700);
    for (0..1000) |_| {
        const seq = process.get().assembly_seq.fetchAdd(1, .monotonic);
        // Windows' `pid_t` is a HANDLE; there the counter and the exclusive create keep names apart.
        const pid: u64 = if (builtin.os.tag == .windows) 0 else @intCast(std.c.getpid());
        const path = try std.fmt.allocPrint(allocator, "{s}/mlx-serve-splash-{d}-{d}", .{ tmp, pid, seq });
        errdefer allocator.free(path);
        std.Io.Dir.cwd().createDir(io, path, private) catch |err| switch (err) {
            error.PathAlreadyExists => {
                allocator.free(path);
                continue;
            },
            else => return err,
        };
        return path;
    }
    return error.PathAlreadyExists;
}

/// Whether the model is one `.gguf` file, not a pack folder.
pub fn isGguf(model_path: []const u8) bool {
    return std.mem.endsWith(u8, model_path, ".gguf");
}

/// Where Splash reads the vision tower from: nowhere, the pack's own safetensors, or a GGUF projector.
pub const Vision = union(enum) { none, pack, mmproj: []const u8 };

/// Creates a zero-copy Splash assembly directory holding `model.json` plus symlinks for `config.json`,
/// `target/`, `draft/`, and (unless `vision` is none) `vision/`. Caller cleans up via `removeAssembly`.
/// A `.gguf` has no `config.json` to link: `config_json`, derived from its header, is written instead.
pub fn createAssembly(
    io: std.Io,
    allocator: std.mem.Allocator,
    model_name: []const u8,
    model_path: []const u8,
    config_json: []const u8,
    draft_path: []const u8,
    vision: Vision,
) ![]u8 {
    const cwd = std.Io.Dir.cwd();
    // Link targets are absolute: a relative one would resolve from inside the assembly.
    const model_dir = try cwd.realPathFileAlloc(io, model_path, allocator);
    defer allocator.free(model_dir);
    const draft_dir = try cwd.realPathFileAlloc(io, draft_path, allocator);
    defer allocator.free(draft_dir);
    const dir_path = try createPrivateDir(io, allocator);
    errdefer allocator.free(dir_path);
    errdefer cwd.deleteTree(io, dir_path) catch {};

    const gguf = isGguf(model_path);
    const cfg_dst = try std.fs.path.join(allocator, &.{ dir_path, "config.json" });
    defer allocator.free(cfg_dst);
    const target_dst = try std.fs.path.join(allocator, &.{ dir_path, "target" });
    defer allocator.free(target_dst);
    const draft_dst = try std.fs.path.join(allocator, &.{ dir_path, "draft" });
    defer allocator.free(draft_dst);

    if (gguf) {
        // Splash reads sizes from `text_config` alone; some archs' derived config is flat.
        const flat = std.mem.indexOf(u8, config_json, "\"text_config\"") == null;
        const cfg = try std.mem.concat(allocator, u8, if (flat) &.{ "{\"text_config\":", config_json, "}" } else &.{config_json});
        defer allocator.free(cfg);
        try cwd.writeFile(io, .{ .sub_path = cfg_dst, .data = cfg });
        // Splash reads every `.gguf` in `target/`; the file's own folder may hold other quants.
        const file_dst = try std.fs.path.join(allocator, &.{ target_dst, std.fs.path.basename(model_path) });
        defer allocator.free(file_dst);
        try cwd.createDir(io, target_dst, .default_dir);
        try cwd.symLink(io, model_dir, file_dst, .{});
    } else {
        const cfg_src = try std.fs.path.join(allocator, &.{ model_dir, "config.json" });
        defer allocator.free(cfg_src);
        try cwd.symLink(io, cfg_src, cfg_dst, .{});
        try cwd.symLink(io, model_dir, target_dst, .{ .is_directory = true });
    }
    try cwd.symLink(io, draft_dir, draft_dst, .{ .is_directory = true });
    const vision_dst = try std.fs.path.join(allocator, &.{ dir_path, "vision" });
    defer allocator.free(vision_dst);
    switch (vision) {
        .none => {},
        .pack => try cwd.symLink(io, model_dir, vision_dst, .{ .is_directory = true }),
        .mmproj => |path| {
            const file = try cwd.realPathFileAlloc(io, path, allocator);
            defer allocator.free(file);
            const file_dst = try std.fs.path.join(allocator, &.{ vision_dst, "mmproj.gguf" });
            defer allocator.free(file_dst);
            try cwd.createDir(io, vision_dst, .default_dir);
            try cwd.symLink(io, file, file_dst, .{});
        },
    }

    const manifest = try std.json.Stringify.valueAlloc(allocator, .{
        .version = @as(u32, 1),
        .model = model_name,
        .target_format = if (gguf) "gguf" else "mlx-affine",
        .vision_format = switch (vision) {
            .none => "none",
            .pack => "safetensors",
            .mmproj => "gguf",
        },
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
    try testing.expectEqual(@as(?Family, .nemochonk_95b), matchConfigObject(try parseObj(a,
        \\{"model_type":"mistral_large5","text_config":{"model_type":"mistral_large5","hidden_size":3072,"num_hidden_layers":40,"n_routed_experts":512,"vocab_size":262144},"quantization":{"bits":4,"group_size":64}}
    )));
    // A larger model of the same model_type is not the Nano.
    try testing.expectEqual(@as(?Family, null), matchConfigObject(try parseObj(a,
        \\{"model_type":"mistral_large5","text_config":{"model_type":"mistral_large5","hidden_size":4096,"num_hidden_layers":48,"n_routed_experts":512,"vocab_size":262144}}
    )));
    // Sushi STQ pack must be declined so Sushi serves it.
    try testing.expectEqual(@as(?Family, null), matchConfigObject(try parseObj(a,
        \\{"model_type":"qwen4_moe","expert_quant":{"format":"stq"},"text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":40,"num_experts":256,"vocab_size":248320}}
    )));
    // bitsandbytes declined.
    try testing.expectEqual(@as(?Family, null), matchConfigObject(try parseObj(a,
        \\{"model_type":"qwen3_5","quantization_config":{"quant_method":"bitsandbytes"},"text_config":{"model_type":"qwen3_5_text","hidden_size":5120,"num_hidden_layers":64,"vocab_size":248320}}
    )));
    // A GGUF's config, as its header derives it.
    try testing.expectEqual(@as(?Family, .muse_glimmer_30b), matchConfigObject(try parseObj(a,
        \\{"model_type":"muse_glimmer_text","hidden_size":6656,"num_hidden_layers":52,"vocab_size":202048,"quantization":{"group_size":32,"bits":4,"mode":"gguf"}}
    )));
    // Wrong size declined.
    try testing.expectEqual(@as(?Family, null), matchConfigObject(try parseObj(a,
        \\{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","hidden_size":1024,"num_hidden_layers":28,"vocab_size":248320}}
    )));
}

test "families: a draft is offered only where one was seen loading, from the repo the lookup searches first" {
    try testing.expectEqualStrings("incoai/Qwen4-35B-A3B-DFlash2", Family.qwen4_35b.draftOffer().?.repo);
    for (std.enums.values(Family)) |f| if (f.draftOffer()) |o| {
        try testing.expectEqualStrings(f.draftRepos()[0], o.repo);
        try testing.expect(o.bytes > 100 << 20 and std.mem.startsWith(u8, o.license, "Apache 2.0"));
    };
    for ([_]Family{ .qwen38_flash_next, .qwen35_122b, .inkling2_mini, .flint }) |f| try testing.expect(f.draftOffer() == null);
}

test "families: a half-pulled NemoChonk draft does not hide a complete copy on another root" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const repo = "tlwu/NemoChonk-Nano-95B-A7B-DFlash2";
    try tmp.dir.createDirPath(io, "model/drafter");
    try tmp.dir.writeFile(io, .{ .sub_path = "model/drafter/config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model/drafter/.pull-incomplete", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model/drafter/model-00001-of-00002.safetensors", .data = "a" });
    try tmp.dir.createDirPath(io, "roots/" ++ repo);
    try tmp.dir.writeFile(io, .{ .sub_path = "roots/" ++ repo ++ "/config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "roots/" ++ repo ++ "/model.safetensors", .data = "x" });

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const model = try std.fs.path.join(a, &.{ base, "model" });
    const local = try std.fs.path.join(a, &.{ model, "drafter" });
    const roots = try std.fs.path.join(a, &.{ base, "roots" });
    const found = findDraft(io, a, .nemochonk_95b, &.{model}, null, &.{roots}) orelse return error.DraftNotFound;
    try testing.expect(std.mem.endsWith(u8, found, repo));
    try testing.expect(findDraft(io, a, .nemochonk_95b, &.{model}, local, &.{roots}) == null);

    // Completed by the app, with the marker still present.
    try tmp.dir.writeFile(io, .{ .sub_path = "model/drafter/model-00002-of-00002.safetensors", .data = "b" });
    try testing.expectEqualStrings(local, findDraft(io, a, .nemochonk_95b, &.{model}, null, &.{roots}) orelse return error.DraftNotFound);
}

test "families: a NemoChonk draft needs nonempty files and accepts snapshot links" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "" });
    try testing.expect(findDraft(io, a, .nemochonk_95b, &.{}, dir, &.{}) == null);
    try tmp.dir.deleteFile(io, "model.safetensors");
    try tmp.dir.symLink(io, "blob", "model.safetensors", .{});
    try testing.expect(findDraft(io, a, .nemochonk_95b, &.{}, dir, &.{}) == null);
    try tmp.dir.writeFile(io, .{ .sub_path = "blob", .data = "x" });
    try testing.expect(findDraft(io, a, .nemochonk_95b, &.{}, dir, &.{}) != null);
    try tmp.dir.writeFile(io, .{ .sub_path = "extra.safetensors.partial", .data = "y" });
    try testing.expect(findDraft(io, a, .nemochonk_95b, &.{}, dir, &.{}) == null);
    try tmp.dir.writeFile(io, .{ .sub_path = "extra.safetensors", .data = "y" });
    try testing.expect(findDraft(io, a, .nemochonk_95b, &.{}, dir, &.{}) != null);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "" });
    try testing.expect(findDraft(io, a, .nemochonk_95b, &.{}, dir, &.{}) == null);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
    try tmp.dir.createDirPath(io, "folder.safetensors");
    try testing.expect(findDraft(io, a, .nemochonk_95b, &.{}, dir, &.{}) == null);
}

test "families: unrelated numbered files cannot complete a NemoChonk draft" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00002.safetensors", .data = "a" });
    try tmp.dir.writeFile(io, .{ .sub_path = "other-00001-of-00002.safetensors", .data = "b" });
    try testing.expect(findDraft(io, a, .nemochonk_95b, &.{}, dir, &.{}) == null);
    try tmp.dir.deleteFile(io, "other-00001-of-00002.safetensors");
    try tmp.dir.writeFile(io, .{ .sub_path = "other-00001-of-00001.safetensors", .data = "b" });
    try testing.expect(findDraft(io, a, .nemochonk_95b, &.{}, dir, &.{}) == null);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00002-of-00002.safetensors", .data = "c" });
    try testing.expect(findDraft(io, a, .nemochonk_95b, &.{}, dir, &.{}) != null);
    try tmp.dir.deleteFile(io, "model-00001-of-00002.safetensors");
    try testing.expect(findDraft(io, a, .nemochonk_95b, &.{}, dir, &.{}) == null);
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
    try testing.expectEqual(@as(?[]u8, null), findDraft(io, testing.allocator, .qwen4_35b, &.{model_dir}, "off", &.{roots_dir}));
    // Finds draft in search_roots.
    const found = findDraft(io, testing.allocator, .qwen4_35b, &.{model_dir}, null, &.{roots_dir}) orelse return error.DraftNotFound;
    defer testing.allocator.free(found);
    try testing.expect(std.mem.endsWith(u8, found, "incoai/Qwen4-35B-A3B-DFlash2"));

    // Assembly creation and cleanup (text-only).
    const asm_dir = try createAssembly(io, testing.allocator, "test/qwen4", model_dir, "", found, .none);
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
    const asm_vis = try createAssembly(io, testing.allocator, "test/qwen4-vl", model_dir, "", found, .pack);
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

    // NemoChonk covers the image with 28-pixel tokens, one more closing each row; its longer side is at most 1540.
    const nemo = visionGeometry(.nemochonk_95b, 487, 730).?;
    try testing.expectEqual(@as(u32, 36), nemo.grid_h);
    try testing.expectEqual(@as(u32, 54), nemo.grid_w);
    try testing.expectEqual(@as(u32, 18 * 27 + 17), nemo.tokens);
    const large = visionGeometry(.nemochonk_95b, 1540, 3080).?;
    try testing.expectEqual(@as(u32, 1540), large.target_w);
    try testing.expectEqual(@as(u32, 784), large.target_h);

    // prepareVisionImage produces exact grid_h*patch * grid_w*patch * 3 bytes and deterministic digest.
    const src = try testing.allocator.alloc(u8, 64 * 64 * 3);
    defer testing.allocator.free(src);
    @memset(src, 128);
    const prep = try prepareVisionImage(testing.allocator, .qwen4_35b, src, 64, 64);
    defer testing.allocator.free(prep.pixels);
    try testing.expectEqual(@as(usize, 256 * 256 * 3), prep.pixels.len);
    try testing.expect(prep.digest_lo != 0 or prep.digest_hi != 0);
}

test "families: NemoChonk's image grid, pixels and digest are Splash 1.9.3's own" {
    // Golden: Splash 0f6074d4's `pixtral_size`, `average` and `digest` (server/images.py) on the same RGB.
    const a = testing.allocator;
    for ([_]struct { h: u32, w: u32, out: [2]u32, tokens: u32, lo: u64, hi: u64, mid: [3]u8, last: [3]u8 }{
        // 786 scales to 756.525: cut to 756 it would lose a column (a row, turned).
        .{ .h = 1600, .w = 786, .out = .{ 1540, 784 }, .tokens = 55 * 29 - 1, .lo = 0x558b055ece91f0d1, .hi = 0x613b50b7c8ad2112, .mid = .{ 187, 110, 9 }, .last = .{ 24, 84, 10 } },
        .{ .h = 786, .w = 1600, .out = .{ 784, 1540 }, .tokens = 28 * 56 - 1, .lo = 0x8688d3b8fbf43140, .hi = 0x438878b28d0a17f5, .mid = .{ 58, 172, 35 }, .last = .{ 250, 218, 63 } },
        // Under 1540 an image only grows, to whole tokens.
        .{ .h = 30, .w = 45, .out = .{ 56, 56 }, .tokens = 2 * 3 - 1, .lo = 0x8dd3ab8350dcec63, .hi = 0x7f53624d4fe6e8d8, .mid = .{ 208, 134, 72 }, .last = .{ 86, 105, 166 } },
    }) |c| {
        const rgb = try a.alloc(u8, @as(usize, c.h) * c.w * 3);
        defer a.free(rgb);
        for (0..c.h) |y| for (0..c.w) |x| for (0..3) |k| {
            rgb[(y * c.w + x) * 3 + k] = @truncate(x * (7 + 4 * k) + y * (13 + 6 * k) + x * y / (3 + k) + 31 * k);
        };
        const prep = try prepareVisionImage(a, .nemochonk_95b, rgb, c.h, c.w);
        defer a.free(prep.pixels);
        try testing.expectEqual(c.out, [2]u32{ prep.geom.target_h, prep.geom.target_w });
        try testing.expectEqual(c.tokens, prep.geom.tokens);
        const mid = (@as(usize, c.out[0] / 2) * c.out[1] + c.out[1] / 2) * 3;
        try testing.expectEqualSlices(u8, &c.mid, prep.pixels[mid..][0..3]);
        try testing.expectEqualSlices(u8, &c.last, prep.pixels[prep.pixels.len - 3 ..]);
        try testing.expectEqual([2]u64{ c.lo, c.hi }, [2]u64{ prep.digest_lo, prep.digest_hi });
    }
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

test "families: the assembly is a private dir under TMPDIR whose links resolve, also from relative paths" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "model");
    try tmp.dir.createDirPath(io, "draft");
    try tmp.dir.createDirPath(io, "tmpdir");
    try tmp.dir.writeFile(io, .{ .sub_path = "model/config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "draft/config.json", .data = "{}" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const tmpdir = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/tmpdir", .{base}, 0);
    defer testing.allocator.free(tmpdir);
    var saved = env.override(.TMPDIR, tmpdir.ptr);
    defer saved.restore();

    // Relative to the working directory, as `--drafter ./draft` or `--model ./model` give them.
    const model_dir = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}/model", .{tmp.sub_path});
    defer testing.allocator.free(model_dir);
    const draft_dir = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}/draft", .{tmp.sub_path});
    defer testing.allocator.free(draft_dir);
    const asm_dir = try createAssembly(io, testing.allocator, "m", model_dir, "", draft_dir, .pack);
    defer {
        removeAssembly(io, asm_dir);
        testing.allocator.free(asm_dir);
    }
    try testing.expect(std.mem.startsWith(u8, asm_dir, tmpdir));
    const st = try std.Io.Dir.cwd().statFile(io, asm_dir, .{});
    try testing.expectEqual(@as(u32, 0o700), @as(u32, st.permissions.toMode()) & 0o777);
    var dir = try std.Io.Dir.cwd().openDir(io, asm_dir, .{});
    defer dir.close(io);
    for ([_][]const u8{ "config.json", "target/config.json", "draft/config.json", "vision/config.json", "model.json" }) |name|
        _ = try dir.statFile(io, name, .{});
    // Removing the assembly removes the links, never what they point at.
    removeAssembly(io, asm_dir);
    _ = try tmp.dir.statFile(io, "model/config.json", .{});
    _ = try tmp.dir.statFile(io, "draft/config.json", .{});
}

test "families: a GGUF's assembly holds the file alone and the config its header states" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "draft");
    try tmp.dir.writeFile(io, .{ .sub_path = "m.gguf", .data = "GGUF" });
    try tmp.dir.writeFile(io, .{ .sub_path = "another.gguf", .data = "GGUF" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const file = try std.fs.path.join(testing.allocator, &.{ base, "m.gguf" });
    defer testing.allocator.free(file);
    const draft = try std.fs.path.join(testing.allocator, &.{ base, "draft" });
    defer testing.allocator.free(draft);
    const asm_dir = try createAssembly(io, testing.allocator, "m.gguf", file, "{\"model_type\":\"muse_glimmer_text\"}", draft, .none);
    defer {
        removeAssembly(io, asm_dir);
        testing.allocator.free(asm_dir);
    }
    var dir = try std.Io.Dir.cwd().openDir(io, asm_dir, .{});
    defer dir.close(io);
    var small: [256]u8 = undefined;
    try testing.expectEqualStrings("{\"text_config\":{\"model_type\":\"muse_glimmer_text\"}}", try dir.readFile(io, "config.json", &small));
    try testing.expect(std.mem.indexOf(u8, try dir.readFile(io, "model.json", &small), "\"target_format\":\"gguf\"") != null);
    _ = try dir.statFile(io, "target/m.gguf", .{});
    try testing.expectError(error.FileNotFound, dir.statFile(io, "target/another.gguf", .{}));
    try testing.expectError(error.FileNotFound, dir.statFile(io, "vision", .{}));
}

test "families: a GGUF's projector is linked alone under the name Splash reads, and a missing one leaves no assembly" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "draft");
    try tmp.dir.createDirPath(io, "tmpdir");
    try tmp.dir.writeFile(io, .{ .sub_path = "m.gguf", .data = "GGUF" });
    try tmp.dir.writeFile(io, .{ .sub_path = "mmproj-m.gguf", .data = "tower" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const tmpdir = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/tmpdir", .{base}, 0);
    defer testing.allocator.free(tmpdir);
    var saved = env.override(.TMPDIR, tmpdir.ptr);
    defer saved.restore();
    const file = try std.fs.path.join(testing.allocator, &.{ base, "m.gguf" });
    defer testing.allocator.free(file);
    const draft = try std.fs.path.join(testing.allocator, &.{ base, "draft" });
    defer testing.allocator.free(draft);
    // Relative to the working directory, as `--model ./m.gguf` finds it.
    const tower = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}/mmproj-m.gguf", .{tmp.sub_path});
    defer testing.allocator.free(tower);
    const cfg = "{\"text_config\":{},\"vision_config\":{}}";
    const asm_dir = try createAssembly(io, testing.allocator, "m.gguf", file, cfg, draft, .{ .mmproj = tower });
    {
        defer {
            removeAssembly(io, asm_dir);
            testing.allocator.free(asm_dir);
        }
        var dir = try std.Io.Dir.cwd().openDir(io, asm_dir, .{});
        defer dir.close(io);
        var small: [256]u8 = undefined;
        try testing.expectEqualStrings(cfg, try dir.readFile(io, "config.json", &small));
        try testing.expect(std.mem.indexOf(u8, try dir.readFile(io, "model.json", &small), "\"vision_format\":\"gguf\"") != null);
        try testing.expectEqualStrings("tower", try dir.readFile(io, "vision/mmproj.gguf", &small));
        try testing.expectError(error.FileNotFound, dir.statFile(io, "target/mmproj-m.gguf", .{}));
    }
    try testing.expectError(error.FileNotFound, createAssembly(io, testing.allocator, "m.gguf", file, cfg, draft, .{ .mmproj = "/nowhere/mmproj.gguf" }));
    var left = try tmp.dir.openDir(io, "tmpdir", .{ .iterate = true });
    defer left.close(io);
    var it = left.iterate();
    try testing.expect(try it.next(io) == null);
}

test "families: device-check answers by its exit and is given up on when it hangs" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const scripts = [_]struct { name: []const u8, body: []const u8, ok: bool }{
        .{ .name = "yes", .body = "#!/bin/sh\nexit 0\n", .ok = true },
        .{ .name = "no", .body = "#!/bin/sh\nexit 1\n", .ok = false },
        .{ .name = "hang", .body = "#!/bin/sh\nexec /bin/sleep 30\n", .ok = false },
    };
    for (scripts) |sc| {
        try tmp.dir.writeFile(io, .{ .sub_path = sc.name, .data = sc.body, .flags = .{ .permissions = .executable_file } });
        const bin = try std.fs.path.join(testing.allocator, &.{ base, sc.name });
        defer testing.allocator.free(bin);
        const start = std.Io.Timestamp.now(io, .awake);
        try testing.expectEqual(sc.ok, deviceCheck(testing.allocator, bin, 2_000));
        try testing.expect(start.untilNow(io, .awake).toMilliseconds() < 8_000);
    }
}

test "families: a declared vision tower without its weights is seen" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    const cfg = "{\"vision_config\":{}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"model.layers.0.w\":\"a\"}}" });
    try testing.expect(containsVisionKey("{\"weight_map\":{\"language_model.vision_tower.blocks.0.w\":\"a\"}}"));
    try testing.expect(containsVisionKey("{\"model.visual.patch_embed.w\":{}}"));
    try testing.expect(!containsVisionKey("{\"model.layers.0.mlp.gate_proj.weight\":{}}"));
    try testing.expect(declaresVision(testing.allocator, .qwen4_35b, cfg));
    try testing.expect(!hasVisionWeights(io, testing.allocator, .qwen4_35b, dir, cfg));
    try testing.expect(!declaresVision(testing.allocator, .flint, cfg));
    try testing.expect(!declaresVision(testing.allocator, .qwen4_35b, "{\"vision_config\":{},\"language_model_only\":true}"));
    try testing.expect(!declaresVision(testing.allocator, .qwen4_35b, "{}"));
}

test "families: available works even when called with global_single_threaded Io" {
    // Regression: C-ABI probe passes global_single_threaded.io() whose allocator is .failing;
    // available() must use its own allocator-backed Threaded Io so device-check does not OOM.
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const saved = process.get().device.load(.acquire);
    defer process.get().device.store(saved, .release);
    process.get().device.store(.unchecked, .release);
    const bin = findBinary(testing.io, testing.allocator) orelse return error.SkipZigTest;
    testing.allocator.free(bin);
    // Verifying it completes and records an answer without OOM; on M3+ macOS 26.4+ it returns true.
    _ = available(std.Io.Threaded.global_single_threaded.io(), testing.allocator);
    try testing.expect(process.get().device.load(.acquire) != .unchecked);
}

test "families: the staged version is read beside the binary or from the app bundle's Resources" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    var base_buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = base_buf[0..try tmp.dir.realPath(io, &base_buf)];
    try tmp.dir.createDirPath(io, "lib");
    try tmp.dir.createDirPath(io, "Contents/Frameworks");
    try tmp.dir.createDirPath(io, "Contents/Resources/splash");
    try tmp.dir.writeFile(io, .{ .sub_path = "lib/splash.version", .data = "1.9.2\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "Contents/Resources/splash/splash.version", .data = "2.0.0\n" });
    var buf: [64]u8 = undefined;
    for ([_]struct { bin: []const u8, want: ?[]const u8 }{
        .{ .bin = "lib/splash", .want = "1.9.2" },
        .{ .bin = "Contents/Frameworks/splash", .want = "2.0.0" },
        .{ .bin = "splash", .want = null },
    }) |case| {
        const bin = try std.fs.path.join(testing.allocator, &.{ base, case.bin });
        defer testing.allocator.free(bin);
        const got = bundledVersion(io, testing.allocator, bin, &buf);
        if (case.want) |w| try testing.expectEqualStrings(w, got.?) else try testing.expect(got == null);
    }
}
