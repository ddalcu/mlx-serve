//! GGUF files served on the regular MLX path.
//! The file stands in for a model dir: config.json, tokenizer.json,
//! tokenizer_config.json and generation_config.json are rebuilt from its
//! metadata, and its tensors load as raw ggml blocks that
//! `Transformer.qmatmul` runs through custom kernels.
//! Anything the module can't serve stays with the embedded engines.
const std = @import("std");
const gguf = @import("root.zig");
const log = @import("../../util/log.zig");
const mlx = @import("../../../mlx/ffi.zig");
const gguf_files = @import("files.zig");
const splash_file = @import("splash_file.zig");

pub const kernels = gguf.kernels;

/// Process-wide under `-Dunits` (sdk/util/shared.zig): one copy in the host.
const ClaimState = struct {
    /// Opt-in (`--mlx-gguf`); `--engine llama` keeps it off.
    enabled: bool = false,
    /// Test hook: off, every tensor keeps its ggml blocks and every A_log the file's dtype, the weights the GGUF-file
    /// proofs' tapes were recorded over (`plugins/lfm2/proof.zig` `openGguf`).
    mlx_layouts: bool = true,
};
pub const claimState_shared = @import("../../util/shared.zig").Shared(ClaimState, "gguf_claim", .{}, @This());
pub inline fn claimState() *ClaimState {
    return claimState_shared.get();
}

/// Resolved .gguf path when this engine serves `model_dir`, else null. Caller frees.
pub fn servablePath(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) ?[]u8 {
    if (comptime @import("builtin").os.tag == .windows) return null; // no Metal, no CUDA kernels there
    if (!claimState().enabled or !gguf_files.isGgufModelPath(io, model_dir)) return null;
    const path = gguf_files.resolveGgufFile(io, allocator, model_dir) catch return null;
    var f = gguf.gguf.File.open(allocator, path) catch {
        allocator.free(path);
        return null;
    };
    defer f.deinit();
    var buf: [256]u8 = undefined;
    if (gguf.meta.unsupportedReason(&f, &buf, &gguf.kernels.available)) |why| {
        log.debug("[gguf] mlx engine declines {s}: {s}\n", .{ path, why });
        allocator.free(path);
        return null;
    }
    return path;
}

pub const Sidecar = enum { config, tokenizer, tokenizer_config, generation_config };

/// The JSON a model dir would hold in `<which>.json`, null when `model_dir`
/// is not ours. Caller frees.
pub fn sidecar(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, which: Sidecar) !?[]u8 {
    if (comptime @import("builtin").os.tag == .windows) return null; // no Metal, no CUDA kernels there
    const path = servablePath(io, allocator, model_dir) orelse return null;
    defer allocator.free(path);
    var f = try gguf.gguf.File.open(allocator, path);
    defer f.deinit();
    return switch (which) {
        .config => try configJson(io, allocator, &f, path),
        .tokenizer => try gguf.meta.tokenizerJson(allocator, &f),
        .tokenizer_config => try gguf.meta.tokenizerConfigJson(allocator, &f),
        .generation_config => try gguf.meta.generationConfigJson(allocator, &f),
    };
}

/// The config.json the GGUF at `path` stands in for, whichever engine serves it; `tower`: with the vision keys of the
/// projector `splashTower` found. Caller frees.
pub fn derivedConfig(allocator: std.mem.Allocator, path: []const u8, tower: bool) ![]u8 {
    var f = try gguf.gguf.File.open(allocator, path);
    defer f.deinit();
    return standInConfig(allocator, &f, tower);
}

fn standInConfig(allocator: std.mem.Allocator, f: *const gguf.gguf.File, tower: bool) ![]u8 {
    const arch = try gguf.gguf_arch.Arch.read(f);
    return if (arch == .nemochonk) gguf.gguf_arch.nemochonk.configJson(allocator, arch.nemochonk, tower) else arch.configJson(allocator);
}

/// Whether the GGUF at `path` is one file Splash's reader opens (`splash_file.check`), whatever its family.
pub fn splashReads(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !void {
    var f = try gguf.gguf.File.open(allocator, path);
    defer f.deinit();
    try splash_file.check(io, allocator, path, &f);
}

/// The chat template in the GGUF at `path`, null when it has none. Caller frees.
pub fn chatTemplate(allocator: std.mem.Allocator, path: []const u8) !?[]u8 {
    var f = try gguf.gguf.File.open(allocator, path);
    defer f.deinit();
    return try allocator.dupe(u8, f.getString("tokenizer.chat_template") orelse return null);
}

/// The files the model registered at `path` and launched as `launched` ("" = by no other name) goes by, each name a
/// `.gguf` or its folder: the launched file, the registered one, then the file a link there leads to. Every load and
/// listing searches the folders around them in this order for what belongs to the model.
pub const ModelFiles = struct {
    all: [3][]u8,

    pub fn of(io: std.Io, allocator: std.mem.Allocator, launched: []const u8, path: []const u8) ?ModelFiles {
        if (comptime @import("builtin").os.tag == .windows) return null;
        const registered = ggufAt(io, allocator, path) orelse return null;
        const real = realFile(io, allocator, registered) orelse {
            allocator.free(registered);
            return null;
        };
        const first = ggufAt(io, allocator, launched) orelse allocator.dupe(u8, registered) catch {
            allocator.free(registered);
            allocator.free(real);
            return null;
        };
        return .{ .all = .{ first, registered, real } };
    }

    pub fn deinit(self: ModelFiles, allocator: std.mem.Allocator) void {
        for (self.all) |f| allocator.free(f);
    }
};

fn realFile(io: std.Io, allocator: std.mem.Allocator, path: []const u8) ?[]u8 {
    const real = std.Io.Dir.cwd().realPathFileAlloc(io, path, allocator) catch return null;
    defer allocator.free(real);
    return allocator.dupe(u8, real) catch null;
}

/// The projector Splash loads with the model registered at `path` and launched as `launched`: one that fits, beside the
/// first of its `ModelFiles`, else one folder up, else the same around the next. Builds
/// of one projector, all of the same name, are the first by file name; any others are ambiguous, and none is taken. Null
/// for an arch whose projector Splash is not given. Caller frees.
pub fn splashTower(io: std.Io, allocator: std.mem.Allocator, launched: []const u8, path: []const u8) ?[]u8 {
    if (comptime @import("builtin").os.tag == .windows) return null;
    const files = ModelFiles.of(io, allocator, launched, path) orelse return null;
    defer files.deinit(allocator);
    {
        var f = gguf.gguf.File.open(allocator, files.all[1]) catch return null;
        defer f.deinit();
        if (!std.mem.eql(u8, f.getString("general.architecture") orelse "", gguf.gguf_arch.nemochonk.arch_name)) return null;
    }
    for (files.all) |file| {
        const dir = std.fs.path.dirname(file) orelse "";
        for ([_]?[]const u8{ dir, std.fs.path.dirname(dir) }) |folder| switch (towerIn(io, allocator, folder orelse continue, std.fs.path.basename(file))) {
            .none => {},
            .one => |tower| return tower,
            .ambiguous => return null,
        };
    }
    return null;
}

/// The model file `name` is or, as a folder, holds.
fn ggufAt(io: std.Io, allocator: std.mem.Allocator, name: []const u8) ?[]u8 {
    if (!std.mem.endsWith(u8, name, ".gguf") and !std.fs.path.isAbsolute(name)) return null;
    return gguf_files.resolveGgufFile(io, allocator, name) catch null;
}

const Tower = union(enum) { none, one: []u8, ambiguous };

fn towerIn(io: std.Io, allocator: std.mem.Allocator, folder: []const u8, skip: []const u8) Tower {
    const found = gguf_files.visionSidecars(io, allocator, folder, skip) catch return .none;
    defer {
        for (found) |p| allocator.free(p);
        allocator.free(found);
    }
    var first: ?gguf.gguf.File = null;
    defer if (first) |*f| f.deinit();
    var tower: []const u8 = "";
    for (found) |p| {
        var f = gguf.gguf.File.open(allocator, p) catch continue;
        fitsTower(io, allocator, p, &f) catch |err| {
            log.debug("[gguf] {s} is not a projector Splash loads with this model ({s})\n", .{ p, @errorName(err) });
            f.deinit();
            continue;
        };
        const kept = if (first) |*k| k else {
            first = f;
            tower = p;
            continue;
        };
        defer f.deinit();
        if (oneProjector(kept, &f) or oneFile(io, tower, p)) continue;
        log.warn("[gguf] ambiguous projectors {s} and {s}: images are off until one is left\n", .{ tower, p });
        return .ambiguous;
    }
    return if (first != null) .{ .one = allocator.dupe(u8, tower) catch return .none } else .none;
}

fn fitsTower(io: std.Io, allocator: std.mem.Allocator, path: []const u8, f: *const gguf.gguf.File) !void {
    try gguf.gguf_arch.nemochonk.checkTower(f);
    try splash_file.check(io, allocator, path, f);
}

/// Two builds of one projector say so by one name; a missing name says nothing.
fn oneProjector(a: *const gguf.gguf.File, b: *const gguf.gguf.File) bool {
    const name = a.getString("general.name") orelse return false;
    return name.len > 0 and std.mem.eql(u8, name, b.getString("general.name") orelse return false);
}

/// Links to one file are one file.
fn oneFile(io: std.Io, a: []const u8, b: []const u8) bool {
    var bufs: [2][std.fs.max_path_bytes]u8 = undefined;
    const real_a = bufs[0][0 .. std.Io.Dir.cwd().realPathFile(io, a, &bufs[0]) catch return false];
    const real_b = bufs[1][0 .. std.Io.Dir.cwd().realPathFile(io, b, &bufs[1]) catch return false];
    return std.mem.eql(u8, real_a, real_b);
}

/// Writes the model dir's JSON files the GGUF at `path` stands in for into `dir` (`tower` as in `derivedConfig`).
pub fn writeSidecars(io: std.Io, allocator: std.mem.Allocator, path: []const u8, tower: bool, dir: std.Io.Dir) !void {
    var f = try gguf.gguf.File.open(allocator, path);
    defer f.deinit();
    for (std.enums.values(Sidecar)) |which| {
        const json: []u8 = switch (which) {
            .config => try standInConfig(allocator, &f, tower),
            .tokenizer => try gguf.meta.tokenizerJson(allocator, &f),
            .tokenizer_config => try gguf.meta.tokenizerConfigJson(allocator, &f),
            .generation_config => try gguf.meta.generationConfigJson(allocator, &f) orelse continue,
        };
        defer allocator.free(json);
        var name: [64]u8 = undefined;
        try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name, "{s}.json", .{@tagName(which)}), .data = json });
    }
}

/// The set's config.json; a DeepSeek-V4.1 set's carries the DSpark keys of the stage bundle and the tower of the
/// vision GGUF beside it.
fn configJson(io: std.Io, allocator: std.mem.Allocator, f: *const gguf.gguf.File, path: []const u8) ![]u8 {
    const arch = try gguf.gguf_arch.Arch.read(f);
    if (arch == .inkling2) {
        var ds: ?gguf.gguf_arch.inkling2.Dspark = null;
        if (mtpHead(io, allocator, f, path)) |head| {
            defer allocator.free(head);
            var h = try gguf.gguf.File.open(allocator, head);
            defer h.deinit();
            ds = try gguf.gguf_arch.inkling2.Dspark.read(&h, arch.inkling2);
        }
        return gguf.gguf_arch.inkling2.configJson(allocator, arch.inkling2, ds);
    }
    if (arch != .deepseek41) return gguf.meta.configJson(allocator, f);
    const ds41 = gguf.gguf_arch.deepseek41;
    var ds: ?ds41.Dspark = null;
    if (mtpHead(io, allocator, f, path)) |head| {
        defer allocator.free(head);
        var h = try gguf.gguf.File.open(allocator, head);
        defer h.deinit();
        ds = try ds41.Dspark.read(&h, arch.deepseek41);
    }
    var vision: ?ds41.Vision = null;
    if (visionTower(io, allocator, f, path)) |tower| {
        defer allocator.free(tower);
        var v = try gguf.gguf.File.open(allocator, tower);
        defer v.deinit();
        vision = try ds41.Vision.read(&v, arch.deepseek41, null);
    }
    return ds41.configJsonWith(allocator, arch.deepseek41, ds, vision);
}

/// Bytes of the tensors this engine would load for `model_dir` (what ends up
/// resident: tensors are copied as is, skipped ones stay on disk), null when
/// `model_dir` is not ours.
pub fn weightBytes(io: std.Io, model_dir: []const u8) ?u64 {
    const allocator = std.heap.page_allocator;
    const path = servablePath(io, allocator, model_dir) orelse return null;
    defer allocator.free(path);
    var f = gguf.gguf.File.open(allocator, path) catch return null;
    defer f.deinit();
    var bytes = (gguf.weights.residentBytes(&f) catch return null) + gguf.weights.qwen35MtpBytes(&f);
    if (mtpHead(io, allocator, &f, path)) |head| {
        defer allocator.free(head);
        var h = gguf.gguf.File.open(allocator, head) catch return bytes;
        defer h.deinit();
        bytes += switch (gguf.gguf_arch.Arch.read(&f) catch return bytes) {
            .deepseek41 => |hp| gguf.weights.dsparkResidentBytes(&h, hp) catch 0,
            .inkling2 => |hp| gguf.weights.inklingDsparkBytes(&h, hp) catch 0,
            else => gguf.weights.mtpResidentBytes(&h) catch 0,
        };
    }
    // Billed whether or not the load takes it, as a pack's safetensors bill its tower.
    if (visionTower(io, allocator, &f, path)) |tower| {
        defer allocator.free(tower);
        var v = gguf.gguf.File.open(allocator, tower) catch return bytes;
        defer v.deinit();
        bytes += gguf.weights.visionResidentBytes(&v, (gguf.gguf_arch.Arch.read(&f) catch return bytes).deepseek41) catch 0;
    }
    return bytes;
}

/// The vision tower GGUF beside the DeepSeek-V4.1 set at `path` (`gguf_files.findVisionSidecar`) when it was built
/// for this set (`deepseek41.Vision.read`). Caller frees.
fn visionTower(io: std.Io, allocator: std.mem.Allocator, f: *const gguf.gguf.File, path: []const u8) ?[]u8 {
    const trunk = gguf.gguf_arch.Arch.read(f) catch return null;
    if (trunk != .deepseek41) return null;
    const tower = gguf_files.findVisionSidecar(io, allocator, path) orelse return null;
    var v = gguf.gguf.File.open(allocator, tower) catch {
        allocator.free(tower);
        return null;
    };
    defer v.deinit();
    if (gguf.gguf_arch.deepseek41.Vision.read(&v, trunk.deepseek41, f.getString("general.source.revision"))) |_| return tower else |e|
        log.info("[gguf] mlx engine: {s} is not this set's vision tower ({s})\n", .{ std.fs.path.basename(tower), @errorName(e) });
    allocator.free(tower);
    return null;
}

/// The draft GGUF beside the model at `path` (`gguf_files.findMtpSidecar`) when its trunk drafts with one and the
/// file is that kind: a qwen4exp MTP head, a DeepSeek-V4.1 DSpark stage bundle, or Inkling 2's DSpark drafter.
/// Caller frees.
fn mtpHead(io: std.Io, allocator: std.mem.Allocator, f: *const gguf.gguf.File, path: []const u8) ?[]u8 {
    const trunk = gguf.gguf_arch.Arch.read(f) catch return null;
    if (trunk != .qwen4exp and trunk != .deepseek41 and trunk != .inkling2) return null;
    const head = gguf_files.findMtpSidecar(io, allocator, path) orelse return null;
    var h = gguf.gguf.File.open(allocator, head) catch {
        allocator.free(head);
        return null;
    };
    defer h.deinit();
    if (draftsWith(trunk, &h)) return head;
    log.warn("[gguf] {s} is not this set's draft head: loading without drafting\n", .{head});
    allocator.free(head);
    return null;
}

/// Whether `h` is a draft head `trunk` loads: Qwen3.8 Flash Next's MTP head by arch name, a DeepSeek-V4.1 DSpark
/// bundle only when its stages fit this trunk (a mismatched one would otherwise fail the whole load).
fn draftsWith(trunk: gguf.gguf_arch.Arch, h: *const gguf.gguf.File) bool {
    const name = h.getString("general.architecture") orelse "";
    return switch (trunk) {
        .qwen4exp => std.mem.eql(u8, name, gguf.gguf_arch.qwen4exp.arch_name),
        .deepseek41 => |hp| gguf.gguf_arch.deepseek41.isDsparkArch(name) and
            if (gguf.gguf_arch.deepseek41.Dspark.read(h, hp)) |_| true else |_| false,
        .inkling2 => |hp| if (gguf.gguf_arch.inkling2.Dspark.read(h, hp)) |_| true else |_| false,
        else => false,
    };
}

/// Fill `out` from the GGUF. False when `model_dir` is not ours.
pub fn loadWeights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, out: *std.StringHashMap(mlx.mlx_array)) !bool {
    if (comptime @import("builtin").os.tag == .windows) return false; // Metal-only engine
    const path = servablePath(io, allocator, model_dir) orelse return false;
    defer allocator.free(path);
    var f = try gguf.gguf.File.open(allocator, path);
    defer f.deinit();
    try gguf.weights.load(allocator, &f, out, mlx.gpuStream());
    if (mtpHead(io, allocator, &f, path)) |head| {
        defer allocator.free(head);
        var h = try gguf.gguf.File.open(allocator, head);
        defer h.deinit();
        switch (try gguf.gguf_arch.Arch.read(&f)) {
            .deepseek41 => |hp| try gguf.weights.loadDspark(allocator, &h, hp, out, mlx.gpuStream()),
            .inkling2 => |hp| try gguf.weights.loadInklingDspark(allocator, &h, hp, out, mlx.gpuStream()),
            else => try gguf.weights.loadMtp(allocator, &h, out, mlx.gpuStream()),
        }
        log.info("[gguf] mlx engine: draft {s}\n", .{std.fs.path.basename(head)});
    }
    try gguf.weights.warmKernels(allocator, out, mlx.gpuStream());
    log.info("[gguf] mlx engine: {d} tensors from {s}\n", .{ f.tensors.count(), path });
    return true;
}

/// The vision tower GGUF beside the set `model_dir` serves into `out` (the engine's `load_vision`). False when there
/// is none, or `model_dir` is not ours.
pub fn loadVision(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, out: *std.StringHashMap(mlx.mlx_array)) !bool {
    if (comptime @import("builtin").os.tag == .windows) return false; // Metal-only engine
    const path = servablePath(io, allocator, model_dir) orelse return false;
    defer allocator.free(path);
    var f = try gguf.gguf.File.open(allocator, path);
    defer f.deinit();
    const tower = visionTower(io, allocator, &f, path) orelse return false;
    defer allocator.free(tower);
    var v = try gguf.gguf.File.open(allocator, tower);
    defer v.deinit();
    try gguf.weights.loadVision(allocator, &v, (try gguf.gguf_arch.Arch.read(&f)).deepseek41, out, mlx.gpuStream());
    log.info("[gguf] mlx engine: vision {s}\n", .{std.fs.path.basename(tower)});
    return true;
}

test "declines everything that is not a servable GGUF" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "mlx-pack");
    try tmp.dir.writeFile(io, .{ .sub_path = "mlx-pack/config.json", .data = "{}" });
    try tmp.dir.createDirPath(io, "junk");
    try tmp.dir.writeFile(io, .{ .sub_path = "junk/model.gguf", .data = "not a gguf" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    for ([_][]const u8{ "mlx-pack", "junk", "junk/model.gguf", "missing" }) |sub| {
        const dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, sub });
        defer allocator.free(dir);
        try std.testing.expectEqual(@as(?[]u8, null), servablePath(io, allocator, dir));
        try std.testing.expectEqual(@as(?[]u8, null), try sidecar(io, allocator, dir, .config));
        try std.testing.expectEqual(@as(?u64, null), weightBytes(io, dir));
        var map = std.StringHashMap(mlx.mlx_array).init(allocator);
        defer map.deinit();
        try std.testing.expect(!try loadWeights(io, allocator, dir, &map));
        try std.testing.expect(!try loadVision(io, allocator, dir, &map));
    }
}

test "a DeepSeek-V4.1 set drafts with either converter's DSpark bundle, never another arch's or another trunk's stages" {
    const ds41 = gguf.gguf_arch.deepseek41;
    var t = try ds41.testFileDs4(ds41.release_config);
    defer t.deinit();
    try t.kv.put(t.arena.allocator(), "general.architecture", .{ .string = ds41.arch_name });
    const trunk = try gguf.gguf_arch.Arch.read(&t);
    var unsloth = try ds41.testDsparkFile();
    defer unsloth.deinit();
    var ds4 = try ds41.testDsparkFileDs4();
    defer ds4.deinit();
    try std.testing.expect(draftsWith(trunk, &unsloth));
    try std.testing.expect(draftsWith(trunk, &ds4));
    try ds4.tensors.put(ds4.arena.allocator(), "mtp.1.ffn_gate_exps.weight", .{ .dims = .{ 5120, 2304, 64, 1 }, .n_dims = 3, .ty = .mxfp4, .data = &.{} });
    try std.testing.expect(!draftsWith(trunk, &ds4));
    try ds4.kv.put(ds4.arena.allocator(), "general.architecture", .{ .string = "qwen4exp" });
    try std.testing.expect(!draftsWith(trunk, &ds4));
}

test "a DeepSeek-V4.1 set serves images with the vision GGUF beside it from its own checkpoint, never another's" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    const ds41 = gguf.gguf_arch.deepseek41;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const set = try std.fmt.allocPrint(a, "{s}/V4.1-IQ2.gguf", .{root});
    defer a.free(set);
    var f = try ds41.testFileDs4(ds41.release_config);
    defer f.deinit();
    try f.kv.put(f.arena.allocator(), "general.architecture", .{ .string = ds41.arch_name });
    try f.kv.put(f.arena.allocator(), "general.source.revision", .{ .string = "1bae0e1088993b9b82de08f59de5be5a34e42170" });
    var v = try ds41.testVisionFileDs4();
    defer v.deinit();
    for ([_][]const u8{ "1bae0e1088993b9b82de08f59de5be5a34e42170", "df42c109f1defefcbfcedbe7d905718a12266e40" }, [_]bool{ true, false }) |rev, pairs| {
        try v.kv.put(v.arena.allocator(), "general.source.revision", .{ .string = rev });
        var hdr: std.ArrayList(u8) = .empty;
        defer hdr.deinit(a);
        try hdr.appendSlice(a, "GGUF" ++ std.mem.toBytes(@as(u32, 3)) ++ std.mem.toBytes(@as(u64, 0)) ++ std.mem.toBytes(@as(u64, v.kv.count())));
        var it = v.kv.iterator();
        while (it.next()) |e| {
            try hdr.appendSlice(a, &std.mem.toBytes(@as(u64, e.key_ptr.len)));
            try hdr.appendSlice(a, e.key_ptr.*);
            switch (e.value_ptr.*) {
                .string => |str| {
                    try hdr.appendSlice(a, &(std.mem.toBytes(@as(u32, 8)) ++ std.mem.toBytes(@as(u64, str.len))));
                    try hdr.appendSlice(a, str);
                },
                .uint => |n| try hdr.appendSlice(a, &(std.mem.toBytes(@as(u32, 4)) ++ std.mem.toBytes(@as(u32, @intCast(n))))),
                .float => |x| try hdr.appendSlice(a, &(std.mem.toBytes(@as(u32, 6)) ++ std.mem.toBytes(@as(f32, @floatCast(x))))),
                else => unreachable,
            }
        }
        try tmp.dir.writeFile(io, .{ .sub_path = "V4.1-1017-Vision.gguf", .data = hdr.items });
        const json = try configJson(io, a, &f, set);
        defer a.free(json);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        const vc = parsed.value.object.get("vision_config");
        try std.testing.expectEqual(pairs, vc != null);
        try std.testing.expectEqual(pairs, parsed.value.object.get("image_token_id") != null);
        if (vc) |c| try std.testing.expectEqual(@as(i64, 2816), c.object.get("intermediate_size").?.integer);
    }
}

/// `nemochonk.testFile` as `name` in `dir`.
fn writeNano(io: std.Io, dir: std.Io.Dir, name: []const u8) !void {
    var f = try gguf.gguf_arch.nemochonk.testFile(std.testing.allocator, 1_048_576);
    defer f.deinit();
    try @import("../../testing/gguf_file.zig").write(io, std.testing.allocator, dir, name, &f);
}

test "splashTower: the projector that fits, beside the file before the folder above; none when two models' do" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    const nemochonk = gguf.gguf_arch.nemochonk;
    const write = @import("../../testing/gguf_file.zig").write;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "org/IQ3_S");
    try tmp.dir.createDirPath(io, "links");
    try writeNano(io, tmp.dir, "org/IQ3_S/nano.gguf");
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    const path = try std.fs.path.join(a, &.{ root, "org/IQ3_S/nano.gguf" });
    defer a.free(path);
    try tmp.dir.symLink(io, path, "links/alias.gguf", .{});
    const alias = try std.fs.path.join(a, &.{ root, "links/alias.gguf" });
    defer a.free(alias);
    const relative = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/org/IQ3_S/nano.gguf", .{tmp.sub_path});
    defer a.free(relative);

    var nano = try nemochonk.testTower(a, "Nano");
    defer nano.deinit();
    var other = try nemochonk.testTower(a, "Another Nano");
    defer other.deinit();
    // The tower of another model, a file that is no GGUF and a link to nothing: each sorts first, none fits.
    var flash = try nemochonk.testTower(a, "Flash");
    defer flash.deinit();
    try flash.kv.put(flash.arena.allocator(), "clip.vision.projection_dim", .{ .uint = 5120 });
    try write(io, a, tmp.dir, "org/IQ3_S/mmproj-0-flash.gguf", &flash);
    try tmp.dir.writeFile(io, .{ .sub_path = "org/IQ3_S/mmproj-1.gguf", .data = "not a gguf" });
    try tmp.dir.symLink(io, "/nowhere/mmproj.gguf", "org/IQ3_S/mmproj-2.gguf", .{});

    const Case = struct { add: ?[]const u8, name: enum { nano, other } = .nano, want: ?[]const u8 };
    for ([_]Case{
        .{ .add = null, .want = null },
        .{ .add = "org/mmproj-F16.gguf", .want = "org/mmproj-F16.gguf" },
        // Two builds of one projector are not a choice.
        .{ .add = "org/mmproj-BF16.gguf", .want = "org/mmproj-BF16.gguf" },
        .{ .add = "org/IQ3_S/mmproj-near.gguf", .name = .other, .want = "org/IQ3_S/mmproj-near.gguf" },
        .{ .add = "org/IQ3_S/mmproj-near-2.gguf", .want = null },
    }) |c| {
        if (c.add) |name| try write(io, a, tmp.dir, name, if (c.name == .nano) &nano else &other);
        for ([_][]const u8{ path, alias, relative }) |model| {
            const got = splashTower(io, a, "", model);
            defer if (got) |g| a.free(g);
            const want = c.want orelse {
                try std.testing.expect(got == null);
                continue;
            };
            try std.testing.expect(std.mem.endsWith(u8, got.?, want));
        }
    }
    // Only an arch whose projector Splash is given asks for one.
    try std.testing.expect(splashTower(io, a, "", "/nowhere/m.gguf") == null);
}

test "splashTower: two projectors are one only by the same name or the same file, and a split one is none" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    const nemochonk = gguf.gguf_arch.nemochonk;
    const write = @import("../../testing/gguf_file.zig").write;
    const Name = ?[]const u8;
    const Add = struct { file: []const u8, name: Name = "Nano", link: ?[]const u8 = null, parts: u32 = 1 };
    for ([_]struct { adds: []const Add, want: ?[]const u8 }{
        .{ .adds = &.{.{ .file = "mmproj-a.gguf", .name = null }}, .want = "mmproj-a.gguf" },
        .{ .adds = &.{ .{ .file = "mmproj-a.gguf" }, .{ .file = "mmproj-b.gguf" } }, .want = "mmproj-a.gguf" },
        .{ .adds = &.{ .{ .file = "mmproj-a.gguf" }, .{ .file = "mmproj-b.gguf", .name = "Other" } }, .want = null },
        .{ .adds = &.{ .{ .file = "mmproj-a.gguf", .name = null }, .{ .file = "mmproj-b.gguf", .name = null } }, .want = null },
        .{ .adds = &.{ .{ .file = "mmproj-a.gguf", .name = "" }, .{ .file = "mmproj-b.gguf", .name = "" } }, .want = null },
        .{ .adds = &.{ .{ .file = "mmproj-a.gguf" }, .{ .file = "mmproj-b.gguf", .name = null } }, .want = null },
        .{ .adds = &.{ .{ .file = "mmproj-a.gguf", .name = null }, .{ .file = "mmproj-b.gguf", .link = "mmproj-a.gguf" } }, .want = "mmproj-a.gguf" },
        // Whole, the parts are this model's projector; Splash would link the first alone.
        .{ .adds = &.{.{ .file = "mmproj-a", .parts = 2 }}, .want = null },
        .{ .adds = &.{ .{ .file = "mmproj-a", .parts = 2 }, .{ .file = "mmproj-b.gguf" } }, .want = "mmproj-b.gguf" },
        .{ .adds = &.{ .{ .file = "mmproj-a", .parts = 2 }, .{ .file = "mmproj-b.gguf", .link = "mmproj-a-00001-of-00002.gguf" } }, .want = null },
    }, 0..) |c, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "org/IQ3_S");
        try writeNano(io, tmp.dir, "org/IQ3_S/nano.gguf");
        // The folder above has one that fits: an ambiguous folder ends the search, one with none goes on to it.
        var above = try nemochonk.testTower(a, "Above");
        defer above.deinit();
        try write(io, a, tmp.dir, "org/mmproj-above.gguf", &above);
        var pack = try tmp.dir.openDir(io, "org/IQ3_S", .{});
        defer pack.close(io);
        for (c.adds) |add| {
            if (add.link) |to| {
                try pack.symLink(io, to, add.file, .{});
                continue;
            }
            var f = try nemochonk.testTower(a, add.name orelse "");
            defer f.deinit();
            if (add.name == null) _ = f.kv.remove("general.name");
            if (add.parts == 1) try write(io, a, pack, add.file, &f) else try @import("../../testing/gguf_file.zig").writeSplit(io, a, pack, add.file, &f);
        }
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const root = buf[0..try tmp.dir.realPath(io, &buf)];
        const path = try std.fs.path.join(a, &.{ root, "org/IQ3_S" });
        defer a.free(path);
        const got = splashTower(io, a, "", path);
        defer if (got) |g| a.free(g);
        const ambiguous = c.want == null and c.adds[0].parts == 1;
        const want: ?[]const u8 = c.want orelse if (ambiguous) null else "mmproj-above.gguf";
        if (want) |w| try std.testing.expectEqualStrings(w, std.fs.path.basename(got orelse return error.NoTower)) else try std.testing.expect(got == null);
    }
}

test "splashTower: the launched name's folders come first, whichever way the model is reached" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    const nemochonk = gguf.gguf_arch.nemochonk;
    const write = @import("../../testing/gguf_file.zig").write;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    for ([_][]const u8{ "store/blobs", "models/org/pack", "launch/here" }) |d| try tmp.dir.createDirPath(io, d);
    try writeNano(io, tmp.dir, "store/blobs/n.gguf");
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    const at = struct {
        fn at(base: []const u8, rel: []const u8) ![]u8 {
            return std.fs.path.join(std.testing.allocator, &.{ base, rel });
        }
    }.at;
    const pack = try at(root, "models/org/pack");
    defer a.free(pack);
    const link = try at(root, "launch/here/n.gguf");
    defer a.free(link);
    try tmp.dir.symLink(io, "../../../store/blobs/n.gguf", "models/org/pack/n.gguf", .{});
    try tmp.dir.symLink(io, "../../models/org/pack/n.gguf", "launch/here/n.gguf", .{});
    var f = try nemochonk.testTower(a, "Nano");
    defer f.deinit();
    // Each lies before the ones planted so far.
    for ([_][]const u8{ "store/mmproj-1.gguf", "store/blobs/mmproj-2.gguf", "models/org/mmproj-3.gguf", "models/org/pack/mmproj-4.gguf", "launch/mmproj-5.gguf", "launch/here/mmproj-6.gguf" }) |name| {
        try write(io, a, tmp.dir, name, &f);
        const got = splashTower(io, a, link, pack) orelse return error.NoTower;
        defer a.free(got);
        try std.testing.expect(std.mem.endsWith(u8, got, name));
    }
    // Registered under its own name alone, the launch's folders are nobody's.
    const got = splashTower(io, a, "", pack) orelse return error.NoTower;
    defer a.free(got);
    try std.testing.expect(std.mem.endsWith(u8, got, "pack/mmproj-4.gguf"));
}

test {
    _ = gguf;
    _ = gguf_files;
    _ = splash_file;
}
