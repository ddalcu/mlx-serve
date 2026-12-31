//! Which `.gguf` in a folder is the language model: companion files (mmproj, tokenizer, MTP heads) and embedding
//! GGUFs never are, and of the rest the alphabetically smallest is, so the pick is deterministic.

const std = @import("std");
const gguf_meta = @import("engine_pick.zig");

/// Result of scanning a directory for LLM `.gguf` files (mmproj sidecars
/// excluded). `pick` is the alphabetically-smallest LLM gguf basename — the
/// same deterministic file `resolveGgufFile` loads — so callers can report
/// the bytes that will actually become resident, not the sum of every quant
/// in a multi-quant repo.
pub const GgufScan = struct {
    pick: ?[]u8 = null,
    pick_bytes: u64 = 0,
    saw_mmproj: bool = false,
    /// An embedding GGUF (`gguf_meta.declaresPooling`) was passed over.
    saw_embedding: bool = false,
};

pub const ScanOptions = struct {
    /// Also pick from quant folders (`shardFolderFirst`). Off for an org folder, whose children are repos.
    shard_folders: bool = false,
};

/// Scan an iterable dir for LLM `.gguf` entries. Symlinked files count
/// (statFile follows links) — users symlink multi-GB weights rather than
/// copy them. Caller frees `pick`.
pub fn scanLlmGguf(io: std.Io, allocator: std.mem.Allocator, dir: *std.Io.Dir, opts: ScanOptions) !GgufScan {
    var scan: GgufScan = .{};
    errdefer if (scan.pick) |p| allocator.free(p);
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (!std.mem.endsWith(u8, entry.name, ".gguf")) continue;
        // Sidecars are never candidates. `saw_mmproj` stays mmproj-specific —
        // it only drives the "this folder holds ONLY a CLIP encoder" error text.
        if (isGgufSidecar(io, dir.*, entry.name)) {
            if (isMmprojGgufBasename(entry.name)) scan.saw_mmproj = true;
            continue;
        }
        const st = dir.statFile(io, entry.name, .{}) catch continue;
        if (st.kind != .file) continue;
        if (gguf_meta.fileDeclaresPooling(io, dir.*, entry.name)) {
            scan.saw_embedding = true;
            continue;
        }
        if (scan.pick == null or std.mem.lessThan(u8, entry.name, scan.pick.?)) {
            if (scan.pick) |p| allocator.free(p);
            scan.pick = try allocator.dupe(u8, entry.name);
            scan.pick_bytes = @intCast(st.size);
        }
    }
    // A split set's first shard is its metadata: the set is billed whole.
    if (scan.pick) |p| if (splitSet(p) != null) {
        scan.pick_bytes = setBytes(io, dir.*, p);
    };
    if (opts.shard_folders) {
        var folders: ShardFolders = .{ .dir = dir.*, .it = dir.iterate() };
        defer folders.deinit(io);
        while (folders.next(io)) |f| {
            if (gguf_meta.fileDeclaresPooling(io, f.sub, f.first)) {
                scan.saw_embedding = true;
                continue;
            }
            const rel = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ f.name, f.first });
            if (scan.pick != null and !std.mem.lessThan(u8, rel, scan.pick.?)) {
                allocator.free(rel);
                continue;
            }
            if (scan.pick) |p| allocator.free(p);
            scan.pick = rel;
            scan.pick_bytes = setBytes(io, f.sub, f.first);
        }
    }
    return scan;
}

/// Bytes of the split set whose first shard is `first`, in `dir`.
fn setBytes(io: std.Io, dir: std.Io.Dir, first: []const u8) u64 {
    const set = splitSet(first) orelse return 0;
    var bytes: u64 = 0;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (!std.mem.startsWith(u8, entry.name, set.stem) or !std.mem.endsWith(u8, entry.name, set.tail)) continue;
        if (entry.name.len != first.len) continue;
        const st = dir.statFile(io, entry.name, .{}) catch continue;
        bytes += @intCast(st.size);
    }
    return bytes;
}

/// What the GGUF at `path` weighs: that file, or its whole split set when it is a first shard.
pub fn ggufBytes(io: std.Io, path: []const u8) u64 {
    const name = std.fs.path.basename(path);
    if (splitSet(name) != null) {
        var dir = std.Io.Dir.cwd().openDir(io, std.fs.path.dirname(path) orelse ".", .{ .iterate = true }) catch return 0;
        defer dir.close(io);
        return setBytes(io, dir, name);
    }
    const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch return 0;
    return st.size;
}

/// A quant folder (`<repo>/Q6_K_XL/`, the layout the app downloads a split quant into) holds one COMPLETE split
/// set and nothing else but in-flight `.partial` files; returns its first shard's name (in `buf`), else null.
/// The app's `shardSubfolderShards` + `isComplete` is the same rule, so both list the same models.
pub fn shardFolderFirst(io: std.Io, dir: std.Io.Dir, buf: []u8) ?[]const u8 {
    var first: ?[]const u8 = null;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (splitSet(entry.name) == null) continue;
        if (first != null or entry.name.len > buf.len) return null;
        @memcpy(buf[0..entry.name.len], entry.name);
        first = buf[0..entry.name.len];
    }
    const f = first orelse return null;
    const set = splitSet(f).?;
    // Every other entry is a shard of this one set (same stem, tail and length), and none is missing.
    var count: usize = 0;
    var again = dir.iterate();
    while (again.next(io) catch null) |entry| {
        if (entry.name.len == 0 or entry.name[0] == '.' or std.mem.endsWith(u8, entry.name, ".partial")) continue;
        if (entry.kind != .file and entry.kind != .sym_link) return null;
        if (entry.name.len != f.len or !std.mem.startsWith(u8, entry.name, set.stem) or !std.mem.endsWith(u8, entry.name, set.tail)) return null;
        count += 1;
    }
    return if (count == std.fmt.parseInt(usize, set.tail[4..9], 10) catch return null) f else null;
}

/// Any part of a set of two or more, `-NNNNN-of-NNNNN.gguf`, where `splitSet` knows the first alone.
pub fn isShardBasename(basename: []const u8) bool {
    const tail = "-00000-of-00000.gguf";
    if (basename.len < tail.len) return false;
    const end = basename[basename.len - tail.len ..];
    for (end, tail) |c, t| if (if (t == '0') !std.ascii.isDigit(c) else c != t) return false;
    return !std.mem.eql(u8, end[10..15], "00001");
}

/// `<stem>-00001-of-NNNNN.gguf` as (`<stem>-`, `-of-NNNNN.gguf`), null for any other name.
pub fn splitSet(basename: []const u8) ?struct { stem: []const u8, tail: []const u8 } {
    const tail_len = "-of-00000.gguf".len;
    const first = "-00001";
    if (basename.len < first.len + tail_len) return null;
    const tail = basename[basename.len - tail_len ..];
    if (!std.mem.startsWith(u8, tail, "-of-") or !std.mem.endsWith(u8, tail, ".gguf")) return null;
    for (tail[4..9]) |c| if (!std.ascii.isDigit(c)) return null;
    const head = basename[0 .. basename.len - tail_len];
    if (!std.mem.endsWith(u8, head, first) or std.mem.eql(u8, tail[4..9], "00001")) return null;
    return .{ .stem = head[0 .. head.len - first.len + 1], .tail = tail };
}

test "a split set is picked by its first shard and billed whole" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    for ([_][]const u8{ "M-00001-of-00003.gguf", "M-00002-of-00003.gguf", "M-00003-of-00003.gguf" }, [_]usize{ 10, 200, 3000 }) |name, n| {
        const bytes = try std.testing.allocator.alloc(u8, n);
        defer std.testing.allocator.free(bytes);
        @memset(bytes, 0);
        try tmp.dir.writeFile(io, .{ .sub_path = name, .data = bytes });
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "M-other.gguf.txt", .data = "x" });
    const scan = try scanLlmGguf(io, std.testing.allocator, &tmp.dir, .{});
    defer std.testing.allocator.free(scan.pick.?);
    try std.testing.expectEqualStrings("M-00001-of-00003.gguf", scan.pick.?);
    try std.testing.expectEqual(@as(u64, 3210), scan.pick_bytes);
    try std.testing.expect(splitSet("M-00002-of-00003.gguf") == null);
    try std.testing.expect(splitSet("M-00001-of-00001.gguf") == null);
    try std.testing.expect(splitSet("Q4_K_M.gguf") == null);
}

/// True if `path` points at a .gguf file or a directory containing an LLM
/// one (mmproj sidecars don't count — a folder holding only an mmproj file
/// is not a valid LLM path). Accepts directories so users can pass the
/// canonical `~/.mlx-serve/models/<owner>/<repo>/` shape.
///
/// Empty / non-absolute paths (e.g. headless boot with no --model) return
/// false — guarded BEFORE `openDirAbsolute`, which ASSERTS the path is
/// absolute (`unreachable` on "") and in ReleaseFast that's UB that
/// miscompiles the caller (see the openDirAbsolute gotcha in CLAUDE.md).
pub fn isGgufModelPath(io: std.Io, path: []const u8) bool {
    if (path.len == 0 or !std.fs.path.isAbsolute(path)) return false;
    // A direct .gguf file path always routes to the gguf branch so
    // `resolveGgufFile` can emit a precise error if it's actually an
    // mmproj sidecar (falling through to the MLX path would produce an
    // opaque "no config.json" failure instead).
    if (std.mem.endsWith(u8, path, ".gguf")) return true;
    var dir = std.Io.Dir.openDirAbsolute(io, path, .{ .iterate = true }) catch return false;
    defer dir.close(io);
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (!std.mem.endsWith(u8, entry.name, ".gguf")) continue;
        if (isGgufSidecar(io, dir, entry.name)) continue;
        const st = dir.statFile(io, entry.name, .{}) catch continue;
        if (st.kind == .file) return true;
    }
    return hasShardFolder(io, dir);
}

/// Does `dir` hold a quant folder (`shardFolderFirst`)?
pub fn hasShardFolder(io: std.Io, dir: std.Io.Dir) bool {
    var folders: ShardFolders = .{ .dir = dir, .it = dir.iterate() };
    defer folders.deinit(io);
    return folders.next(io) != null;
}

/// The quant folders (`shardFolderFirst`) in `dir`. A result lives until the next `next` call.
const ShardFolders = struct {
    dir: std.Io.Dir,
    it: std.Io.Dir.Iterator,
    sub: ?std.Io.Dir = null,
    buf: [std.fs.max_name_bytes]u8 = undefined,

    const Folder = struct { name: []const u8, sub: std.Io.Dir, first: []const u8 };

    fn next(self: *ShardFolders, io: std.Io) ?Folder {
        self.deinit(io);
        while (self.it.next(io) catch null) |entry| {
            if (entry.kind != .directory and entry.kind != .sym_link) continue;
            if (entry.name.len == 0 or entry.name[0] == '.') continue;
            var sub = self.dir.openDir(io, entry.name, .{ .iterate = true }) catch continue;
            const first = shardFolderFirst(io, sub, &self.buf);
            if (first == null or isGgufSidecar(io, sub, first.?)) {
                sub.close(io);
                continue;
            }
            self.sub = sub;
            return .{ .name = entry.name, .sub = sub, .first = first.? };
        }
        return null;
    }

    fn deinit(self: *ShardFolders, io: std.Io) void {
        if (self.sub) |*s| s.close(io);
        self.sub = null;
    }
};

/// Resolve the actual .gguf file path. When `path` is a directory, return
/// the alphabetically-smallest non-mmproj `.gguf` entry within it (caller
/// frees) — deterministic so "load order depends on readdir(3) iteration
/// order" can't happen and the user can predict which quant loads when both
/// `Q4_K_M.gguf` and `Q8_0.gguf` sit in one folder. When `path` is already
/// a file, return a dup. Errors:
///   error.NoGgufFile         — no .gguf files at all
///   error.OnlyMmprojGgufFile — directory (or path) had only mmproj sidecars
///   error.SidecarGgufFile    — the path is another companion of a model (`isGgufSidecar`)
///   error.EmbeddingGgufFile  — only embedding GGUFs (or the path is one)
///
/// Does NOT log on error — the caller decides whether the error is "fatal
/// user load" (then call `logResolveGgufError`) or "silent probe".
pub fn resolveGgufFile(io: std.Io, allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    if (std.mem.endsWith(u8, path, ".gguf")) {
        if (isMmprojGgufBasename(std.fs.path.basename(path))) {
            return error.OnlyMmprojGgufFile;
        }
        if (isGgufSidecar(io, std.Io.Dir.cwd(), path)) return error.SidecarGgufFile;
        if (gguf_meta.fileDeclaresPooling(io, std.Io.Dir.cwd(), path)) return error.EmbeddingGgufFile;
        return allocator.dupe(u8, path);
    }
    var dir = try std.Io.Dir.openDirAbsolute(io, path, .{ .iterate = true });
    defer dir.close(io);
    const scan = try scanLlmGguf(io, allocator, &dir, .{ .shard_folders = true });
    if (scan.pick) |p| {
        defer allocator.free(p);
        return std.fmt.allocPrint(allocator, "{s}/{s}", .{ trimTrailingSlash(path), p });
    }
    if (scan.saw_embedding) return error.EmbeddingGgufFile;
    if (scan.saw_mmproj) return error.OnlyMmprojGgufFile;
    return error.NoGgufFile;
}

/// True if a `.gguf` basename is a multimodal-projection sidecar (CLIP
/// vision / audio encoder packaged separately so the language model can
/// reference it at runtime). llama.cpp tooling, ollama, and LM Studio all
/// use the `mmproj-*` prefix for this; `llama_model_load_from_file` refuses
/// them with `unsupported model architecture: 'clip'`. Filtering them out
/// at directory-pick time lets a user point at a model folder (which
/// commonly ships both the LLM and the mmproj sidecar — Gemma 4 VL, Qwen
/// 3.6 VL, etc.) and have the right file get loaded.
///
/// Match is a case-insensitive `mmproj` prefix + `.gguf` suffix. `mmproj.gguf`
/// itself matches; `model-mmproj.gguf` (suffix, not prefix) does NOT —
/// only basenames starting with the prefix are sidecars in the wild.
pub fn isMmprojGgufBasename(basename: []const u8) bool {
    if (basename.len < 7 or !std.mem.endsWith(u8, basename, ".gguf")) return false;
    const prefix = "mmproj";
    if (basename.len < prefix.len) return false;
    for (basename[0..prefix.len], prefix) |c, p| {
        if (std.ascii.toLower(c) != p) return false;
    }
    return true;
}

/// True if `basename` is a non-LLM `.gguf` COMPANION file rather than a
/// language-model quant, as far as a name can tell (`isGgufSidecar` reads the file). Three kinds ship today:
///
///   - `mmproj-*.gguf` / `*-Vision.gguf` — a vision tower (`isVisionGgufBasename`).
///   - `*tokenizer*.gguf` — audio/speech tokenizer shipped beside a TTS model
///     (real: `qwen3-tts-tokenizer-f16.gguf` next to `qwen3-tts-0.6b-f16.gguf`).
///   - an MTP draft head (`isMtpGgufBasename`).
///
/// `scanLlmGguf` picks the alphabetically-smallest candidate, so a folder whose
/// tokenizer happens to sort first would otherwise be loaded AS the LLM. Mirrors
/// the Swift `DownloadManager.isGgufSidecar` — the macOS app lists every quant
/// in a folder as a separately selectable model, so the two must agree on which
/// files are models or the app offers one the server can't load.
pub fn isGgufSidecarBasename(basename: []const u8) bool {
    if (!std.mem.endsWith(u8, basename, ".gguf")) return false;
    return isVisionGgufBasename(basename) or asciiContainsIgnoreCase(basename, "tokenizer") or isMtpGgufBasename(basename);
}

/// `isGgufSidecarBasename` for the file `path` under `dir`, whose tensors say what a name leaves open (`mtpName`).
pub fn isGgufSidecar(io: std.Io, dir: std.Io.Dir, path: []const u8) bool {
    const name = std.fs.path.basename(path);
    return switch (mtpName(name)) {
        .maybe, .legacy => setHoldsTrunk(io, dir, path) != true,
        .head => true,
        .no => isGgufSidecarBasename(name),
    };
}

/// What a name says of an MTP draft head, a companion of the main quant that is no chat model. `maybe`: `-mtp-` and
/// `-mtp.` also name a whole model that carries its head. `legacy`: DeepSeek V4's published head, spelled the same way.
const MtpName = enum { no, maybe, legacy, head };

fn mtpName(basename: []const u8) MtpName {
    if (!std.mem.endsWith(u8, basename, ".gguf")) return .no;
    for ([_][]const u8{ "mtp-", "mtp_", "dspark-" }) |head| if (std.ascii.startsWithIgnoreCase(basename, head)) return .head;
    for ([_][]const u8{ "-mtp-head.", "-mtp-head-", "-dspark-", "-dspark." }) |head| if (asciiContainsIgnoreCase(basename, head)) return .head;
    if (std.ascii.eqlIgnoreCase(basename, "mtp.gguf")) return .head;
    if (!asciiContainsIgnoreCase(basename, "-mtp-") and !asciiContainsIgnoreCase(basename, "-mtp.")) return .no;
    return if (std.ascii.startsWithIgnoreCase(basename, "deepseek-v4-")) .legacy else .maybe;
}

/// Whether a name alone, all a repo listing has, tells an MTP draft head. Swift mirror: `DownloadManager.mtpName`.
pub fn isMtpGgufBasename(basename: []const u8) bool {
    return switch (mtpName(basename)) {
        .head, .legacy => true,
        .maybe, .no => false,
    };
}

/// Whether the name leaves open if the file is a head or a whole model.
pub fn mayBeMtpHead(basename: []const u8) bool {
    return mtpName(basename) == .maybe;
}

fn isMtpHead(io: std.Io, dir: std.Io.Dir, name: []const u8) bool {
    const known = mtpName(name);
    if (known == .no or known == .head) return known == .head;
    // Half a set is no head. A lone file under DeepSeek's name goes by that name.
    return !(setHoldsTrunk(io, dir, name) orelse (known == .maybe or isShardBasename(name)));
}

/// Whether the GGUF at `path`, or its whole split set, is a language model: a shard lists block 0 and none marks a head.
/// Null when a file of it is missing or unreadable, whatever the others hold.
fn setHoldsTrunk(io: std.Io, dir: std.Io.Dir, path: []const u8) ?bool {
    if (!isShardBasename(path)) return (gguf_meta.fileBlockZero(io, dir, path) catch return null) == .trunk;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    if (path.len > buf.len) return null;
    @memcpy(buf[0..path.len], path);
    const number = path.len - "00001-of-00001.gguf".len;
    const count = std.fmt.parseInt(usize, path[path.len - "00001.gguf".len ..][0..5], 10) catch return null;
    var trunk = false;
    var head = false;
    for (1..count + 1) |n| {
        _ = std.fmt.bufPrint(buf[number..][0..5], "{d:0>5}", .{n}) catch return null;
        switch (gguf_meta.fileBlockZero(io, dir, buf[0..path.len]) catch return null) {
            .neither => {},
            .trunk => trunk = true,
            .head => head = true,
        }
    }
    return trunk and !head;
}

/// Full path to an MTP draft-head GGUF for a model file, or null: the
/// model's own folder first, then an `MTP/` folder inside it or beside it
/// (unsloth keeps each quant in its own folder and the heads in `MTP/`).
/// Caller owns the returned slice.
pub fn findMtpSidecar(io: std.Io, allocator: std.mem.Allocator, model_file_path: []const u8) ?[]u8 {
    const dir_path = std.fs.path.dirname(model_file_path) orelse return null;
    const skip = std.fs.path.basename(model_file_path);
    if (firstMtpGgufIn(io, allocator, dir_path, skip)) |p| return p;
    for ([_]?[]const u8{ dir_path, std.fs.path.dirname(dir_path) }) |base| {
        const mtp_dir = std.fs.path.join(allocator, &.{ base orelse continue, "MTP" }) catch return null;
        defer allocator.free(mtp_dir);
        if (firstMtpGgufIn(io, allocator, mtp_dir, skip)) |p| return p;
    }
    return null;
}

/// The first MTP draft-head GGUF in `dir_path` by name, other than `skip`.
pub fn firstMtpGgufIn(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, skip: []const u8) ?[]u8 {
    return firstGgufIn(io, allocator, dir_path, skip, isMtpHead);
}

/// True for a vision tower GGUF shipped beside a language model: an `mmproj-*` file, or the DS4 converter's `*-Vision.gguf`
/// (a suffix only: `Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf` is a model).
pub fn isVisionGgufBasename(basename: []const u8) bool {
    const tail = "-vision.gguf";
    return isMmprojGgufBasename(basename) or
        (basename.len >= tail.len and std.ascii.eqlIgnoreCase(basename[basename.len - tail.len ..], tail));
}

fn isVisionGguf(_: std.Io, _: std.Io.Dir, name: []const u8) bool {
    return isVisionGgufBasename(name);
}

/// Full path to the vision tower GGUF beside a model file, else one folder up (a repo with one folder per quant ships
/// its mmproj beside them), or null. Caller owns the returned slice.
pub fn findVisionSidecar(io: std.Io, allocator: std.mem.Allocator, model_file_path: []const u8) ?[]u8 {
    const dir_path = std.fs.path.dirname(model_file_path) orelse return null;
    const skip = std.fs.path.basename(model_file_path);
    if (firstGgufIn(io, allocator, dir_path, skip, isVisionGguf)) |p| return p;
    return firstGgufIn(io, allocator, std.fs.path.dirname(dir_path) orelse return null, skip, isVisionGguf);
}

/// Every vision tower GGUF in `dir_path` (the working directory when empty) but `skip`, by name, for a caller that reads
/// their headers to choose. Caller owns the list and its paths.
pub fn visionSidecars(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, skip: []const u8) ![][]u8 {
    var out: std.ArrayList([]u8) = .empty;
    errdefer {
        for (out.items) |p| allocator.free(p);
        out.deinit(allocator);
    }
    var dir = std.Io.Dir.cwd().openDir(io, if (dir_path.len == 0) "." else dir_path, .{ .iterate = true }) catch return out.toOwnedSlice(allocator);
    defer dir.close(io);
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (!isVisionGgufBasename(entry.name) or std.mem.eql(u8, entry.name, skip)) continue;
        const st = dir.statFile(io, entry.name, .{}) catch continue;
        if (st.kind != .file) continue;
        const path = try std.fs.path.join(allocator, &.{ dir_path, entry.name });
        errdefer allocator.free(path);
        try out.append(allocator, path);
    }
    std.mem.sort([]u8, out.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    return out.toOwnedSlice(allocator);
}

/// The first GGUF in `dir_path` by name that `kind` accepts there, other than `skip`.
fn firstGgufIn(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8, skip: []const u8, comptime kind: fn (std.Io, std.Io.Dir, []const u8) bool) ?[]u8 {
    // openDir asserts (→ ReleaseFast UB) on a non-absolute path.
    if (dir_path.len == 0 or !std.fs.path.isAbsolute(dir_path)) return null;
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return null;
    defer dir.close(io);
    var name_buf: [std.fs.max_name_bytes]u8 = undefined;
    var best: ?[]const u8 = null;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (std.mem.eql(u8, entry.name, skip) or !kind(io, dir, entry.name)) continue;
        if (best != null and !std.mem.lessThan(u8, entry.name, best.?)) continue;
        const st = dir.statFile(io, entry.name, .{}) catch continue;
        if (st.kind != .file or entry.name.len > name_buf.len) continue;
        @memcpy(name_buf[0..entry.name.len], entry.name);
        best = name_buf[0..entry.name.len];
    }
    return std.fs.path.join(allocator, &.{ dir_path, best orelse return null }) catch null;
}

pub fn asciiContainsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or haystack.len < needle.len) return false;
    var i: usize = 0;
    outer: while (i + needle.len <= haystack.len) : (i += 1) {
        for (haystack[i..][0..needle.len], needle) |c, n| {
            if (std.ascii.toLower(c) != n) continue :outer;
        }
        return true;
    }
    return false;
}

pub fn trimTrailingSlash(s: []const u8) []const u8 {
    var p = s;
    while (p.len > 0 and p[p.len - 1] == '/') p = p[0 .. p.len - 1];
    return p;
}

test "a vision tower GGUF is a sidecar, never the model, and is found beside it" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    try std.testing.expect(isGgufSidecarBasename("DeepSeek-V4.1-Flash-1017-Vision.gguf") and isVisionGgufBasename("mmproj-gemma-4-E4B-it-BF16.gguf"));
    try std.testing.expect(!isGgufSidecarBasename("Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf"));
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    for ([_][]const u8{ "A-1017-Vision.gguf", "B-IQ2.gguf", "B-DSpark-support.gguf" }) |name| try tmp.dir.writeFile(io, .{ .sub_path = name, .data = "x" });
    const scan = try scanLlmGguf(io, a, &tmp.dir, .{});
    defer a.free(scan.pick.?);
    try std.testing.expectEqualStrings("B-IQ2.gguf", scan.pick.?);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const model = try std.fs.path.join(a, &.{ root, "B-IQ2.gguf" });
    defer a.free(model);
    const tower = findVisionSidecar(io, a, model) orelse return error.TestUnexpectedResult;
    defer a.free(tower);
    try std.testing.expectEqualStrings("A-1017-Vision.gguf", std.fs.path.basename(tower));
    try tmp.dir.deleteFile(io, "A-1017-Vision.gguf");
    try std.testing.expect(findVisionSidecar(io, a, model) == null);
}

test "an MTP head is a sidecar however it is spelled, and a trunk with the letters in its name stays a model" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    for ([_][]const u8{ "mtp.gguf", "MTP.gguf", "mtp_nemochonk.gguf", "mtp-NemoChonk-BF16.gguf", "N-mtp-head.gguf", "N-MTP-head-Q8_0.gguf", "DeepSeek-V4-Flash-MTP-Q4K.gguf" }) |name|
        try std.testing.expect(isGgufSidecarBasename(name));
    for ([_][]const u8{ "mtpro-7b-Q4_K_M.gguf", "Smtp-Assistant-Q8_0.gguf", "mtp.gguf.txt", "NemoChonk_mtp_merged.gguf", "N-MTP-Q4_K_M.gguf", "N-IQ3_M-mtp.gguf" }) |name|
        try std.testing.expect(!isGgufSidecarBasename(name));
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "only-sidecars");
    for ([_][]const u8{ "mtp.gguf", "mmproj-N.gguf", "N-IQ3_S.gguf", "N-IQ4_XS.gguf", "only-sidecars/mtp_n.gguf", "only-sidecars/mmproj-N.gguf" }) |name|
        try tmp.dir.writeFile(io, .{ .sub_path = name, .data = "x" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const picked = try resolveGgufFile(io, a, root);
    defer a.free(picked);
    try std.testing.expectEqualStrings("N-IQ3_S.gguf", std.fs.path.basename(picked));
    // A quant named by its file is the one that loads.
    const named = try std.fs.path.join(a, &.{ root, "N-IQ4_XS.gguf" });
    defer a.free(named);
    const kept = try resolveGgufFile(io, a, named);
    defer a.free(kept);
    try std.testing.expectEqualStrings(named, kept);
    const sidecars = try std.fs.path.join(a, &.{ root, "only-sidecars" });
    defer a.free(sidecars);
    try std.testing.expect(!isGgufModelPath(io, sidecars));
    try std.testing.expectError(error.OnlyMmprojGgufFile, resolveGgufFile(io, a, sidecars));
}

test "a sidecar named by its path is refused as in a scan; a trunk with the letters in its name is not" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    // `heads` holds nothing but heads, `mixed` a trunk beside one, `split` a set in the quant folder below it.
    for ([_][]const u8{ "heads", "mixed", "split/Q6" }) |folder| try tmp.dir.createDirPath(io, folder);
    const Case = struct { []const u8, ?anyerror };
    for ([_]Case{
        .{ "heads/mtp.gguf", error.SidecarGgufFile },
        .{ "heads/mtp_nemochonk.gguf", error.SidecarGgufFile },
        .{ "mixed/N-MTP-BF16.gguf", error.SidecarGgufFile },
        .{ "mixed/mmproj-N.gguf", error.OnlyMmprojGgufFile },
        .{ "mixed/NemoChonk_mtp_merged.gguf", null },
        .{ "mixed/Smtp-Assistant-Q8_0.gguf", null },
        .{ "split/mtp-N.gguf", error.SidecarGgufFile },
        .{ "split/Q6/N-00001-of-00002.gguf", null },
        .{ "split/Q6/N-00002-of-00002.gguf", null },
    }) |c| {
        errdefer std.debug.print("{s}\n", .{c[0]});
        try tmp.dir.writeFile(io, .{ .sub_path = c[0], .data = "x" });
        const path = try std.fs.path.join(a, &.{ root, c[0] });
        defer a.free(path);
        if (c[1]) |err| try std.testing.expectError(err, resolveGgufFile(io, a, path)) else {
            const got = try resolveGgufFile(io, a, path);
            defer a.free(got);
            try std.testing.expectEqualStrings(path, got);
        }
    }
    for ([_]struct { []const u8, ?[]const u8 }{ .{ "heads", null }, .{ "mixed", "NemoChonk_mtp_merged.gguf" }, .{ "split", "N-00001-of-00002.gguf" } }) |c| {
        const folder = try std.fs.path.join(a, &.{ root, c[0] });
        defer a.free(folder);
        try std.testing.expectEqual(c[1] != null, isGgufModelPath(io, folder));
        if (c[1]) |want| {
            const got = try resolveGgufFile(io, a, folder);
            defer a.free(got);
            try std.testing.expectEqualStrings(want, std.fs.path.basename(got));
        } else try std.testing.expectError(error.NoGgufFile, resolveGgufFile(io, a, folder));
    }
}

test "a quant folder's vision tower is found one level up, as a repo ships its mmproj beside the quant folders" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "IQ2_XXS");
    try tmp.dir.writeFile(io, .{ .sub_path = "IQ2_XXS/M-IQ2_XXS-00001-of-00006.gguf", .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = "mmproj-M-BF16.gguf", .data = "x" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const model = try std.fs.path.join(a, &.{ root, "IQ2_XXS", "M-IQ2_XXS-00001-of-00006.gguf" });
    defer a.free(model);
    const tower = findVisionSidecar(io, a, model) orelse return error.TestUnexpectedResult;
    defer a.free(tower);
    try std.testing.expectEqualStrings("mmproj-M-BF16.gguf", std.fs.path.basename(tower));
    // One beside the model wins over the folder above.
    try tmp.dir.writeFile(io, .{ .sub_path = "IQ2_XXS/mmproj-own.gguf", .data = "x" });
    const own = findVisionSidecar(io, a, model) orelse return error.TestUnexpectedResult;
    defer a.free(own);
    try std.testing.expectEqualStrings("mmproj-own.gguf", std.fs.path.basename(own));
}

test "a quant folder holding one complete split set is the model, billed whole; any other folder is not" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const big: [200]u8 = @splat('x');
    try tmp.dir.createDirPath(io, "Q6_K_XL");
    try tmp.dir.writeFile(io, .{ .sub_path = "Q6_K_XL/X-Q6_K_XL-00001-of-00002.gguf", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "Q6_K_XL/X-Q6_K_XL-00002-of-00002.gguf", .data = &big });
    try tmp.dir.writeFile(io, .{ .sub_path = "Q6_K_XL/X-Q6_K_XL-00002-of-00002.gguf.partial", .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = "mmproj-X-BF16.gguf", .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = "README.md", .data = "x" });
    // Not quant folders: a stray file beside the shards, and a set missing a shard.
    try tmp.dir.createDirPath(io, "Q2");
    try tmp.dir.writeFile(io, .{ .sub_path = "Q2/A-00001-of-00002.gguf", .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = "Q2/A-00002-of-00002.gguf", .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = "Q2/notes.txt", .data = "x" });
    try tmp.dir.createDirPath(io, "Q1");
    try tmp.dir.writeFile(io, .{ .sub_path = "Q1/A-00001-of-00003.gguf", .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = "Q1/A-00002-of-00003.gguf", .data = "x" });

    const scan = try scanLlmGguf(io, a, &tmp.dir, .{ .shard_folders = true });
    defer a.free(scan.pick.?);
    try std.testing.expectEqualStrings("Q6_K_XL/X-Q6_K_XL-00001-of-00002.gguf", scan.pick.?);
    try std.testing.expectEqual(@as(u64, 210), scan.pick_bytes);
    // A caller walking an org folder opts out: its children are repos, not quants.
    const flat = try scanLlmGguf(io, a, &tmp.dir, .{});
    try std.testing.expect(flat.pick == null);

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    try std.testing.expect(isGgufModelPath(io, root));
    const file = try resolveGgufFile(io, a, root);
    defer a.free(file);
    try std.testing.expect(std.mem.endsWith(u8, file, "/Q6_K_XL/X-Q6_K_XL-00001-of-00002.gguf"));
    try tmp.dir.deleteTree(io, "Q6_K_XL");
    try std.testing.expect(!isGgufModelPath(io, root));
}

/// Tensor names of a trunk with its MTP head inside, of a llama.cpp head-only export, and of DeepSeek's own head.
const with_head = [_][]const u8{ "token_embd.weight", "blk.0.attn_norm.weight", "blk.0.ffn_gate_exps.weight", "blk.47.attn_q.weight", "blk.48.attn_q.weight", "blk.48.nextn.eh_proj.weight" };
const head_only = [_][]const u8{ "token_embd.weight", "output.weight", "blk.48.attn_norm.weight", "blk.48.attn_q.weight", "blk.48.nextn.eh_proj.weight" };
const deepseek_head = [_][]const u8{ "mtp.0.attn_q_a.weight", "mtp.0.e_proj.weight", "mtp.0.ffn_gate_exps.weight" };

fn plantTensors(dir: std.Io.Dir, name: []const u8, arch: []const u8, tensors: []const []const u8) !void {
    const a = std.testing.allocator;
    var infos: [8]gguf_meta.TensorInfo = undefined;
    for (tensors, infos[0..tensors.len]) |t, *info| info.* = .{ .name = t, .ggml_type = 0 };
    const kvs = [_]gguf_meta.KV{
        .{ .key = "general.architecture", .value = .{ .str = arch } },
        .{ .key = "qwen35moe.nextn_predict_layers", .value = .{ .u32_v = 1 } },
        .{ .key = "tokenizer.ggml.tokens", .value = .{ .str_array = &.{ "<unk>", "a", "b" } } },
    };
    const bytes = try gguf_meta.buildHeaderWithTensors(a, &kvs, infos[0..tensors.len]);
    defer a.free(bytes);
    try dir.writeFile(std.testing.io, .{ .sub_path = name, .data = bytes });
}

test "an `-mtp-` or `-mtp.` name is told by its tensors: a model with its head inside loads, a head alone is a companion" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const Case = struct { file: []const u8, arch: []const u8 = "qwen35moe", tensors: []const []const u8, model: bool };
    for ([_]Case{
        .{ .file = "Q-35B-MTP-Q4_K_M.gguf", .tensors = &with_head, .model = true },
        .{ .file = "RVN-IQ3_M-mtp.gguf", .tensors = &with_head, .model = true },
        .{ .file = "DeepSeek-V4-Flash-MTP-IQ2.gguf", .tensors = &with_head, .model = true },
        .{ .file = "Q-35B-MTP-Q8_0.gguf", .tensors = &head_only, .model = false },
        .{ .file = "Q-35B-mtp.gguf", .tensors = &head_only, .model = false },
        .{ .file = "Q-renumbered-mtp.gguf", .tensors = &.{ "blk.0.attn_q.weight", "blk.0.nextn.eh_proj.weight" }, .model = false },
        .{ .file = "DeepSeek-V4-Flash-MTP-Q4K-Q8_0-F32.gguf", .tensors = &deepseek_head, .model = false },
        .{ .file = "G-4-31B-MTP-Q8_0.gguf", .arch = "gemma4-assistant", .tensors = &with_head, .model = false },
        // A name that is a head's whatever it holds.
        .{ .file = "mtp-Q-35B-Q4_K_M.gguf", .tensors = &with_head, .model = false },
        .{ .file = "Q-35B-mtp-head.gguf", .tensors = &with_head, .model = false },
        .{ .file = "mtp.gguf", .tensors = &with_head, .model = false },
        .{ .file = "mtp_nemochonk.gguf", .tensors = &with_head, .model = false },
    }, 0..) |c, i| {
        errdefer std.debug.print("{s}\n", .{c.file});
        var folder_buf: [16]u8 = undefined;
        const folder = try std.fmt.bufPrint(&folder_buf, "{d}", .{i});
        try tmp.dir.createDirPath(io, folder);
        var dir = try tmp.dir.openDir(io, folder, .{ .iterate = true });
        defer dir.close(io);
        try plantTensors(dir, c.file, c.arch, c.tensors);
        const in = try std.fs.path.join(a, &.{ root, folder });
        defer a.free(in);
        const path = try std.fs.path.join(a, &.{ in, c.file });
        defer a.free(path);
        try std.testing.expectEqual(c.model, isGgufModelPath(io, in));
        if (c.model) {
            for ([_][]const u8{ path, in }) |named| {
                const got = try resolveGgufFile(io, a, named);
                defer a.free(got);
                try std.testing.expectEqualStrings(path, got);
            }
        } else {
            try std.testing.expectError(error.SidecarGgufFile, resolveGgufFile(io, a, path));
            try std.testing.expectError(error.NoGgufFile, resolveGgufFile(io, a, in));
        }
        // Beside another trunk, only a head is that trunk's companion.
        const trunk = try std.fs.path.join(a, &.{ in, "zz-trunk.gguf" });
        defer a.free(trunk);
        const head = findMtpSidecar(io, a, trunk);
        defer if (head) |h| a.free(h);
        try std.testing.expectEqual(!c.model, head != null);
    }
}

test "a split set named `-mtp-` is told by all its shards, in any order: block 0 makes a model, a head's mark in any part a head" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const block = [_][]const u8{"blk.0.attn_q.weight"};
    const mark = [_][]const u8{"blk.0.nextn.eh_proj.weight"};
    const late = [_][]const u8{ "blk.48.attn_q.weight", "blk.48.nextn.eh_proj.weight" };
    const legacy = "DeepSeek-V4-N-MTP-Q4";
    // By its number, `lost`: the part taken away; `cut`: the part whose header ends at its last tensor's name.
    const Case = struct { parts: []const []const []const u8, is: enum { model, head, neither }, stem: []const u8 = "Q-MTP-Q4", arch: []const u8 = "qwen35moe", lost: usize = 0, cut: usize = 0 };
    for ([_]Case{
        .{ .parts = &.{ &.{}, &.{"output.weight"}, &with_head }, .is = .model },
        .{ .parts = &.{ &.{}, &.{"output.weight"}, &head_only }, .is = .head },
        .{ .parts = &.{ &block, &mark }, .is = .head },
        .{ .parts = &.{ &mark, &block }, .is = .head },
        .{ .parts = &.{ &block, &.{"output.weight"}, &mark }, .is = .head },
        .{ .parts = &.{ &block, &late }, .is = .model },
        .{ .parts = &.{ &late, &block }, .is = .model },
        .{ .parts = &.{ &.{"output.weight"}, &block }, .is = .head, .arch = "gemma4-assistant" },
        .{ .parts = &.{ &block, &mark }, .is = .neither, .lost = 2 },
        .{ .parts = &.{ &late, &block }, .is = .neither, .lost = 1 },
        .{ .parts = &.{ &mark, &block }, .is = .neither, .lost = 2 },
        .{ .parts = &.{ &block, &mark }, .is = .neither, .lost = 1 },
        .{ .parts = &.{ &mark, &block }, .is = .neither, .cut = 2 },
        .{ .parts = &.{ &block, &mark }, .is = .neither, .cut = 1 },
        .{ .parts = &.{ &(mark ++ block), &late }, .is = .neither, .cut = 1 },
        .{ .parts = &.{ &block, &late }, .is = .neither, .arch = "gemma4-assistant", .lost = 2 },
        .{ .parts = &.{ &block, &late }, .is = .neither, .arch = "gemma4-assistant", .cut = 1 },
        .{ .parts = &.{ &block, &late }, .is = .neither, .arch = "gemma4-assistant", .cut = 2 },
        // DeepSeek's name makes a head of no half set, only of a whole one, or of a lone file nothing can read.
        .{ .stem = legacy, .parts = &.{ &block, &late }, .is = .model },
        .{ .stem = legacy, .parts = &.{ &deepseek_head, &.{"output.weight"} }, .is = .head },
        .{ .stem = legacy, .parts = &.{ &block, &late }, .is = .neither, .lost = 2 },
        .{ .stem = legacy, .parts = &.{ &late, &block }, .is = .neither, .lost = 1 },
        .{ .stem = legacy, .parts = &.{ &block, &late }, .is = .neither, .cut = 2 },
        .{ .stem = legacy, .parts = &.{ &late, &block }, .is = .neither, .cut = 1 },
        .{ .stem = legacy, .parts = &.{ &mark, &block }, .is = .neither, .lost = 2 },
        .{ .stem = legacy, .parts = &.{&deepseek_head}, .is = .head, .cut = 1 },
    }, 0..) |c, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        var buf: [64]u8 = undefined;
        const folder = try std.fmt.bufPrint(&buf, "{d}/Q4", .{i});
        try tmp.dir.createDirPath(io, folder);
        var dir = try tmp.dir.openDir(io, folder, .{});
        defer dir.close(io);
        const in = try std.fs.path.join(a, &.{ root, folder });
        defer a.free(in);
        for (c.parts, 1..) |tensors, n| {
            if (n == c.lost) continue;
            var name_buf: [64]u8 = undefined;
            const name = try std.fmt.bufPrint(&name_buf, "{s}-{d:0>5}-of-{d:0>5}.gguf", .{ c.stem, n, c.parts.len });
            // The first part alone names the arch, as a splitter writes it.
            try plantTensors(dir, name, if (n == 1) c.arch else "", tensors);
            if (n != c.cut) continue;
            const whole = try dir.readFileAlloc(io, name, a, .limited(4096));
            defer a.free(whole);
            try dir.writeFile(io, .{ .sub_path = name, .data = whole[0..std.mem.lastIndexOf(u8, whole, tensors[tensors.len - 1]).?] });
        }
        for (1..c.parts.len + 1) |n| {
            const part = try std.fmt.allocPrint(a, "{s}/{s}-{d:0>5}-of-{d:0>5}.gguf", .{ in, c.stem, n, c.parts.len });
            defer a.free(part);
            try std.testing.expectEqual(c.is != .model, isGgufSidecar(io, std.Io.Dir.cwd(), part));
            if (c.is != .model) try std.testing.expectError(error.SidecarGgufFile, resolveGgufFile(io, a, part));
        }
        const repo = std.fs.path.dirname(in).?;
        try std.testing.expectEqual(c.is == .model, isGgufModelPath(io, repo));
        if (c.is == .model) {
            const got = try resolveGgufFile(io, a, repo);
            defer a.free(got);
            try std.testing.expect(std.mem.startsWith(u8, std.fs.path.basename(got)[c.stem.len..], "-00001-of-"));
        } else try std.testing.expectError(error.NoGgufFile, resolveGgufFile(io, a, repo));
        const trunk = try std.fs.path.join(a, &.{ in, "zz-trunk.gguf" });
        defer a.free(trunk);
        const head = findMtpSidecar(io, a, trunk);
        defer if (head) |h| a.free(h);
        try std.testing.expectEqual(c.is == .head, head != null);
    }
}
