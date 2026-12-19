//! Parsed `tekken.json` disk cache (#14393). A cold Mistral load parses a
//! multi-MB JSON DOM and base64-decodes every vocab entry twice (once to size
//! the string slab, once to fill it). The tokenizer that lands is a handful of
//! slab-referencing tables, so it serializes to a compact blob under
//! `~/.mlx-serve/tokenizer-cache/` keyed by the file's content hash — a hit
//! reads one blob and fills the maps, skipping the JSON and both decode passes.
//! Every failure path (no cache dir, stale hash, torn or corrupt blob) falls
//! back to the real parse; a cache can never fail a load. After a store the
//! directory is capped (`max_cache_entries`); the oldest blobs go first.

const std = @import("std");
const env = @import("../../env.zig");
const crt = @import("../util/crt.zig");
const io_util = @import("../util/io_util.zig");
const log = @import("../util/log.zig");
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const FlaggedSpecial = @import("tokenizer.zig").FlaggedSpecial;
const buildBytesToUnicode = @import("pretokenize.zig").buildBytesToUnicode;

const MAGIC = "TEKNCACH";
const VERSION: u32 = 1;

/// Fixed header (all integers little-endian):
///   magic[8] | u32 version | u64 content_hash | u32 num_specials |
///   u32 bos+1 | u32 eos+1 | u32 unk+1 | u32 vocab_count | u32 special_count |
///   u32 flagged_count | u64 slab_len
/// then the string slab, then records:
///   vocab:    {u32 id, u32 off, u32 len} × vocab_count
///   specials: {u32 id, u32 off, u32 len} × special_count
///   flagged:  u32 special_record_index × flagged_count
const HEADER_LEN = 8 + 4 + 8 + 4 * 7 + 8;
const REC_LEN = 12;

/// Distinct `tekken.json` revisions a user might download; anything past this
/// drops the LRU blob so the directory cannot grow without bound.
const max_cache_entries: usize = 16;

const CacheFile = struct {
    hash: u64,
    mtime_ns: i128,
};

const Rec = struct { id: u32, off: u32, len: u32 };

fn contentHash(content: []const u8) u64 {
    return std.hash.XxHash64.hash(0, content);
}

fn cacheRoot(allocator: std.mem.Allocator) ![]u8 {
    const home = env.span(.HOME) orelse return error.NoHome;
    return std.fmt.allocPrint(allocator, "{s}/.mlx-serve/tokenizer-cache", .{home});
}

fn cachePath(allocator: std.mem.Allocator, hash: u64) ![]u8 {
    const root = try cacheRoot(allocator);
    defer allocator.free(root);
    return std.fmt.allocPrint(allocator, "{s}/{x:0>16}.tek", .{ root, hash });
}

fn putU32(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, v: u32) !void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    try buf.appendSlice(allocator, &b);
}

fn putU64(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, v: u64) !void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    try buf.appendSlice(allocator, &b);
}

/// One record per `vocab`/`special_tokens` entry; every `off+len` lands inside `slab`
/// or the entry is skipped (a corrupt tokenizer never serializes a bad record).
fn collectRecs(
    allocator: std.mem.Allocator,
    map: *const std.StringHashMap(u32),
    slab: []const u8,
    recs: *std.ArrayList(Rec),
    seen: *std.AutoHashMap(u32, void),
) !void {
    var it = map.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        const off = @intFromPtr(key.ptr) -| @intFromPtr(slab.ptr);
        if (off + key.len > slab.len or seen.contains(entry.value_ptr.*)) continue;
        try recs.append(allocator, .{ .id = entry.value_ptr.*, .off = @intCast(off), .len = @intCast(key.len) });
        try seen.put(entry.value_ptr.*, {});
    }
}

/// Serialize `tok` into the cache blob for `content`'s hash. `tok` must be a
/// tekken tokenizer whose map strings live in `string_slab` (what
/// `parseTekkenContent` returns).
fn serialize(allocator: std.mem.Allocator, content_hash: u64, tok: *const Tokenizer) ![]u8 {
    const slab = tok.string_slab orelse return error.NoSlab;
    var specials: std.ArrayList(Rec) = .empty;
    defer specials.deinit(allocator);
    var seen = std.AutoHashMap(u32, void).init(allocator);
    defer seen.deinit();
    try collectRecs(allocator, &tok.special_tokens, slab, &specials, &seen);

    var vocab: std.ArrayList(Rec) = .empty;
    defer vocab.deinit(allocator);
    try collectRecs(allocator, &tok.vocab, slab, &vocab, &seen);

    // flagged specials reference their special record so the rebuilt
    // `.content` slice points at the same slab bytes the special holds.
    var flagged_idx: std.ArrayList(u32) = .empty;
    defer flagged_idx.deinit(allocator);
    for (tok.flagged_specials) |f| {
        var idx: ?u32 = null;
        for (specials.items, 0..) |rec, i| {
            if (rec.id == f.id) {
                idx = @intCast(i);
                break;
            }
        }
        if (idx) |i| try flagged_idx.append(allocator, i);
    }

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    try buf.appendSlice(allocator, MAGIC);
    try putU32(&buf, allocator, VERSION);
    try putU64(&buf, allocator, content_hash);
    try putU32(&buf, allocator, 0); // num_specials: ids are already absolute; kept for format clarity
    try putU32(&buf, allocator, if (tok.bos_id) |v| v + 1 else 0);
    try putU32(&buf, allocator, if (tok.eos_id) |v| v + 1 else 0);
    try putU32(&buf, allocator, if (tok.unk_id) |v| v + 1 else 0);
    try putU32(&buf, allocator, @intCast(vocab.items.len));
    try putU32(&buf, allocator, @intCast(specials.items.len));
    try putU32(&buf, allocator, @intCast(flagged_idx.items.len));
    try putU64(&buf, allocator, @intCast(slab.len));
    try buf.appendSlice(allocator, slab);
    for (vocab.items) |r| {
        try putU32(&buf, allocator, r.id);
        try putU32(&buf, allocator, r.off);
        try putU32(&buf, allocator, r.len);
    }
    for (specials.items) |r| {
        try putU32(&buf, allocator, r.id);
        try putU32(&buf, allocator, r.off);
        try putU32(&buf, allocator, r.len);
    }
    for (flagged_idx.items) |i| try putU32(&buf, allocator, i);
    return buf.toOwnedSlice(allocator);
}

fn readRecs(bytes: []const u8, recs: []Rec) void {
    for (recs, 0..) |*r, i| {
        const at = i * REC_LEN;
        r.* = .{
            .id = std.mem.readInt(u32, bytes[at..][0..4], .little),
            .off = std.mem.readInt(u32, bytes[at + 4 ..][0..4], .little),
            .len = std.mem.readInt(u32, bytes[at + 8 ..][0..4], .little),
        };
    }
}

/// Rebuild the tokenizer `serialize` wrote. Corrupt lengths/offsets (a torn or
/// hand-edited blob) are `error.BadCache`; the caller falls back to the parse.
fn deserialize(allocator: std.mem.Allocator, bytes: []const u8) !Tokenizer {
    if (bytes.len < HEADER_LEN or !std.mem.eql(u8, bytes[0..8], MAGIC)) return error.BadCache;
    if (std.mem.readInt(u32, bytes[8..][0..4], .little) != VERSION) return error.BadCache;
    const bos_id = plusOne(std.mem.readInt(u32, bytes[24..][0..4], .little));
    const eos_id = plusOne(std.mem.readInt(u32, bytes[28..][0..4], .little));
    const unk_id = plusOne(std.mem.readInt(u32, bytes[32..][0..4], .little));
    const vocab_count: usize = std.mem.readInt(u32, bytes[36..][0..4], .little);
    const special_count: usize = std.mem.readInt(u32, bytes[40..][0..4], .little);
    const flagged_count: usize = std.mem.readInt(u32, bytes[44..][0..4], .little);
    const slab_len: usize = @intCast(std.mem.readInt(u64, bytes[48..][0..8], .little));

    const recs_len = (vocab_count + special_count) * REC_LEN + flagged_count * 4;
    if (slab_len > bytes.len or recs_len > bytes.len or HEADER_LEN + slab_len + recs_len != bytes.len)
        return error.BadCache;

    const slab = try allocator.dupe(u8, bytes[HEADER_LEN .. HEADER_LEN + slab_len]);
    errdefer allocator.free(slab);
    const recs_at = HEADER_LEN + slab_len;
    const vocab_recs = try allocator.alloc(Rec, vocab_count);
    defer allocator.free(vocab_recs);
    const special_recs = try allocator.alloc(Rec, special_count);
    defer allocator.free(special_recs);
    readRecs(bytes[recs_at .. recs_at + vocab_count * REC_LEN], vocab_recs);
    readRecs(bytes[recs_at + vocab_count * REC_LEN ..][0 .. special_count * REC_LEN], special_recs);

    var vocab = std.StringHashMap(u32).init(allocator);
    errdefer vocab.deinit();
    var id_to_token = std.AutoHashMap(u32, []const u8).init(allocator);
    errdefer id_to_token.deinit();
    var special_tokens = std.StringHashMap(u32).init(allocator);
    errdefer special_tokens.deinit();
    try vocab.ensureTotalCapacity(@intCast(vocab_count));
    try id_to_token.ensureTotalCapacity(@intCast(vocab_count + special_count));
    try special_tokens.ensureTotalCapacity(@intCast(special_count));

    for (vocab_recs) |r| {
        if (@as(usize, r.off) + r.len > slab_len) return error.BadCache;
        const s = slab[r.off .. r.off + r.len];
        try vocab.put(s, r.id);
        try id_to_token.put(r.id, s);
    }
    for (special_recs) |r| {
        if (@as(usize, r.off) + r.len > slab_len) return error.BadCache;
        const s = slab[r.off .. r.off + r.len];
        try special_tokens.put(s, r.id);
        try id_to_token.put(r.id, s);
    }

    const flag_at = recs_at + (vocab_count + special_count) * REC_LEN;
    const flagged: []FlaggedSpecial = if (flagged_count > 0)
        try allocator.alloc(FlaggedSpecial, flagged_count)
    else
        &.{};
    errdefer if (flagged.len > 0) allocator.free(flagged);
    for (flagged, 0..) |*f, i| {
        const idx: usize = std.mem.readInt(u32, bytes[flag_at + i * 4 ..][0..4], .little);
        if (idx >= special_count) return error.BadCache;
        const r = special_recs[idx];
        f.* = .{ .id = r.id, .content = slab[r.off .. r.off + r.len] };
    }

    const b2u = buildBytesToUnicode();
    var unicode_to_byte = std.AutoHashMap(u21, u8).init(allocator);
    errdefer unicode_to_byte.deinit();
    for (b2u, 0..) |cp, b| try unicode_to_byte.put(cp, @intCast(b));

    const special_index = try Tokenizer.SpecialIndex.init(allocator, &special_tokens);

    return Tokenizer{
        .vocab = vocab,
        .id_to_token = id_to_token,
        .merge_ranks = @FieldType(Tokenizer, "merge_ranks").init(allocator),
        .allocator = allocator,
        .special_tokens = special_tokens,
        .tok_type = .byte_level_bpe,
        .digit_group = 3,
        .pretok_style = .tekken,
        .ignore_merges = true,
        .rank_bpe = true,
        .unk_id = unk_id,
        .byte_to_unicode = b2u,
        .unicode_to_byte = unicode_to_byte,
        .bos_id = bos_id,
        .eos_id = eos_id,
        .string_slab = slab,
        .flagged_specials = flagged,
        .special_index = special_index,
    };
}

fn plusOne(v: u32) ?u32 {
    return if (v == 0) null else v - 1;
}

/// The cached tokenizer for this `tekken.json` content, or null on any miss —
/// the caller then runs the real parse (and `store`s the result). Corruption
/// falls through the same way; only an allocation failure propagates.
pub fn load(io: std.Io, allocator: std.mem.Allocator, content: []const u8) !?Tokenizer {
    const path = cachePath(allocator, contentHash(content)) catch return null;
    defer allocator.free(path);
    const file = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return null;
    defer file.close(io);
    var rb: [4096]u8 = undefined;
    var rs = file.reader(io, &rb);
    const bytes = rs.interface.allocRemaining(allocator, .limited(256 * 1024 * 1024)) catch return null;
    defer allocator.free(bytes);
    if (bytes.len >= HEADER_LEN and
        std.mem.readInt(u64, bytes[12..][0..8], .little) != contentHash(content)) return null;
    const tok = deserialize(allocator, bytes) catch |e| switch (e) {
        error.OutOfMemory => return e,
        else => return null,
    };
    return tok;
}

/// Persist `tok` for `content`'s hash: a same-directory tmp file renamed into
/// place so a concurrent reader never sees a torn blob. Every failure is
/// swallowed — the cache is an accelerator, never a dependency.
pub fn store(io: std.Io, allocator: std.mem.Allocator, content: []const u8, tok: *const Tokenizer) void {
    storeInner(io, allocator, content, tok) catch |e| {
        log.debug("tekken cache: store skipped ({s})", .{@errorName(e)});
    };
}

fn pruneCache(io: std.Io, allocator: std.mem.Allocator, root: []const u8, keep_hash: u64) void {
    pruneCacheInner(io, allocator, root, keep_hash) catch |e| {
        log.debug("tekken cache: prune skipped ({s})", .{@errorName(e)});
    };
}

fn pruneCacheInner(io: std.Io, allocator: std.mem.Allocator, root: []const u8, keep_hash: u64) !void {
    const root_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{root}, 0);
    defer allocator.free(root_z);
    var dir = std.Io.Dir.openDirAbsolute(io, root_z, .{ .iterate = true }) catch return;
    defer dir.close(io);
    var files: std.ArrayList(CacheFile) = .empty;
    defer files.deinit(allocator);
    var it = dir.iterate();
    while (it.next(io) catch break) |e| {
        if (e.kind != .file or !std.mem.endsWith(u8, e.name, ".tek")) continue;
        const hash = std.fmt.parseInt(u64, e.name[0 .. e.name.len - 4], 16) catch continue;
        const st = dir.statFile(io, e.name, .{}) catch continue;
        try files.append(allocator, .{ .hash = hash, .mtime_ns = st.mtime.nanoseconds });
    }
    if (files.items.len <= max_cache_entries) return;
    const less = struct {
        fn cmp(_: void, a: CacheFile, b: CacheFile) bool {
            return a.mtime_ns < b.mtime_ns;
        }
    }.cmp;
    std.sort.pdq(CacheFile, files.items, {}, less);
    var excess = files.items.len - max_cache_entries;
    for (files.items) |ent| {
        if (excess == 0) break;
        if (ent.hash == keep_hash) continue;
        const path = try cachePath(allocator, ent.hash);
        defer allocator.free(path);
        const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{path}, 0);
        defer allocator.free(path_z);
        crt.unlink(path_z);
        excess -= 1;
    }
}

fn storeInner(io: std.Io, allocator: std.mem.Allocator, content: []const u8, tok: *const Tokenizer) !void {
    const root = try cacheRoot(allocator);
    defer allocator.free(root);
    const root_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{root}, 0);
    defer allocator.free(root_z);
    // crt.mkdir is single-level: the parent's line is `~/.mlx-serve`.
    const parent_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{root[0 .. root.len - "/tokenizer-cache".len]}, 0);
    defer allocator.free(parent_z);
    crt.mkdir(parent_z);
    crt.mkdir(root_z);

    const hash = contentHash(content);
    const blob = try serialize(allocator, hash, tok);
    defer allocator.free(blob);
    const path = try cachePath(allocator, hash);
    defer allocator.free(path);
    const tmp = try std.fmt.allocPrint(allocator, "{s}.{x}.tmp", .{ path, io_util.nowMsMonotonic(io) });
    defer allocator.free(tmp);

    const file = try std.Io.Dir.createFileAbsolute(io, tmp, .{});
    defer file.close(io);
    var wb: [8192]u8 = undefined;
    var ws = file.writer(io, &wb);
    try ws.interface.writeAll(blob);
    try ws.interface.flush();
    const tmp_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{tmp}, 0);
    defer allocator.free(tmp_z);
    const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{path}, 0);
    defer allocator.free(path_z);
    if (crt.rename(tmp_z, path_z) != 0) {
        crt.unlink(tmp_z);
        return error.RenameFailed;
    }
    log.info("  tekken tokenizer cache: wrote {d} KB for hash {x}", .{ blob.len / 1024, hash });
    pruneCache(io, allocator, root, hash);
}

// ─── tests ───

const testing = std.testing;

fn miniTekken(a: std.mem.Allocator) ![]u8 {
    return @import("load.zig").buildMiniTekkenJson(a);
}

fn expectSameTokenizer(a: std.mem.Allocator, want: *const Tokenizer, got: *const Tokenizer) !void {
    try testing.expectEqual(want.bos_id, got.bos_id);
    try testing.expectEqual(want.eos_id, got.eos_id);
    try testing.expectEqual(want.unk_id, got.unk_id);
    try testing.expectEqual(want.vocab.count(), got.vocab.count());
    try testing.expectEqual(want.special_tokens.count(), got.special_tokens.count());
    try testing.expectEqual(want.flagged_specials.len, got.flagged_specials.len);
    var vit = want.vocab.iterator();
    while (vit.next()) |e| {
        try testing.expectEqual(e.value_ptr.*, got.vocab.get(e.key_ptr.*) orelse return error.TestExpectedEqual);
    }
    const texts = [_][]const u8{ "hello world 12345", "Москва книга", "<s>[INST] hi [/INST]", "unseen: Αθήνα" };
    for (texts) |text| {
        const w = try want.encode(a, text);
        defer a.free(w);
        const g = try got.encode(a, text);
        defer a.free(g);
        try testing.expectEqualSlices(u32, w, g);
    }
    const ids = try got.encode(a, "hello world 12");
    defer a.free(ids);
    const decoded = try got.decode(a, ids, false);
    defer a.free(decoded);
    try testing.expect(decoded.len > 0);
}

test "tekken cache: serialize/deserialize reproduces the parsed tokenizer" {
    const io = testing.io;
    const a = testing.allocator;
    const raw = try miniTekken(a);
    defer a.free(raw);
    var tok = try @import("load.zig").parseTekkenContent(io, a, raw);
    defer tok.deinit();

    const blob = try serialize(a, contentHash(raw), &tok);
    defer a.free(blob);
    var cached = try deserialize(a, blob);
    defer cached.deinit();
    try expectSameTokenizer(a, &tok, &cached);
    // A flagged special's bytes ride the same slab the rebuilt maps do.
    try testing.expect(cached.flagged_specials.len == tok.flagged_specials.len);
    try testing.expect(@intFromPtr(cached.flagged_specials[0].content.ptr) >=
        @intFromPtr(cached.string_slab.?.ptr));
    try testing.expect(@intFromPtr(cached.flagged_specials[0].content.ptr) <
        @intFromPtr(cached.string_slab.?.ptr) + cached.string_slab.?.len);
}

test "tekken cache: store then load serves the parse; corrupt blobs fall back" {
    const io = testing.io;
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = buf[0..try tmp.dir.realPath(io, &buf)];
    const home_z = try std.fmt.allocPrintSentinel(a, "{s}", .{dir_path}, 0);
    defer a.free(home_z);
    const home = env.override(.HOME, home_z);
    defer home.restore();

    const raw = try miniTekken(a);
    defer a.free(raw);
    var tok = try @import("load.zig").parseTekkenContent(io, a, raw);
    defer tok.deinit();

    // No cache yet.
    try testing.expect((try load(io, a, raw)) == null);
    store(io, a, raw, &tok);
    const path = try cachePath(a, contentHash(raw));
    defer a.free(path);
    {
        const f = try std.Io.Dir.openFileAbsolute(io, path, .{});
        f.close(io);
    }
    var cached = (try load(io, a, raw)).?;
    defer cached.deinit();
    try expectSameTokenizer(a, &tok, &cached);

    // Corrupt the blob: a hash mismatch refuses it, the caller reparses.
    {
        const f = try std.Io.Dir.createFileAbsolute(io, path, .{});
        defer f.close(io);
        var wb: [64]u8 = undefined;
        var ws = f.writer(io, &wb);
        try ws.interface.writeAll("not a tekken cache");
        try ws.interface.flush();
    }
    try testing.expect((try load(io, a, raw)) == null);
}

test "tekken cache: prune drops oldest blobs past the cap" {
    const io = testing.io;
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = buf[0..try tmp.dir.realPath(io, &buf)];
    const home_z = try std.fmt.allocPrintSentinel(a, "{s}", .{dir_path}, 0);
    defer a.free(home_z);
    const home = env.override(.HOME, home_z);
    defer home.restore();

    const raw = try miniTekken(a);
    defer a.free(raw);
    var tok = try @import("load.zig").parseTekkenContent(io, a, raw);
    defer tok.deinit();

    const root = try cacheRoot(a);
    defer a.free(root);
    const root_z = try std.fmt.allocPrintSentinel(a, "{s}", .{root}, 0);
    defer a.free(root_z);
    const parent_z = try std.fmt.allocPrintSentinel(a, "{s}", .{root[0 .. root.len - "/tokenizer-cache".len]}, 0);
    defer a.free(parent_z);
    crt.mkdir(parent_z);
    crt.mkdir(root_z);

    const cap = max_cache_entries;
    for (0..cap + 3) |i| {
        const blob = try serialize(a, i, &tok);
        defer a.free(blob);
        const path = try cachePath(a, i);
        defer a.free(path);
        const f = try std.Io.Dir.createFileAbsolute(io, path, .{});
        defer f.close(io);
        var wb: [4096]u8 = undefined;
        var ws = f.writer(io, &wb);
        try ws.interface.writeAll(blob);
        try ws.interface.flush();
    }
    pruneCache(io, a, root, cap + 2);
    var left: usize = 0;
    var dir = try std.Io.Dir.openDirAbsolute(io, root, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    while (it.next(io) catch break) |e| {
        if (e.kind == .file and std.mem.endsWith(u8, e.name, ".tek")) left += 1;
    }
    try testing.expectEqual(@as(usize, cap), left);
    const keep = try cachePath(a, cap + 2);
    defer a.free(keep);
    std.Io.Dir.openFileAbsolute(io, keep, .{}) catch return error.TestExpectedEqual;
}

fn buildBenchTekken(a: std.mem.Allocator, n: usize) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    try buf.appendSlice(a, "{\"config\":{\"version\":\"v15\",\"default_num_special_tokens\":1000},\"vocab\":[");
    const enc = std.base64.standard.Encoder;
    var b64: [64]u8 = undefined;
    for (0..n) |r| {
        if (r > 0) try buf.append(a, ',');
        var tok: [16]u8 = undefined;
        const tl = std.fmt.bufPrint(&tok, "tok{d}", .{r}) catch unreachable;
        const s = enc.encode(&b64, tok[0..tl.len]);
        try buf.print(a, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ r, s });
    }
    try buf.appendSlice(a,
        \\],"special_tokens":[
        \\{"rank":0,"token_str":"<unk>","is_control":true},
        \\{"rank":1,"token_str":"<s>","is_control":true},
        \\{"rank":2,"token_str":"</s>","is_control":true}
        \\]}
    );
    return buf.toOwnedSlice(a);
}

test "tekken cache ubench: parse vs cached at a Mistral-scale vocab" {
    if (!@import("build_options").slow_tests) return error.SkipZigTest;
    const io_util2 = @import("../util/io_util.zig");
    const io = testing.io;
    const a = testing.allocator;
    const raw = try buildBenchTekken(a, 128 * 1024);
    defer a.free(raw);
    var sw = io_util2.Stopwatch.init(io);

    var tok = try @import("load.zig").parseTekkenContent(io, a, raw);
    const parse_ms = sw.read() / std.time.ns_per_ms;
    const blob = try serialize(a, contentHash(raw), &tok);
    defer a.free(blob);
    sw.reset();
    var cached = try deserialize(a, blob);
    cached.deinit();
    const cache_ms = sw.read() / std.time.ns_per_ms;
    tok.deinit();
    std.debug.print("tekken cache ubench: json {d}MB blob {d}MB parse {d}ms cache-read {d}ms\n", .{
        raw.len / (1 << 20), blob.len / (1 << 20), parse_ms, cache_ms,
    });
}
