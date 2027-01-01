//! The media plugins gen.zig serves, every registered one: the one place the host asks which media plugin a type or a
//! pack is.

const std = @import("std");
const abi = @import("../../../abi/media.zig");
const common = @import("../../../abi/common.zig");
const sdk_plugin = @import("../../../sdk/plugin.zig");
const registry = @import("../../../plugins/registry.zig");
const pack_dir = @import("../../registry/pack_dir.zig");
const FsPackDir = pack_dir.FsPackDir;
const log = @import("../../../sdk/util/log.zig");
const outside = @import("../../plugins/loader.zig");

pub const MediaTable = abi.MediaTable;

/// The registered media plugins, in registry order.
const entries = blk: {
    var out: []const sdk_plugin.Entry = &.{};
    for (registry.entries) |e| if (e.media != null) {
        out = out ++ .{e};
    };
    break :blk out;
};

/// Every media plugin's table.
pub const tables: [entries.len]*const MediaTable = blk: {
    var out: [entries.len]*const MediaTable = undefined;
    for (entries, &out) |e, *t| t.* = e.media.?;
    break :blk out;
};

/// Each table's model type: the first `model_type` its plugin claims (what discovery, the registry and the app call
/// the pack: `AudioVideo` for LTX, `minimax_music3` for Music 3), else its name. A pack claimed by its config.json
/// `model_type` reports that type instead (`claimType`).
pub const types: [entries.len][]const u8 = blk: {
    var out: [entries.len][]const u8 = undefined;
    for (entries, &out) |e, *ty| ty.* = if (e.plugin.claims.len > 0) e.plugin.claims[0] else e.plugin.name;
    break :blk out;
};

/// The served table for `model_type` (the type `claimType` reports for a pack), or null: a table's own type, else the
/// first served table that claims the type.
pub fn byName(model_type: []const u8) ?*const MediaTable {
    if (model_type.len > 0) for (outside.entries()) |e| if (e.media) |t| {
        if (std.mem.eql(u8, typeOf(t), model_type) or t.claims(.of(model_type), &pack_dir.none) == .by_type) return t;
    };
    for (tables, types) |t, ty| if (std.mem.eql(u8, ty, model_type)) return t;
    if (model_type.len == 0) return null;
    for (tables) |t| if (t.claims(.of(model_type), &pack_dir.none) == .by_type) return t;
    return null;
}

/// The model type a served table reports for its packs (an outside plugin's: its first declared type).
pub fn typeOf(t: *const MediaTable) []const u8 {
    for (tables, types) |x, ty| if (x == t) return ty;
    if (outside.ownerOf(t)) |p| if (p.manifest.claims.len > 0) return p.manifest.claims.slice()[0].slice();
    return t.name.slice();
}

/// `t`'s modality as the host enum `M` (same tag names).
pub fn modalityAs(comptime M: type, t: *const MediaTable) M {
    return std.meta.stringToEnum(M, @tagName(t.modality)).?;
}

/// The config.json bound discovery has always read under.
const max_config_bytes = 4 * 1024 * 1024;

/// The served table that wins `dir` under the registry's rank rules (every registered plugin claims, the highest rank
/// wins), or null: no claim, a tie, or a model plugin's win.
pub fn claim(dir: *const common.PackDir) ?*const MediaTable {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    return (claimWith(arena.allocator(), dir) orelse return null).t;
}

/// A claimed pack: its served table and the model type it reports (in `a`). A pack claimed by its config.json
/// `model_type` reports that type, as discovery always has; a pack claimed by its marker files reports the table's.
const Claimed = struct { t: *const MediaTable, model_type: []const u8 };

fn claimWith(a: std.mem.Allocator, dir: *const common.PackDir) ?Claimed {
    const cfg_len = dir.fileBytes("config.json");
    var why: common.Verdict = .{};
    const cfg: []const u8 = if (cfg_len == 0 or cfg_len > max_config_bytes) "" else blk: {
        const buf = a.alloc(u8, @intCast(cfg_len)) catch return null;
        break :blk dir.readFile("config.json", buf, &why) orelse "";
    };
    const mt = sdk_plugin.modelTypeOf(a, cfg) catch "";
    if (outside.winner(mt, cfg, dir)) |p| if (p.entry().media) |t| {
        var one: [1]common.Claim = undefined;
        return .{ .t = t, .model_type = if (sdk_plugin.claimsOf(&.{p.entry()}, mt, cfg, dir, &one)[0] == .by_type) mt else typeOf(t) };
    };
    var claims_buf: [registry.entries.len]common.Claim = undefined;
    const claims = sdk_plugin.claimsOf(&registry.entries, mt, cfg, dir, &claims_buf);
    const i = (common.pick(claims) catch {
        log.warn("[gen] two plugins claim the pack at one rank ({s}); it is not served as media\n", .{mt});
        return null;
    }) orelse return null;
    const t = registry.entries[i].media orelse return null;
    return .{ .t = t, .model_type = if (claims[i] == .by_type) mt else typeOf(t) };
}

/// The model type of the served pack in open folder `d` (owned by `allocator`), or null when no served table wins it.
pub fn claimTypeIn(io: std.Io, d: std.Io.Dir, allocator: std.mem.Allocator) ?[]u8 {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const fs: FsPackDir = .{ .io = io, .root = d };
    const c = claimWith(arena.allocator(), &fs.packDir()) orelse return null;
    return allocator.dupe(u8, c.model_type) catch null;
}

/// `claim` over the folder at absolute `model_dir`.
pub fn claimPath(io: std.Io, model_dir: []const u8) ?*const MediaTable {
    if (model_dir.len == 0 or !std.fs.path.isAbsolute(model_dir)) return null; // openDirAbsolute UB class
    var d = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return null;
    defer d.close(io);
    return claimIn(io, d);
}

/// `claim` over an open folder.
pub fn claimIn(io: std.Io, d: std.Io.Dir) ?*const MediaTable {
    const fs: FsPackDir = .{ .io = io, .root = d };
    return claim(&fs.packDir());
}

/// The most voices (or languages) a row lists: a pack's files are untrusted.
const max_choices = 256;

/// The speech members of the row of the pack in `dir`, as its plugin answers them:
/// `,"voices":[…],"languages":[…],"voice_cloning":…`, an empty list left out. "" = nothing to say. Caller frees.
pub fn speechJson(a: std.mem.Allocator, t: *const MediaTable, dir: *const common.PackDir) ![]u8 {
    if (t.size < @offsetOf(MediaTable, "speech_info") + @sizeOf(@FieldType(MediaTable, "speech_info"))) return a.dupe(u8, "");
    const ask = t.speech_info orelse return a.dupe(u8, "");
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const Lists = struct {
        a: std.mem.Allocator,
        voices: std.ArrayList([]const u8) = .empty,
        languages: std.ArrayList([]const u8) = .empty,

        fn keep(self: *@This(), list: *std.ArrayList([]const u8), name: []const u8) void {
            if (list.items.len == max_choices or !std.unicode.utf8ValidateSlice(name)) return;
            list.append(self.a, self.a.dupe(u8, name) catch return) catch {};
        }
        fn voice(ctx: *anyopaque, name: common.Str) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.keep(&self.voices, name.slice());
        }
        fn language(ctx: *anyopaque, name: common.Str) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.keep(&self.languages, name.slice());
        }
    };
    var lists: Lists = .{ .a = arena.allocator() };
    var info: abi.SpeechInfo = .{ .ctx = &lists, .voice = Lists.voice, .language = Lists.language };
    ask(dir, &info);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    if (lists.voices.items.len > 0) try out.print(a, ",\"voices\":{f}", .{std.json.fmt(lists.voices.items, .{})});
    if (lists.languages.items.len > 0) try out.print(a, ",\"languages\":{f}", .{std.json.fmt(lists.languages.items, .{})});
    try out.print(a, ",\"voice_cloning\":{}", .{info.clones});
    return out.toOwnedSlice(a);
}

/// `speechJson` of the pack at absolute `model_dir`; "" when no media plugin serves it.
pub fn speechJsonAt(io: std.Io, a: std.mem.Allocator, model_dir: []const u8) ![]u8 {
    if (model_dir.len == 0 or !std.fs.path.isAbsolute(model_dir)) return a.dupe(u8, ""); // openDirAbsolute UB class
    var d = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return a.dupe(u8, "");
    defer d.close(io);
    const fs: FsPackDir = .{ .io = io, .root = d };
    const dir = fs.packDir();
    return speechJson(a, claim(&dir) orelse return a.dupe(u8, ""), &dir);
}

// ── tests ──

const testing = std.testing;

test "served set: each served type resolves to its registered media table, nothing else does" {
    for (tables, types) |t, ty| {
        try testing.expectEqual(t, byName(ty).?);
        try testing.expectEqualStrings(ty, typeOf(t));
    }
    try testing.expectEqualStrings("AudioVideo", typeOf(byName("AudioVideo").?));
    try testing.expect(byName("gemma4") == null and byName("") == null and byName("ltx") == null);
    try testing.expectEqualStrings("flux2", byName("flux2").?.name.slice());
    try testing.expectEqualStrings("qwen_image", byName("qwen_image").?.name.slice());
    try testing.expectEqualStrings("hunyuan3d", byName("hunyuan3d_2_1").?.name.slice());
}

test "served set: a pack the served plugin claims routes to it; a stranger's pack and an empty dir do not" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try testing.expect(claimIn(io, tmp.dir) == null);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"gemma4\"}" });
    try testing.expect(claimIn(io, tmp.dir) == null);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"stable_audio3\"}" });
    try testing.expectEqualStrings("stable_audio3", claimIn(io, tmp.dir).?.name.slice());
}

const fixture = @import("../../../sdk/testing/fixture.zig");

fn expectSpeech(t: *const MediaTable, files: []const fixture.File, want: []const u8) !void {
    const mem: fixture.MemDir = .{ .files = files };
    const got = try speechJson(testing.allocator, t, &mem.packDir());
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(want, got);
}

test "speech choices: each speech plugin answers for its own pack" {
    const a = testing.allocator;
    const voices = try fixture.safetensors(a, &.{ .{ .name = "am_adam", .shape = &.{1}, .data = &.{0} }, .{ .name = "af_heart", .shape = &.{1}, .data = &.{0} } });
    defer a.free(voices);
    try expectSpeech(byName("kokoro").?, &.{.{ .name = "voices.safetensors", .bytes = voices }}, ",\"voices\":[\"af_heart\",\"am_adam\"],\"voice_cloning\":false");
    try expectSpeech(byName("supertonic").?, &.{},
        \\,"voices":["F1","F2","F3","F4","F5","M1","M2","M3","M4","M5"],"languages":["ar","bg","cs","da","de","el","en","es","et","fi","fr","hi","hr","hu","id","it","ja","ko","lt","lv","nl","pl","pt","ro","ru","sk","sl","sv","tr","uk","vi"],"voice_cloning":false
    );

    const phonon = byName("gradium_phonon_tts").?;
    try expectSpeech(phonon, &.{.{ .name = "config.json", .bytes = "{\"languages\":[\"en\",\"fr\"],\"conditioners\":[{\"name\":\"num_speakers\",\"lut\":{\"possible_values\":[\"1\"]}},{\"name\":\"voice_name\",\"lut\":{\"possible_values\":[\"amy\",\"ben\"],\"default_value\":\"ben\"}}]}" }}, ",\"voices\":[\"ben\",\"amy\"],\"languages\":[\"en\",\"fr\"],\"voice_cloning\":false");
    try expectSpeech(phonon, &.{
        .{ .name = "config.json", .bytes = "{}" },
        .{ .name = "default-voice.safetensors", .bytes = "x" },
        .{ .name = "voices/v1.safetensors", .bytes = "x" },
    }, ",\"voices\":[\"default\",\"v1\"],\"languages\":[\"en\"],\"voice_cloning\":false");
}

test "speech choices: a Qwen3-TTS pack's kind decides whether it clones, has speakers or neither" {
    const a = testing.allocator;
    const t = byName("qwen3_tts").?;
    const talker = "\"talker_config\":{\"vocab_size\":3072,\"codec_language_id\":{\"english\":2050,\"beijing_dialect\":2074,\"chinese\":2055},\"spk_id\":{\"ryan\":3061,\"dialect_dan\":3062,\"gone\":9999}}}";
    const languages = ",\"languages\":[\"english\",\"chinese\"]";
    const weights = try fixture.safetensors(a, &.{.{ .name = "speaker_encoder.fc.weight", .shape = &.{1}, .data = &.{0} }});
    defer a.free(weights);
    const clip: fixture.File = .{ .name = "model.safetensors", .bytes = weights };
    try expectSpeech(t, &.{ .{ .name = "config.json", .bytes = "{\"tts_model_type\":\"base\"," ++ talker }, clip }, languages ++ ",\"voice_cloning\":true");
    try expectSpeech(t, &.{.{ .name = "config.json", .bytes = "{\"tts_model_type\":\"base\"," ++ talker }}, languages ++ ",\"voice_cloning\":false");
    try expectSpeech(t, &.{.{ .name = "config.json", .bytes = "{\"tts_model_type\":\"custom_voice\"," ++ talker }}, ",\"voices\":[\"ryan\",\"dialect_dan\"]" ++ languages ++ ",\"voice_cloning\":false");
    try expectSpeech(t, &.{.{ .name = "config.json", .bytes = "{\"tts_model_type\":\"voice_design\"," ++ talker }}, languages ++ ",\"voice_cloning\":false");
}

test "speech choices: Ming clones only with its speaker encoder; an older table and another modality say nothing" {
    const ming = byName("dense").?;
    for ([_]bool{ false, true }) |encoder| {
        const mem: fixture.MemDir = .{ .files = if (encoder) &.{.{ .name = "campplus.onnx", .bytes = "x" }} else &.{} };
        const got = try speechJson(testing.allocator, ming, &mem.packDir());
        defer testing.allocator.free(got);
        try testing.expect(std.mem.startsWith(u8, got, ",\"voices\":[\"US_Emma\",\"UK_George\""));
        try testing.expect(std.mem.endsWith(u8, got, if (encoder) "],\"voice_cloning\":true" else "],\"voice_cloning\":false"));
    }
    var older = byName("supertonic").?.*;
    older.size = @offsetOf(MediaTable, "speech_info");
    try expectSpeech(&older, &.{}, "");
    try expectSpeech(byName("flux2").?, &.{}, "");
}
