//! CPU-side load state (config, tokenizer, chat config) built off the inference thread.

const std = @import("std");
const tokenizer_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const gen_mod = @import("../media_jobs/gen.zig");
const model_mod = @import("../../sdk/config/model.zig");
const chat_mod = @import("../chat/chat.zig");
const model_discovery = @import("discovery.zig");
const gguf_meta = @import("../../sdk/quant/gguf/engine_pick.zig");
const mlx_gguf = @import("../../sdk/quant/gguf/claim.zig");
const GgufChoice = @import("model_settings.zig").GgufChoice;
const splash_families = @import("../../engines/splash/families.zig");
const log = @import("../../sdk/util/log.zig");
const ModelConfig = model_mod.ModelConfig;
const Tokenizer = tokenizer_mod.Tokenizer;
const ChatConfig = chat_mod.ChatConfig;

const GgufRoute = @import("../../sdk/quant/gguf/engine_pick.zig").Route;

/// Plan 05 Phase D: pre-loaded CPU state bundle. Built by the conn thread
/// (CPU only — file I/O + parse, no mlx) ahead of posting a LoadRequest.
/// Ownership transfers to the entry on successful load; on failure the
/// conn thread frees via `freeCpuState`. `gguf` (when set) stays owned by
/// the conn thread either way.
pub const CpuState = struct {
    config: *ModelConfig,
    tok: *Tokenizer,
    chat_config: *ChatConfig,
    /// Non-null when the model is a GGUF served by an embedded engine
    /// (issue #59: discovered/pulled GGUF dirs cold-load on demand).
    gguf: ?GgufRoute = null,
};

/// The `.gguf` MLX serves at `model_dir` (`--mlx-gguf`), null when it claims none or the model's setting `choice` names
/// another engine. Startup and a load on request both route by it. Caller frees.
pub fn mlxGgufPath(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, choice: GgufChoice) ?[]u8 {
    return if (choice.off_mlx) null else mlx_gguf.servablePath(io, allocator, model_dir);
}

/// Phase D: parse config.json, tokenizer, and chat config from `model_dir`
/// into heap pointers ready to hand off to `LoadRequest`. Mirrors the
/// pre-load that main.zig does for the startup model in serve mode.
///
/// Errdefer pattern: for each `try ... else error`, the `deinit` errdefer
/// is registered AFTER the successful init so a downstream failure doesn't
/// call deinit on uninitialized memory. `ModelConfig.deinit` frees the config's
/// one owned field; `allocator.destroy` alone would leak it.
/// `choice` (the model's engine setting) outranks src/sdk/quant/gguf's claim on a GGUF.
pub fn preloadCpuState(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, gguf_ctx_size: u32, choice: GgufChoice) !CpuState {
    // GGUF first — mirrors `--model` routing in main.zig, where isGgufPath
    // is checked before any config.json read ("GGUF files bypass the MLX
    // dispatch entirely"). The embedded engine owns the real tokenizer +
    // chat template, so the CPU state is a stub, like the media path below.
    const mlx_gguf_path = mlxGgufPath(io, allocator, model_dir, choice);
    defer if (mlx_gguf_path) |p| allocator.free(p);
    if (mlx_gguf_path == null and model_discovery.isGgufModelPath(io, model_dir)) {
        return preloadGgufCpuState(allocator, io, model_dir, gguf_ctx_size, choice.engine);
    }

    // Media model (image/audio/video): the engine owns the real tokenizer +
    // forward path, so we hand the inference thread a minimal stub instead of
    // parsing a transformer-shaped config (which would fail on a flux2/
    // qwen3_tts/AudioVideo config.json). The gen load arm dispatches off the
    // stub's `model_type`.
    if (gen_mod.detectModality(io, allocator, model_dir)) |modality| {
        const stub = try gen_mod.buildStubCpuState(allocator, modality);
        return .{ .config = stub.config, .tok = stub.tok, .chat_config = stub.chat_config };
    }
    // A media-typed dir that FAILED its marker check must not fall through to
    // the text path below: it would glob whatever safetensors are present and
    // die on the first missing weight. Refuse by name instead (#144 flow).
    if (gen_mod.incompleteMediaDir(io, allocator, model_dir)) {
        return error.IncompleteMediaPack;
    }
    return preloadTextCpuState(allocator, io, model_dir);
}

fn preloadTextCpuState(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) !CpuState {
    const config = try allocator.create(ModelConfig);
    errdefer allocator.destroy(config);
    // An engine plugin's model is never a built-in plugin's to refuse.
    config.* = if (@import("../plugins/loader.zig").engineServes(model_dir)) try model_mod.parseConfigLegacy(io, allocator, model_dir) else try model_mod.parseConfig(io, allocator, model_dir);

    const tok = try allocator.create(Tokenizer);
    errdefer allocator.destroy(tok);
    tok.* = try tokenizer_mod.loadTokenizerAny(io, allocator, model_dir);
    errdefer tok.deinit();

    const cc = try allocator.create(ChatConfig);
    errdefer allocator.destroy(cc);
    cc.* = try chat_mod.loadChatConfig(io, allocator, model_dir);
    errdefer cc.deinit();

    config.applyTokenizer(tok, cc.eos_token);
    if (config.radio_vision) cc.video_placeholder = "<img>";
    cc.media_ids = config.mediaPlaceholderIds();

    return .{ .config = config, .tok = tok, .chat_config = cc };
}

/// The CPU state of the GGUF at `path` for an engine that takes the host's token ids (Splash), where llama.cpp's own
/// tokenizer leaves the host a stub: parsed from the model dir the file stands in for. `tower`: Splash loads a projector.
pub fn ggufTextCpuState(allocator: std.mem.Allocator, io: std.Io, path: []const u8, tower: bool) !CpuState {
    const dir_path = try splash_families.createPrivateDir(io, allocator);
    defer allocator.free(dir_path);
    defer splash_families.removeAssembly(io, dir_path);
    {
        var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
        defer dir.close(io);
        try mlx_gguf.writeSidecars(io, allocator, path, tower, dir);
    }
    return preloadTextCpuState(allocator, io, dir_path);
}

/// Frees the three CPU-state pointers. Does NOT free `s.gguf` — the
/// resolved .gguf path is borrowed by the LoadRequest until `done` and is
/// freed by ensureLoaded's own defer on both success and failure paths
/// (on success the three pointers transfer to the entry, so this function
/// is skipped, but the path must still be released).
pub fn freeCpuState(allocator: std.mem.Allocator, s: *CpuState) void {
    s.config.deinit(allocator);
    allocator.destroy(s.config);
    s.tok.deinit();
    allocator.destroy(s.tok);
    s.chat_config.deinit();
    allocator.destroy(s.chat_config);
}

/// GGUF cold-load preload: resolve the actual .gguf file and build the stub CPU state.
fn preloadGgufCpuState(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, ctx_size: u32, forced: ?gguf_meta.Engine) !CpuState {
    const gguf_path = model_discovery.resolveGgufFile(io, allocator, model_dir) catch |err| {
        model_discovery.logResolveGgufError(model_dir, err);
        return err;
    };
    errdefer allocator.free(gguf_path);

    const engine = forced orelse .llama;
    var state = try buildGgufStubCpuState(allocator, engine, ctx_size);
    state.gguf = .{ .path = gguf_path, .engine = engine };
    return state;
}

/// Stub CPU state for a GGUF: the engine owns the real tokenizer and template (llama.cpp's is adopted at load), so
/// only `model_type` (echoed in /v1/models) and the context matter. `ctx_size` is the one asked for (0 = the
/// engine's own); the engine's answer replaces it at load.
pub fn buildGgufStubCpuState(allocator: std.mem.Allocator, engine: gguf_meta.Engine, ctx_size: u32) !CpuState {
    const config = try allocator.create(ModelConfig);
    errdefer allocator.destroy(config);
    config.* = switch (engine) {
        .llama => ModelConfig{
            .model_type = "gguf",
            .weight_prefix = "model",
            .vocab_size = 0,
            .hidden_size = 0,
            .intermediate_size = 0,
            .num_hidden_layers = 0,
            .num_attention_heads = 0,
            .num_key_value_heads = 0,
            .head_dim = 0,
            .quant_bits = 0,
            .quant_group_size = 0,
            .max_position_embeddings = ctx_size,
            .is_encoder_only = false,
        },
    };

    const tok = try allocator.create(Tokenizer);
    errdefer allocator.destroy(tok);
    var byte_map: [256]u21 = undefined;
    for (0..256) |b| byte_map[b] = @intCast(b);
    tok.* = .{
        .vocab = std.StringHashMap(u32).init(allocator),
        .id_to_token = std.AutoHashMap(u32, []const u8).init(allocator),
        .merge_ranks = @TypeOf(tok.merge_ranks).init(allocator),
        .allocator = allocator,
        .special_tokens = std.StringHashMap(u32).init(allocator),
        .tok_type = .byte_level_bpe,
        .byte_to_unicode = byte_map,
        .unicode_to_byte = std.AutoHashMap(u21, u8).init(allocator),
        .bos_id = null,
        .eos_id = null,
        .string_slab = null,
    };
    errdefer tok.deinit();

    const cc = try allocator.create(ChatConfig);
    errdefer allocator.destroy(cc);
    cc.* = .{
        .chat_template = try allocator.dupe(u8, ""),
        .bos_token = null,
        .eos_token = null,
        .add_bos_token = false,
        .allocator = allocator,
    };

    return .{ .config = config, .tok = tok, .chat_config = cc };
}

test "buildGgufStubCpuState: the stub names its model_type and leaves unknown geometry zero" {
    const a = std.testing.allocator;
    var s = try buildGgufStubCpuState(a, .llama, 0);
    defer freeCpuState(a, &s);
    try std.testing.expectEqualStrings("gguf", s.config.model_type);
    try std.testing.expectEqual(@as(u32, 0), s.config.vocab_size);
    try std.testing.expectEqual(@as(u32, 0), s.config.hidden_size);
    try std.testing.expectEqual(@as(u32, 0), s.config.intermediate_size);
    try std.testing.expectEqual(@as(u32, 0), s.config.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 0), s.config.num_attention_heads);
    try std.testing.expectEqual(@as(u32, 0), s.config.num_key_value_heads);
    try std.testing.expectEqual(@as(u32, 0), s.config.head_dim);
    try std.testing.expectEqual(@as(u32, 0), s.config.quant_bits);
    try std.testing.expectEqual(@as(u32, 0), s.config.quant_group_size);
    try std.testing.expectEqual(@as(u32, 0), s.config.max_position_embeddings);
    try std.testing.expect(s.gguf == null); // the route is attached by preloadGgufCpuState
    try std.testing.expectEqual(@as(usize, 0), s.chat_config.chat_template.len);
}

test "ggufTextCpuState: the file's own tokenizer, template and config, and nothing left behind" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const env = @import("../../env.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "scratch");
    const bytes = try @import("../../testing/muse_gguf.zig").build(a, 1048576, &.{ "h", "i", "hi", "<|begin|>", "<|end|>" }, &.{ 1, 1, 1, 3, 3 });
    defer a.free(bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "m.gguf", .data = bytes });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const path = try std.fmt.allocPrint(a, "{s}/m.gguf", .{base});
    defer a.free(path);
    const scratch = try std.fmt.allocPrintSentinel(a, "{s}/scratch", .{base}, 0);
    defer a.free(scratch);
    var saved = env.override(.TMPDIR, scratch.ptr);
    defer saved.restore();

    var s = try ggufTextCpuState(a, io, path, false);
    defer freeCpuState(a, &s);
    try std.testing.expectEqual(@as(u32, 6656), s.config.hidden_size);
    try std.testing.expectEqual(@as(u32, 4), s.config.eosTokenSlice()[0]);
    const ids = try s.tok.encode(a, "hi<|end|>");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 2, 4 }, ids);
    try std.testing.expectEqualStrings("{{ messages[0].content }}", s.chat_config.chat_template);
    var left = try tmp.dir.openDir(io, "scratch", .{ .iterate = true });
    defer left.close(io);
    var it = left.iterate();
    try std.testing.expect(try it.next(io) == null);
}

test "ggufTextCpuState: a NemoChonk prompt opens with one BOS, and its image tokens are known only with a projector" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try @import("../../sdk/quant/gguf/arch/nemochonk.zig").testFile(a, 1_048_576);
    defer f.deinit();
    try @import("../../sdk/testing/gguf_file.zig").write(io, a, tmp.dir, "m.gguf", &f);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPathFile(io, "m.gguf", &buf)];
    for ([_]bool{ false, true }) |tower| {
        var s = try ggufTextCpuState(a, io, path, tower);
        defer freeCpuState(a, &s);
        try std.testing.expectEqualStrings("mistral_large5", s.config.model_type);
        try std.testing.expectEqual(tower, s.config.has_vision);
        try std.testing.expectEqual(@as(u32, 2), s.config.eosTokenSlice()[0]);
        const messages = [_]chat_mod.Message{.{ .role = "user", .content = "don't 12345" }};
        const ids = try chat_mod.formatChat(a, s.tok, &messages, s.chat_config, null, null, true, null, false);
        defer a.free(ids);
        try std.testing.expectEqualSlices(u32, &.{ 1, 3 }, ids[0..2]);
        try std.testing.expectEqual(@as(?usize, null), std.mem.indexOfScalarPos(u32, ids, 1, 1));
        try std.testing.expect(std.mem.indexOf(u32, ids, &.{ 1256, 1257, 1032, 1258, 1259 }) != null);
    }
}
