//! Chat template loading: include stubs, the model dir sniff, `loadChatConfig`, and `formatChat`.

const std = @import("std");
const tokenizer_mod = @import("../../sdk/tokenizer/tokenizer.zig");
const log = @import("../../sdk/util/log.zig");
const json_text = @import("../../sdk/util/json_text.zig");
const sdk_plugin = @import("../../sdk/plugin.zig");
const mlx_gguf = @import("../../sdk/quant/gguf/claim.zig");
const tokenizerDir = @import("../../sdk/tokenizer/load.zig").tokenizerDir;
const Tokenizer = tokenizer_mod.Tokenizer;
const testing = std.testing;

const ImageData = @import("types.zig").ImageData;
const VideoData = @import("types.zig").VideoData;
const Message = @import("types.zig").Message;
const ToolCall = @import("types.zig").ToolCall;
const ChatConfig = @import("types.zig").ChatConfig;
const renderChatTemplate = @import("render.zig").renderChatTemplate;
const templateRendersToolTurn = @import("render.zig").templateRendersToolTurn;
const qwenLateSystemTemplate = @import("render.zig").qwenLateSystemTemplate;
const template_mod = @import("template/template.zig");

/// `chat_template` (and its late-system adaptation, when the whitelist adapts it) parsed once for the
/// model's life — best-effort like the tool-turn probe: a source that fails keeps its per-render diagnostic.
/// Refresh-safe: trees parsed from an earlier source go first.
fn compileChatTemplates(allocator: std.mem.Allocator, chat_template: []const u8, config: *ChatConfig) void {
    if (config.compiled_template) |*t| t.deinit();
    config.compiled_template = null;
    if (config.compiled_adapted) |*t| t.deinit();
    config.compiled_adapted = null;
    var diag = template_mod.Diagnostic{};
    config.compiled_template = template_mod.Template.compile(allocator, chat_template, &diag) catch null;
    const adapted = qwenLateSystemTemplate(allocator, chat_template) catch null;
    defer if (adapted) |a| allocator.free(a);
    if (adapted) |a| {
        var d2 = template_mod.Diagnostic{};
        config.compiled_adapted = template_mod.Template.compile(allocator, a, &d2) catch null;
    }
}

/// An engine that ships its own template (a GGUF's embedded one) replaces the loaded source, and the trees with it:
/// a render must never read the tree of a template the model no longer has.
pub fn adoptChatTemplate(config: *ChatConfig, tmpl: []const u8) !void {
    const dup = try config.allocator.dupe(u8, tmpl);
    config.allocator.free(config.chat_template);
    config.chat_template = dup;
    compileChatTemplates(config.allocator, config.chat_template, config);
}

/// `<model_dir>/config.json` (or Mistral's `params.json`) model_type (caller frees), or null. Any read/parse
/// failure is null — this only ARMS a family template, never blocks a load.
fn dirModelType(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) ?[]u8 {
    // A `--mlx-gguf` file's config is rebuilt from its metadata, never on disk.
    const content = (mlx_gguf.sidecar(io, allocator, model_dir, .config) catch return null) orelse blk: {
        const cfg_path = std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir}) catch return null;
        defer allocator.free(cfg_path);
        const file = std.Io.Dir.openFileAbsolute(io, cfg_path, .{}) catch open_params: {
            const p_path = std.fmt.allocPrint(allocator, "{s}/params.json", .{model_dir}) catch return null;
            defer allocator.free(p_path);
            break :open_params std.Io.Dir.openFileAbsolute(io, p_path, .{}) catch return null;
        };
        defer file.close(io);
        var buf: [4096]u8 = undefined;
        var rs = file.reader(io, &buf);
        break :blk rs.interface.allocRemaining(allocator, .limited(1 << 22)) catch return null;
    };
    defer allocator.free(content);
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const val = json_text.parseValue(arena.allocator(), content) catch return null;
    if (val != .object) return null;
    const root = val.object;
    var mt = sdk_plugin.modelTypeFromObject(root);
    if (std.mem.eql(u8, mt, "pixtral")) {
        if (root.get("text_config")) |tc| if (tc == .object) {
            if (tc.object.get("model_type")) |tmt| if (tmt == .string and std.mem.eql(u8, tmt.string, "mistral_large5")) {
                mt = tmt.string;
            };
        };
    }
    return if (mt.len > 0) allocator.dupe(u8, mt) catch null else null;
}

/// Mistral Tekken v15 chat prompt template for raw consolidated checkpoints (`params.json` + `tekken.json`,
/// no `tokenizer_config.json` / `chat_template.jinja`).
/// mistral-common allows a late system turn only after a user or system one; elsewhere the note is a user turn, so it
/// keeps its place and the prompt before it stays reusable.
pub const MISTRAL_V15_CHAT_TEMPLATE =
    "{{ bos_token }}" ++
    "{%- if messages and messages[0]['role'] == 'system' -%}" ++
    "[SYSTEM_PROMPT]" ++
    "{%- if messages[0]['content'] is string -%}{{ messages[0]['content'] }}" ++
    "{%- elif messages[0]['content'] is not none -%}" ++
    "{%- for part in messages[0]['content'] -%}{%- if part['type'] == 'text' -%}{{ part['text'] }}{%- endif -%}{%- endfor -%}" ++
    "{%- endif -%}" ++
    "[/SYSTEM_PROMPT]" ++
    "{%- set loop_messages = messages[1:] -%}" ++
    "{%- else -%}" ++
    "{%- set loop_messages = messages -%}" ++
    "{%- endif -%}" ++
    "{%- if tools -%}" ++
    "[AVAILABLE_TOOLS]{{ tools | tojson }}[/AVAILABLE_TOOLS]" ++
    "{%- endif -%}" ++
    "{%- if enable_thinking and reasoning_effort and reasoning_effort != 'none' -%}" ++
    "[MODEL_SETTINGS]{\"reasoning_effort\": \"{{ reasoning_effort }}\"}[/MODEL_SETTINGS]" ++
    "{%- endif -%}" ++
    "{%- for message in loop_messages -%}" ++
    "{%- if message['role'] in ['user', 'system'] -%}" ++
    "{%- set system_turn = message['role'] == 'system' and (loop.first or loop.previtem['role'] in ['user', 'system']) -%}" ++
    "{{ '[SYSTEM_PROMPT]' if system_turn else '[INST]' }}" ++
    "{%- if message['content'] is string -%}{{ message['content'] }}" ++
    "{%- elif message['content'] is not none -%}" ++
    "{%- for part in message['content'] -%}" ++
    "{%- if part['type'] == 'image' or part['type'] == 'image_url' -%}[IMG]" ++
    "{%- elif part['type'] == 'text' -%}{{ part['text'] }}" ++
    "{%- endif -%}" ++
    "{%- endfor -%}" ++
    "{%- endif -%}" ++
    "{{ '[/SYSTEM_PROMPT]' if system_turn else '[/INST]' }}" ++
    "{%- elif message['role'] == 'assistant' -%}" ++
    "{%- if message.get('reasoning_content') -%}[THINK]{{ message['reasoning_content'] }}[/THINK]{%- endif -%}" ++
    "{%- if message.get('content') -%}{{ message['content'] }}{%- endif -%}" ++
    "{%- if message.get('tool_calls') -%}" ++
    "{%- for tc in message['tool_calls'] -%}" ++
    "[TOOL_CALLS]{{ tc['function']['name'] }}[ARGS]" ++
    "{%- if tc['function']['arguments'] is string -%}{{ tc['function']['arguments'] }}{%- else -%}{{ tc['function']['arguments'] | tojson }}{%- endif -%}" ++
    "{%- endfor -%}" ++
    "{%- endif -%}" ++
    "{{ eos_token }}" ++
    "{%- elif message['role'] == 'tool' -%}" ++
    "[TOOL_RESULTS]" ++
    "{%- if message['content'] is string -%}{{ message['content'] }}" ++
    "{%- elif message['content'] is not none -%}" ++
    "{%- for part in message['content'] -%}" ++
    "{%- if part['type'] == 'image' or part['type'] == 'image_url' -%}[IMG]" ++
    "{%- elif part['type'] == 'text' -%}{{ part['text'] }}" ++
    "{%- endif -%}" ++
    "{%- endfor -%}" ++
    "{%- endif -%}" ++
    "[/TOOL_RESULTS]" ++
    "{%- endif -%}" ++
    "{%- endfor -%}";

/// Mistral 5 / NemoChonk, as Mistral's release names it or as mlx-lm's layout does.
fn isMistral5(model_type: []const u8) bool {
    return std.mem.eql(u8, model_type, "mistral_large5") or std.mem.eql(u8, model_type, "nemochonk");
}

/// Our pinned template for a family whose packs can ship none (discovery reads it to mark them chat-capable):
/// pipenetwork's REAP DSV4 builds, oMLX's Qwen4 packs, and raw Mistral 5 consolidated checkpoints carry no
/// Jinja chat template, and the generic fallback renders wrong-family markers.
pub fn familyFallbackTemplate(model_type: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, model_type, "deepseek_v4")) return @embedFile("../../fixtures/dsv4_chat_template.jinja");
    if (isMistral5(model_type)) return MISTRAL_V15_CHAT_TEMPLATE;
    for ([_][]const u8{ "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text" }) |t| {
        if (std.mem.eql(u8, model_type, t)) return @embedFile("../../fixtures/qwen4_chat_template.jinja");
    }
    return null;
}

/// Is this `chat_template` entry just an `{% include %}` POINTER at the
/// sidecar file? transformers >= 5 saves the real template to
/// `chat_template.jinja` and writes that one-liner into tokenizer_config.json
/// (mlx-community's Laguna-S-2.1-oQ4e-fast / -oQ5e, issue #169). jinja.cpp has
/// no `include` statement, so rendering the pointer fails and drops SILENTLY to
/// the generic format — the model then answers in another family's markers.
/// The file it names is always the sidecar the caller already falls back to.
fn isIncludeStub(template: []const u8) bool {
    const t = std.mem.trim(u8, template, " \t\r\n");
    if (!std.mem.startsWith(u8, t, "{%") or !std.mem.endsWith(u8, t, "%}")) return false;
    const body = std.mem.trim(u8, t[2 .. t.len - 2], " \t\r\n-");
    if (!std.mem.startsWith(u8, body, "include")) return false;
    // Exactly one statement: a second `{%` would make it a real template.
    return std.mem.indexOf(u8, t[2..], "{%") == null;
}

/// The `chat_template` entry of tokenizer_config.json, as a string.
///
/// HF allows TWO shapes and we only handled one: a bare string, or a LIST of
/// `{name, template}` objects (Mistral-7B-Instruct-v0.3 ships `default` +
/// `tool_use`). Reading the list as `v.string` is not a graceful failure — it
/// is a Zig union panic that kills the process at LOAD, so the checkpoint
/// could not be served at all (live: `access of union field
/// 'string' while field 'array' is active`).
///
/// Selection follows transformers: the entry named "default", which is what
/// `apply_chat_template` uses unless the caller names another. Falls back to
/// the first entry when nothing is named "default", and returns null for any
/// other shape so the caller drops to its chat_template.jinja / family
/// fallback instead of panicking.
fn chatTemplateFromValue(v: ?std.json.Value) ?[]const u8 {
    const val = v orelse return null;
    switch (val) {
        .string => |s| return if (isIncludeStub(s)) null else s,
        .array => |arr| {
            var first: ?[]const u8 = null;
            for (arr.items) |entry| {
                if (entry != .object) continue;
                const tpl = entry.object.get("template") orelse continue;
                if (tpl != .string) continue;
                if (first == null) first = tpl.string;
                const name = entry.object.get("name") orelse continue;
                if (name == .string and std.mem.eql(u8, name.string, "default")) return tpl.string;
            }
            return first;
        },
        else => return null,
    }
}

/// `name` in the tokenizer's dir, else beside the weights: a release can keep `tokenizer.json` in
/// `tokenizer-compat/` and its config and template at the root. Caller frees.
fn sidecarPath(io: std.Io, allocator: std.mem.Allocator, tok_dir: []const u8, model_dir: []const u8, name: []const u8) ![]u8 {
    const own = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ tok_dir, name });
    if (std.Io.Dir.accessAbsolute(io, own, .{})) |_| return own else |_| {}
    allocator.free(own);
    return std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, name });
}

/// Load chat template configuration from tokenizer_config.json (or embedded family fallback when absent,
/// e.g. raw Mistral consolidated checkpoints with `params.json` + `tekken.json`).
pub fn loadChatConfig(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !ChatConfig {
    return loadChatConfigWithPreparation(io, allocator, model_dir, true);
}

/// The same template selection for discovery, without compiling or executing it.
pub fn loadChatConfigForMetadata(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !ChatConfig {
    return loadChatConfigWithPreparation(io, allocator, model_dir, false);
}

fn loadChatConfigWithPreparation(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, prepare: bool) !ChatConfig {
    const tok_dir = try tokenizerDir(io, allocator, model_dir);
    defer allocator.free(tok_dir);
    const maybe_content: ?[]u8 = (try mlx_gguf.sidecar(io, allocator, model_dir, .tokenizer_config)) orelse blk: {
        const path = try sidecarPath(io, allocator, tok_dir, model_dir, "tokenizer_config.json");
        defer allocator.free(path);

        const file = std.Io.Dir.openFileAbsolute(io, path, .{}) catch |err| switch (err) {
            error.FileNotFound => break :blk null,
            else => return err,
        };
        defer file.close(io);

        var read_buf: [4096]u8 = undefined;
        var reader_state = file.reader(io, &read_buf);
        break :blk try reader_state.interface.allocRemaining(allocator, .limited(10 * 1024 * 1024));
    };
    if (maybe_content == null) {
        const model_type = dirModelType(io, allocator, model_dir);
        defer if (model_type) |t| allocator.free(t);
        const mt = model_type orelse return error.FileNotFound;
        const tmpl = familyFallbackTemplate(mt) orelse return error.FileNotFound;
        const chat_template = try allocator.dupe(u8, tmpl);
        errdefer allocator.free(chat_template);
        const is_mistral = isMistral5(mt);
        const bos_token: ?[]const u8 = if (is_mistral) try allocator.dupe(u8, "<s>") else null;
        errdefer if (bos_token) |b| allocator.free(b);
        const eos_token: ?[]const u8 = if (is_mistral) try allocator.dupe(u8, "</s>") else null;
        errdefer if (eos_token) |e| allocator.free(e);
        const renders_tool_turn: ?bool = if (prepare) templateRendersToolTurn(allocator, chat_template) catch null else null;
        var config: ChatConfig = .{
            .chat_template = chat_template,
            .bos_token = bos_token,
            .eos_token = eos_token,
            .add_bos_token = false,
            .allocator = allocator,
            .renders_tool_turn = renders_tool_turn,
        };
        if (prepare) compileChatTemplates(allocator, chat_template, &config);
        return config;
    }
    const content = maybe_content.?;
    defer allocator.free(content);

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, content, .{});
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidTokenizerConfig;
    const root = parsed.value.object;

    // DeepSeek's V4.1 template merges dicts with `**` (jinja.cpp cannot parse it)
    // and the repack's departs from encoding.py; ours is pinned to the encoder.
    const model_type = dirModelType(io, allocator, model_dir);
    defer if (model_type) |t| allocator.free(t);
    const mt = model_type orelse "";
    const dsv41 = std.mem.eql(u8, mt, "deepseek_v41");
    if (dsv41) log.info("chat: deepseek_v41 — using the embedded V4.1 transcription\n", .{});
    // Nemotron Transcribe's own template repeats a list (`["<|audio|>"] * n`), which jinja.cpp cannot run; a failed render
    // drops to the generic format, which carries no audio placeholder.
    const nemo_speech = std.mem.eql(u8, mt, "nemo_speechlm") or std.mem.eql(u8, mt, "nemotron_transcribe");
    const chat_template: []const u8 = if (dsv41)
        try allocator.dupe(u8, @embedFile("../../fixtures/dsv41_chat_template.jinja"))
    else if (nemo_speech)
        try allocator.dupe(u8, @embedFile("../../fixtures/nemo_speechlm_chat_template.jinja"))
    else if (chatTemplateFromValue(root.get("chat_template"))) |t|
        try allocator.dupe(u8, t)
    else blk: {
        // Fall back to chat_template.jinja file (e.g. Qwen3.5 models)
        const jinja_path = try sidecarPath(io, allocator, tok_dir, model_dir, "chat_template.jinja");
        defer allocator.free(jinja_path);
        if (std.Io.Dir.openFileAbsolute(io, jinja_path, .{})) |f| {
            defer f.close(io);
            var jinja_buf: [4096]u8 = undefined;
            var jinja_reader = f.reader(io, &jinja_buf);
            break :blk try jinja_reader.interface.allocRemaining(allocator, .limited(1 * 1024 * 1024));
        } else |_| {
            if (familyFallbackTemplate(mt)) |t| {
                log.info("chat: {s} checkpoint ships no chat_template — using our pinned template\n", .{mt});
                break :blk try allocator.dupe(u8, t);
            }
            break :blk try allocator.dupe(u8, "");
        }
    };

    const bos_token: ?[]const u8 = if (root.get("bos_token")) |v|
        (if (v == .string) try allocator.dupe(u8, v.string) else null)
    else
        null;

    const eos_token: ?[]const u8 = if (root.get("eos_token")) |v|
        (if (v == .string) try allocator.dupe(u8, v.string) else null)
    else
        null;

    const add_bos_token = if (root.get("add_bos_token")) |v|
        (if (v == .bool) v.bool else false)
    else
        false;

    const renders_tool_turn: ?bool = if (prepare) templateRendersToolTurn(allocator, chat_template) catch null else null;
    var config: ChatConfig = .{
        .chat_template = chat_template,
        .bos_token = bos_token,
        .eos_token = eos_token,
        .add_bos_token = add_bos_token,
        .allocator = allocator,
        .renders_tool_turn = renders_tool_turn,
        .image_placeholder = if (dsv41) "<\xef\xbd\x9cdeepseek_image\xef\xbd\x9c>" else null,
    };
    if (prepare) compileChatTemplates(allocator, chat_template, &config);
    return config;
}

/// Format chat messages into token IDs using the model's Jinja chat template.
/// `effort` is the client's raw `reasoning_effort` string (see
/// `serializeExtraContext`) — null when the request didn't send one.
pub fn formatChat(
    allocator: std.mem.Allocator,
    tok: *const Tokenizer,
    messages: []const Message,
    chat_config: *const ChatConfig,
    tools_json: ?[]const u8,
    tool_choice_instruction: ?[]const u8,
    enable_thinking: bool,
    effort: ?[]const u8,
    /// Extend the trailing assistant message instead of answering after it.
    continue_final: bool,
) ![]u32 {
    const rendered = try renderMarkedChat(allocator, tok, messages, chat_config, tools_json, tool_choice_instruction, enable_thinking, effort, continue_final);
    defer allocator.free(rendered);
    var out: Tokenizer.Encoded = .{};
    defer out.deinit(allocator);
    try encodeRenderedChat(allocator, tok, chat_config, rendered, &out);
    return out.ids.toOwnedSlice(allocator);
}

/// `formatChat`'s text, its untrusted control tokens marked for `encodeRenderedChat`.
pub fn renderMarkedChat(
    allocator: std.mem.Allocator,
    tok: *const Tokenizer,
    messages: []const Message,
    chat_config: *const ChatConfig,
    tools_json: ?[]const u8,
    tool_choice_instruction: ?[]const u8,
    enable_thinking: bool,
    effort: ?[]const u8,
    continue_final: bool,
) ![]const u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const marked = try markUntrustedContent(arena.allocator(), tok, messages, chat_config);
    return renderChatTemplate(allocator, marked, chat_config, tools_json, tool_choice_instruction, enable_thinking, effort, continue_final);
}

/// The ids of a rendered chat. `out` is empty or what `TokenizeCache.start` found for `rendered`.
pub fn encodeRenderedChat(allocator: std.mem.Allocator, tok: *const Tokenizer, chat_config: *const ChatConfig, rendered: []const u8, out: *Tokenizer.Encoded) !void {
    const whole = out.ids.items.len == 0;
    try tok.extendMarked(allocator, rendered, out);
    // A template that writes `{{ bos_token }}` itself already opens with it (Gemma 3): one BOS, as mlx-lm and HF give.
    if (whole and chat_config.add_bos_token) if (tok.bos_id) |bos| if (out.ids.items.len == 0 or out.ids.items[0] != bos) {
        try out.ids.insert(allocator, 0, bos);
        for (out.borders.items) |*b| b.ids += 1;
    };
    log.debug("  prompt: {d} chars -> {d} tokens\n", .{ rendered.len, out.ids.items.len });
}

/// A control token inside a user, system or tool turn is TEXT, never a turn marker (transformers'
/// `sanitize_control_tokens`). An assistant turn's `content` keeps its specials (the server writes think tags
/// there itself, the Responses history), all but a media placeholder: only an attached item renders one, so in
/// any turn's text it is text. Its reasoning, tool arguments and tool call names sit inside tags the TEMPLATE
/// writes, so a control token spelled there is quoted text too.
fn markUntrustedContent(arena: std.mem.Allocator, tok: *const Tokenizer, messages: []const Message, chat_config: *const ChatConfig) ![]const Message {
    const media: Tokenizer.Marks = .{ .ids = &chat_config.media_ids };
    const untrusted: Tokenizer.Marks = .{ .template = chat_config.chat_template, .ids = &chat_config.media_ids };
    var out: ?[]Message = null;
    for (messages, 0..) |m, i| {
        const content = try tok.markControlTokens(arena, m.content, if (std.mem.eql(u8, m.role, "assistant")) media else untrusted);
        const reasoning = if (m.reasoning_content) |r| try tok.markControlTokens(arena, r, untrusted) else null;
        var calls: ?[]ToolCall = null;
        for (m.tool_calls orelse &.{}, 0..) |tc, j| {
            const args = try markToolArguments(arena, tok, tc.arguments, untrusted);
            const name = try tok.markControlTokens(arena, tc.name, untrusted);
            if (args == null and name == null) continue;
            if (calls == null) calls = try arena.dupe(ToolCall, m.tool_calls.?);
            if (args) |x| calls.?[j].arguments = x;
            if (name) |x| calls.?[j].name = x;
        }
        if (content == null and reasoning == null and calls == null) continue;
        if (out == null) out = try arena.dupe(Message, messages);
        if (content) |c| out.?[i].content = c;
        if (reasoning) |r| out.?[i].reasoning_content = r;
        if (calls) |c| out.?[i].tool_calls = c;
    }
    return out orelse messages;
}

/// `markControlTokens` for tool-call arguments. Arguments that are a JSON object reach the template as one, and the
/// template prints the decoded keys and values, so a scan of the JSON text misses a spelling an escape writes
/// (`\u003c`, `\/`, or the `\"` a quote in a spelling needs): each string is marked after decoding instead, and only a
/// string that marking changed is written back, escaped; every other byte stays as it was. Null when nothing changes.
fn markToolArguments(arena: std.mem.Allocator, tok: *const Tokenizer, args: []const u8, marks: Tokenizer.Marks) !?[]const u8 {
    if (std.mem.indexOfScalar(u8, args, '\\') == null) return try tok.markControlTokens(arena, args, marks);
    // `serialize` embeds the arguments as an object exactly when this parses to one; otherwise they stay a string.
    const parsed = std.json.parseFromSlice(std.json.Value, arena, args, .{}) catch return try tok.markControlTokens(arena, args, marks);
    defer parsed.deinit();
    if (parsed.value != .object) return try tok.markControlTokens(arena, args, marks);
    var out = std.ArrayList(u8).empty;
    var copied: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfScalarPos(u8, args, pos, '"')) |start| {
        var end = start + 1;
        while (args[end] != '"') end += if (args[end] == '\\') 2 else 1;
        end += 1;
        pos = end;
        const value = try std.json.parseFromSliceLeaky([]const u8, arena, args[start..end], .{});
        const marked = try tok.markControlTokens(arena, value, marks) orelse continue;
        try out.appendSlice(arena, args[copied..start]);
        try json_text.appendJsonString(arena, &out, marked);
        copied = end;
    }
    if (copied == 0) return null;
    try out.appendSlice(arena, args[copied..]);
    return out.items;
}

fn radioTestTokenizer(allocator: std.mem.Allocator) !Tokenizer {
    var tok = Tokenizer.initEmptyForTests(allocator, .byte_level_bpe);
    errdefer tok.deinit();
    for (tok.byte_to_unicode, 0..) |cp, byte| {
        var buf: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(cp, &buf);
        const text = try allocator.dupe(u8, buf[0..n]);
        try tok.vocab.put(text, @intCast(byte));
        try tok.id_to_token.put(@intCast(byte), text);
        try tok.unicode_to_byte.put(cp, @intCast(byte));
    }
    for ([_][]const u8{ "<image>", "<img>", "</img>" }, 1000..) |name, id| {
        const text = try allocator.dupe(u8, name);
        try tok.special_tokens.put(text, @intCast(id));
        try tok.id_to_token.put(@intCast(id), text);
    }
    return tok;
}

// ── tests ──

test "chat_template accepts HF's list-of-named-templates shape" {
    // Mistral-7B-Instruct-v0.3 ships a LIST (`default` + `tool_use`). Reading
    // it as `.string` panicked the process at load, so the checkpoint could
    // not be served at all.
    const a = std.testing.allocator;

    {   // the shape that panicked: pick the entry named "default"
        const json =
            \\{"chat_template":[{"name":"tool_use","template":"TOOLS"},
            \\{"name":"default","template":"PLAIN"}]}
        ;
        var p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer p.deinit();
        try std.testing.expectEqualStrings("PLAIN", chatTemplateFromValue(p.value.object.get("chat_template")).?);
    }
    {   // no "default" named: fall back to the first usable entry
        const json =
            \\{"chat_template":[{"name":"tool_use","template":"TOOLS"}]}
        ;
        var p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer p.deinit();
        try std.testing.expectEqualStrings("TOOLS", chatTemplateFromValue(p.value.object.get("chat_template")).?);
    }
    {   // the ordinary string shape is untouched
        const json =
            \\{"chat_template":"BARE"}
        ;
        var p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer p.deinit();
        try std.testing.expectEqualStrings("BARE", chatTemplateFromValue(p.value.object.get("chat_template")).?);
    }
    {   // junk shapes return null so the caller uses its jinja/family fallback
        const json =
            \\{"chat_template":[{"name":"x"},{"nope":1}]}
        ;
        var p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer p.deinit();
        try std.testing.expect(chatTemplateFromValue(p.value.object.get("chat_template")) == null);
    }
    try std.testing.expect(chatTemplateFromValue(null) == null);

    {   // transformers >= 5 saves the template to chat_template.jinja and leaves
        // an `{% include %}` POINTER in tokenizer_config.json (mlx-community
        // Laguna-S-2.1-oQ4e-fast, issue #169). jinja.cpp has no `include`, so
        // taking the pointer literally fails the render and SILENTLY drops to
        // the generic fallback — wrong-family markers the model then echoes.
        // Read it as "no inline template" so the sidecar file is used.
        const json =
            \\{"chat_template":"{% include 'chat_template.jinja' %}"}
        ;
        var p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer p.deinit();
        try std.testing.expect(chatTemplateFromValue(p.value.object.get("chat_template")) == null);
    }
    {   // whitespace/dash variants are the same pointer
        const json =
            \\{"chat_template":"\n  {%- include \"chat_template.jinja\" -%}\n"}
        ;
        var p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer p.deinit();
        try std.testing.expect(chatTemplateFromValue(p.value.object.get("chat_template")) == null);
    }
    {   // a real template that merely CONTAINS the word include is untouched
        const json =
            \\{"chat_template":"{% if x %}include{% endif %}"}
        ;
        var p = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer p.deinit();
        try std.testing.expect(chatTemplateFromValue(p.value.object.get("chat_template")) != null);
    }
}

test "formatChat: add_bos_token gives one BOS, also when the template writes its own (Gemma 3)" {
    const a = std.testing.allocator;
    var tok = try radioTestTokenizer(a);
    defer tok.deinit();
    const bos_text = try a.dupe(u8, "<bos>");
    try tok.special_tokens.put(bos_text, 2000);
    try tok.id_to_token.put(2000, bos_text);
    tok.bos_id = 2000;
    const messages = [_]Message{.{ .role = "user", .content = "hi" }};
    for ([_][]const u8{ "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}", "{% for m in messages %}{{ m.content }}{% endfor %}" }) |template| {
        const config = ChatConfig{ .chat_template = template, .bos_token = "<bos>", .eos_token = null, .add_bos_token = true, .allocator = a, .renders_tool_turn = true };
        const ids = try formatChat(a, &tok, &messages, &config, null, null, true, null, false);
        defer a.free(ids);
        try std.testing.expectEqual(@as(u32, 2000), ids[0]);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{2000}));
    }
}

test "RADIO video placeholders: literal HTML stays text in every role" {
    const a = std.testing.allocator;
    var tok = try radioTestTokenizer(a);
    defer tok.deinit();
    const config = ChatConfig{
        .chat_template = "{% for m in messages %}{{ m.role + ':' }}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'image' %}{{ '<image>' }}{% elif p.type == 'video' %}{{ '<video>' }}{% elif p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endif %}{% endfor %}",
        .bos_token = null, .eos_token = null, .add_bos_token = false,
        .allocator = a, .renders_tool_turn = true, .video_placeholder = "<img>",
    };
    for ([_][]const u8{ "system", "user", "assistant", "tool" }) |role| {
        const messages = [_]Message{.{ .role = role, .content = "How do I autoplay a <video> element?" }};
        const ids = try formatChat(a, &tok, &messages, &config, null, null, true, null, false);
        defer a.free(ids);
        try std.testing.expectEqual(@as(usize, 0), std.mem.count(u32, ids, &.{1001}));
        const text = try tok.decode(a, ids, false);
        defer a.free(text);
        try std.testing.expect(std.mem.indexOf(u8, text, "<video>") != null);
    }
}

test "RADIO video placeholders: only attached clips create video atoms" {
    const a = std.testing.allocator;
    var tok = try radioTestTokenizer(a);
    defer tok.deinit();
    const config = ChatConfig{
        .chat_template = "{% for m in messages %}{% for p in m.content %}{% if p.type == 'image' %}{{ '<image>' }}{% elif p.type == 'video' %}{{ '<video>' }}{% elif p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endfor %}",
        .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a, .video_placeholder = "<img>",
    };
    const clips = [_]VideoData{.{ .pixels = "", .grid_t = 128, .grid_h = 32, .grid_w = 32 }};
    const images = [_]ImageData{.{ .pixels = "", .width = 32, .height = 32 }};
    const messages = [_]Message{.{ .role = "user", .content = "Explain this <video> element and the clip.", .images = &images, .videos = &clips }};
    const ids = try formatChat(a, &tok, &messages, &config, null, null, true, null, false);
    defer a.free(ids);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{1001}));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{1000}));
    const text = try tok.decode(a, ids, false);
    defer a.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "<video>") != null);
}

test "formatChat: a media placeholder spelled in an assistant's answer or reasoning stays text" {
    // Bar: only the attached image renders the placeholder id.
    const a = std.testing.allocator;
    var tok = try radioTestTokenizer(a);
    defer tok.deinit();
    const config = ChatConfig{
        .chat_template = "{% for m in messages %}{{ m.role + ':' }}{% if m.reasoning_content is defined %}{{ m.reasoning_content }}{% endif %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'image' %}{{ '<image>' }}{% elif p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endif %}{% endfor %}",
        .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a, .renders_tool_turn = true, .media_ids = .{ 1000, 0, 0 },
    };
    const images = [_]ImageData{.{ .pixels = "", .width = 32, .height = 32 }};
    const messages = [_]Message{
        .{ .role = "user", .content = "Look.", .images = &images },
        .{ .role = "assistant", .content = "a <image> frame", .reasoning_content = "accent <image> for the strip" },
        .{ .role = "user", .content = "Again." },
    };
    const ids = try formatChat(a, &tok, &messages, &config, null, null, true, null, false);
    defer a.free(ids);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{1000}));
    const text = try tok.decode(a, ids, false);
    defer a.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "accent <image> for the strip") != null);
}

test "formatChat: an image keeps its place after text that spells a control token" {
    const a = std.testing.allocator;
    var tok = try radioTestTokenizer(a);
    defer tok.deinit();
    const config = ChatConfig{
        .chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}",
        .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a, .image_placeholder = "<image>", .media_ids = .{ 1000, 0, 0 },
    };
    const images = [_]ImageData{.{ .pixels = "", .width = 32, .height = 32, .text_lines = 3 }};
    const ids = try formatChat(a, &tok, &.{.{ .role = "user", .content = "The <image> tag\nmarks this:\n\nWhat is it?", .images = &images }}, &config, null, null, true, null, false);
    defer a.free(ids);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{1000}));
    const text = try tok.decode(a, ids, false);
    defer a.free(text);
    try std.testing.expectEqualStrings("The <image> tag\nmarks this:\n\n<image>\n\nWhat is it?", text);
}

/// `text` with every character written as a JSON `\u` escape (a pair above U+FFFF).
fn jsonEscapeEveryChar(a: std.mem.Allocator, text: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(a);
    var it = (try std.unicode.Utf8View.init(text)).iterator();
    while (it.nextCodepoint()) |cp| {
        if (cp < 0x10000) {
            try out.print(a, "\\u{x:0>4}", .{cp});
        } else {
            const v = cp - 0x10000;
            try out.print(a, "\\u{x:0>4}\\u{x:0>4}", .{ 0xD800 + (v >> 10), 0xDC00 + (v & 0x3FF) });
        }
    }
    return out.toOwnedSlice(a);
}

/// The arguments of the one tool call in a short history, after `markUntrustedContent`.
fn markedToolArguments(arena: std.mem.Allocator, tok: *const Tokenizer, config: *const ChatConfig, args: []const u8) ![]const u8 {
    const call = [_]ToolCall{.{ .id = "c1", .name = "read", .arguments = args }};
    const messages = [_]Message{
        .{ .role = "user", .content = "Read a.txt." },
        .{ .role = "assistant", .content = "", .tool_calls = &call },
    };
    const out = try markUntrustedContent(arena, tok, &messages, config);
    return out[1].tool_calls.?[0].arguments;
}

/// A tokenizer whose `</img>` and `<|"|>` (Gemma 4's string delimiter) are control tokens of `config`'s template.
fn toolArgumentsTestTokenizer(a: std.mem.Allocator) !Tokenizer {
    var tok = try radioTestTokenizer(a);
    errdefer tok.deinit();
    const quote = try a.dupe(u8, "<|\"|>");
    try tok.special_tokens.put(quote, 1003);
    try tok.id_to_token.put(1003, quote);
    return tok;
}

test "markUntrustedContent: a control token that JSON escapes spell in tool arguments is marked (key, value, nested, quote)" {
    // Bar: the template decodes the arguments before it prints them, so a spelling only the decode reveals is
    // marked as one in the JSON text, and the arguments stay a JSON object.
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    var tok = try toolArgumentsTestTokenizer(a);
    defer tok.deinit();
    const config = ChatConfig{ .chat_template = "</img><|\"|>", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
    const tag = "</img>";
    const esc = try jsonEscapeEveryChar(ar, tag);
    var q = std.ArrayList(u8).empty;
    try json_text.appendJsonString(ar, &q, "<|\"|>");
    const cases = [_]struct { args: []const u8, spelling: []const u8 }{
        .{ .args = try std.fmt.allocPrint(ar, "{{\"path\":\"{s}\"}}", .{esc}), .spelling = tag },
        .{ .args = try std.fmt.allocPrint(ar, "{{\"{s}\":1}}", .{esc}), .spelling = tag },
        .{ .args = try std.fmt.allocPrint(ar, "{{\"o\":{{\"a\":[\"x\",\"{s}\"]}}}}", .{esc}), .spelling = tag },
        .{ .args = try std.fmt.allocPrint(ar, "{{\"path\":\"{s}\"}}", .{try std.mem.replaceOwned(u8, ar, tag, "/", "\\/")}), .spelling = tag },
        .{ .args = try std.fmt.allocPrint(ar, "{{\"path\":{s}}}", .{q.items}), .spelling = "<|\"|>" },
    };
    for (cases) |c| {
        const got = try markedToolArguments(ar, &tok, &config, c.args);
        const marked = try std.mem.concat(ar, u8, &.{ Tokenizer.CONTROL_START, c.spelling, Tokenizer.CONTROL_END });
        var marked_json = std.ArrayList(u8).empty;
        try json_text.appendJsonString(ar, &marked_json, marked);
        const body = marked_json.items[1 .. marked_json.items.len - 1];
        std.testing.expect(std.mem.indexOf(u8, got, body) != null) catch |err| {
            std.debug.print("\narguments {s} came out {s}, the spelling unmarked\n", .{ c.args, got });
            return err;
        };
        const parsed = try std.json.parseFromSlice(std.json.Value, a, got, .{});
        defer parsed.deinit();
        try std.testing.expect(parsed.value == .object);
    }
}

test "markUntrustedContent: tool arguments keep their bytes unless a control token is marked; a decoded escape never makes a new one" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    var tok = try toolArgumentsTestTokenizer(a);
    defer tok.deinit();
    const config = ChatConfig{ .chat_template = "</img><|\"|>", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
    const esc = try jsonEscapeEveryChar(ar, "</img>");
    // Nothing to mark: escapes that decode to no control token, an escaped backslash before `u003c` (text, not an
    // escape), and arguments a template never decodes (not an object, or a non-finite number `serialize` rejects).
    for ([_][]const u8{
        "{\"path\":\"\\u00e9 \\/x \\\"q\\\" \\n\"}",
        "{\"path\":\"\\u005cu003c/img>\"}",
        "{\"path\":\"\\\\u003c/img>\"}",
        try std.fmt.allocPrint(ar, "[\"{s}\"]", .{esc}),
        try std.fmt.allocPrint(ar, "{{\"n\":Infinity,\"path\":\"{s}\"}}", .{esc}),
    }) |args| {
        const got = try markedToolArguments(ar, &tok, &config, args);
        std.testing.expectEqualStrings(args, got) catch |err| {
            std.debug.print("\narguments {s} were rewritten\n", .{args});
            return err;
        };
    }
    // Marked next to escapes: each string still decodes to what it said, with only the spelling marked.
    for ([_]struct { args: []const u8, value: []const u8 }{
        .{ .args = "{\"path\":\"\\u005cu003c/img> </img>\"}", .value = "\\u003c/img> " ++ Tokenizer.CONTROL_START ++ "</img>" ++ Tokenizer.CONTROL_END },
        .{ .args = "{\"path\":\"\\u0022 </img>\"}", .value = "\" " ++ Tokenizer.CONTROL_START ++ "</img>" ++ Tokenizer.CONTROL_END },
    }) |c| {
        const got = try markedToolArguments(ar, &tok, &config, c.args);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, got, .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings(c.value, parsed.value.object.get("path").?.string);
    }
}

test "markUntrustedContent: a control token spelled in a tool call name is marked; a plain name keeps its bytes" {
    // Bar: templates print a tool call's name as it is, so a spelling there is quoted text, like the arguments.
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    var tok = try toolArgumentsTestTokenizer(a);
    defer tok.deinit();
    const config = ChatConfig{ .chat_template = "</img><|\"|>", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = a };
    const calls = [_]ToolCall{
        .{ .id = "c1", .name = "read</img>", .arguments = "{}" },
        .{ .id = "c2", .name = "read_file", .arguments = "{}" },
    };
    const messages = [_]Message{
        .{ .role = "user", .content = "Read a.txt." },
        .{ .role = "assistant", .content = "", .tool_calls = &calls },
    };
    const out = try markUntrustedContent(ar, &tok, &messages, &config);
    const got = out[1].tool_calls.?;
    try std.testing.expectEqualStrings("read" ++ Tokenizer.CONTROL_START ++ "</img>" ++ Tokenizer.CONTROL_END, got[0].name);
    try std.testing.expectEqualStrings("{}", got[0].arguments);
    try std.testing.expectEqualStrings("read_file", got[1].name);
    // Nothing to mark: the history comes back as it was given.
    const plain = [_]Message{ messages[0], .{ .role = "assistant", .content = "", .tool_calls = calls[1..] } };
    try std.testing.expectEqual(@intFromPtr(&plain), @intFromPtr((try markUntrustedContent(ar, &tok, &plain, &config)).ptr));
}

test "loadChatConfig: a pack whose HF tokenizer sits in tokenizer-compat/ reads its config and template there" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\": \"qwen4_moe\"}" });
    try tmp.dir.createDirPath(io, "tokenizer-compat");
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer-compat/tokenizer.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer-compat/tokenizer_config.json", .data = "{\"eos_token\": \"<|im_end|>\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer-compat/chat_template.jinja", .data = "COMPAT" });
    var pbuf: [512]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    var cc = try loadChatConfig(io, allocator, pbuf[0..plen]);
    defer cc.deinit();
    try testing.expectEqualStrings("COMPAT", cc.chat_template);
}

test "loadChatConfig: a tokenizer-compat/ pack keeps its config and template at the root, beside the weights" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\": \"qwen4_moe\"}" });
    try tmp.dir.createDirPath(io, "tokenizer-compat");
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer-compat/tokenizer.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"eos_token\": \"<|im_end|>\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = "ROOT" });
    var pbuf: [512]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    var cc = try loadChatConfig(io, allocator, pbuf[0..plen]);
    defer cc.deinit();
    try testing.expectEqualStrings("ROOT", cc.chat_template);
    try testing.expectEqualStrings("<|im_end|>", cc.eos_token.?);
}

test "loadChatConfig: a template-less Qwen4 pack (oMLX ships Qwen's Python encoder) gets Qwen's pinned template" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"eos_token\": \"<|im_end|>\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\": \"qwen4_moe\"}" });
    var pbuf: [512]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    var cc = try loadChatConfig(io, allocator, pbuf[0..plen]);
    defer cc.deinit();
    try testing.expectEqualStrings(@embedFile("../../fixtures/qwen4_chat_template.jinja"), cc.chat_template);
}

test "loadChatConfig: template-less deepseek_v4 checkpoint gets the embedded DSV4 template" {
    // pipenetwork REAP builds ship NO chat_template (their python package
    // does its own encoding) — the generic fallback renders wrong-family
    // markers and the model degenerates into echoing them (live:
    // pi against REAP37 looped `<start_of_turn>model`). A deepseek_v4
    // checkpoint with no template must get OUR byte-pinned transcription.
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"eos_token\": \"e\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\": \"deepseek_v4\"}" });
    var pbuf: [512]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    const dir_path = pbuf[0..plen];

    var cc = try loadChatConfig(io, allocator, dir_path);
    defer cc.deinit();
    try testing.expect(std.mem.indexOf(u8, cc.chat_template, "thinking_mode") != null);
    try testing.expect(std.mem.indexOf(u8, cc.chat_template, "DSML") != null);

    // Any other arch keeps the empty fallback (fallbackFormatChat territory).
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\": \"llama\"}" });
    var cc2 = try loadChatConfig(io, allocator, dir_path);
    defer cc2.deinit();
    try testing.expectEqual(@as(usize, 0), cc2.chat_template.len);
}

test "loadChatConfig: deepseek_v41 always gets the embedded V4.1 transcription" {
    // DeepSeek's own template merges dicts with `**`, which jinja.cpp cannot
    // parse, and the repack's differs from the encoder: ours is the pinned one.
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"eos_token\": \"e\", \"chat_template\": \"{{ shipped }}\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\": \"deepseek_v41\"}" });
    var pbuf: [512]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    const embedded = @embedFile("../../fixtures/dsv41_chat_template.jinja");

    var cc = try loadChatConfig(io, allocator, pbuf[0..plen]);
    defer cc.deinit();
    try testing.expectEqualStrings(embedded, cc.chat_template);

    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"eos_token\": \"e\"}" });
    var cc2 = try loadChatConfig(io, allocator, pbuf[0..plen]);
    defer cc2.deinit();
    try testing.expectEqualStrings(embedded, cc2.chat_template);
}

test "loadChatConfig: nemo_speechlm always gets the embedded template, whatever the pack ships" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"eos_token\": \"e\", \"chat_template\": \"{{ shipped }}\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\": \"nemo_speechlm\"}" });
    var pbuf: [512]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    var cc = try loadChatConfig(io, allocator, pbuf[0..plen]);
    defer cc.deinit();
    try testing.expectEqualStrings(@embedFile("../../fixtures/nemo_speechlm_chat_template.jinja"), cc.chat_template);
}

test "dirModelType: reads model_type when config.json contains bare Infinity and NaN" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"time_step_limit\":[0.0,Infinity],\"x\":NaN,\"model_type\":\"nemotron_h\"}" });
    var pbuf: [512]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    const mt = dirModelType(io, allocator, pbuf[0..plen]) orelse return error.TestUnexpectedNull;
    defer allocator.free(mt);
    try testing.expectEqualStrings("nemotron_h", mt);
}

test "loadChatConfig: raw Mistral 5 params.json without tokenizer_config.json uses MISTRAL_V15_CHAT_TEMPLATE and renders cleanly" {
    const allocator = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "params.json", .data = "{\"hybrid_layer_pattern\":\"M-M*E\",\"gdp\":{\"n_qk_heads\":24}}" });
    var pbuf: [512]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);

    var cc = try loadChatConfig(io, allocator, pbuf[0..plen]);
    defer cc.deinit();
    try testing.expectEqualStrings(MISTRAL_V15_CHAT_TEMPLATE, cc.chat_template);
    try testing.expectEqualStrings("<s>", cc.bos_token.?);
    try testing.expectEqualStrings("</s>", cc.eos_token.?);
    try testing.expectEqual(@as(?bool, true), cc.renders_tool_turn);

    const msgs = [_]Message{
        .{ .role = "system", .content = "Be concise." },
        .{ .role = "user", .content = "Weather?" },
        .{
            .role = "assistant",
            .content = "",
            .reasoning_content = "Need tool.",
            .tool_calls = &.{.{ .id = "abc123456", .name = "get_weather", .arguments = "{\"city\":\"Paris\"}" }},
        },
        .{ .role = "tool", .content = "{\"temp\":20}", .tool_call_id = "abc123456" },
    };
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}]";
    const rendered = try renderChatTemplate(allocator, &msgs, &cc, tools, null, true, "high", false);
    defer allocator.free(rendered);
    try testing.expectEqualStrings(
        "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"\", \"parameters\": {\"type\": \"object\", \"properties\": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Weather?[/INST][THINK]Need tool.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>[TOOL_RESULTS]{\"temp\":20}[/TOOL_RESULTS]",
        rendered,
    );

    const default_think = try renderChatTemplate(allocator, &.{.{ .role = "user", .content = "Hi" }}, &cc, null, null, true, null, false);
    defer allocator.free(default_think);
    try testing.expectEqualStrings("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]", default_think);

    const effort_none = try renderChatTemplate(allocator, &.{.{ .role = "user", .content = "Hi" }}, &cc, null, null, true, "none", false);
    defer allocator.free(effort_none);
    try testing.expectEqualStrings("<s>[INST]Hi[/INST]", effort_none);

    const no_think = try renderChatTemplate(allocator, &.{.{ .role = "user", .content = "Hi" }}, &cc, null, null, false, null, false);
    defer allocator.free(no_think);
    try testing.expectEqualStrings("<s>[INST]Hi[/INST]", no_think);
}

test "MISTRAL_V15_CHAT_TEMPLATE: a late system note stays where it was sent and never rewrites the prompt before it" {
    const allocator = testing.allocator;
    const cc = ChatConfig{ .chat_template = MISTRAL_V15_CHAT_TEMPLATE, .bos_token = "<s>", .eos_token = "</s>", .add_bos_token = false, .allocator = allocator, .renders_tool_turn = true };
    const calls = [_]ToolCall{.{ .id = "abc123456", .name = "read", .arguments = "{}" }};
    const msgs = [_]Message{
        .{ .role = "system", .content = "Be concise." },
        .{ .role = "user", .content = "Go" },
        .{ .role = "system", .content = "note 1" },
        .{ .role = "assistant", .content = "", .tool_calls = &calls },
        .{ .role = "tool", .content = "ok", .tool_call_id = "abc123456" },
        .{ .role = "system", .content = "note 2" },
        .{ .role = "system", .content = "note 3" },
        .{ .role = "assistant", .content = "Done" },
        .{ .role = "system", .content = "note 4" },
        .{ .role = "user", .content = "Next" },
    };
    const want = "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][INST]Go[/INST][SYSTEM_PROMPT]note 1[/SYSTEM_PROMPT]" ++
        "[TOOL_CALLS]read[ARGS]{}</s>[TOOL_RESULTS]ok[/TOOL_RESULTS][INST]note 2[/INST]" ++
        "[SYSTEM_PROMPT]note 3[/SYSTEM_PROMPT]Done</s>[INST]note 4[/INST][INST]Next[/INST]";
    for ([_]usize{ 2, 3, 5, 6, 7, 8, 9, 10 }) |n| {
        const rendered = try renderChatTemplate(allocator, msgs[0..n], &cc, null, null, false, null, false);
        defer allocator.free(rendered);
        try testing.expectEqualStrings(want[0..rendered.len], rendered);
        if (n == msgs.len) try testing.expectEqual(want.len, rendered.len);
    }
}

test "MISTRAL_V15_CHAT_TEMPLATE: renders image placeholders cleanly and sanitizes literal [IMG] in user text" {
    const allocator = testing.allocator;
    const imgs_two = [_]ImageData{
        .{ .pixels = "", .width = 28, .height = 28 },
        .{ .pixels = "", .width = 56, .height = 28 },
    };
    const cc = ChatConfig{
        .chat_template = MISTRAL_V15_CHAT_TEMPLATE,
        .bos_token = "<s>",
        .eos_token = "</s>",
        .add_bos_token = false,
        .allocator = allocator,
        .renders_tool_turn = true,
        .media_ids = .{ 10, 0, 0 },
    };
    const msgs = [_]Message{
        .{ .role = "system", .content = "Vision helper." },
        .{ .role = "user", .content = "Compare these.", .images = &imgs_two },
    };
    const rendered = try renderChatTemplate(allocator, &msgs, &cc, null, null, true, "low", false);
    defer allocator.free(rendered);
    try testing.expectEqualStrings(
        "<s>[SYSTEM_PROMPT]Vision helper.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST][IMG][IMG]Compare these.[/INST]",
        rendered,
    );

    // End-to-end formatChat: attached image emits special token id 10, while a literal "[IMG]" in text stays plain bytes.
    var tok = Tokenizer.initEmptyForTests(allocator, .byte_level_bpe);
    defer tok.deinit();
    for (tok.byte_to_unicode, 0..) |cp, byte| {
        var buf: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(cp, &buf);
        const text = try allocator.dupe(u8, buf[0..n]);
        try tok.vocab.put(text, @intCast(1000 + byte));
        try tok.id_to_token.put(@intCast(1000 + byte), text);
        try tok.unicode_to_byte.put(cp, @intCast(byte));
    }
    const specials = [_]struct { id: u32, s: []const u8 }{
        .{ .id = 1, .s = "<s>" },
        .{ .id = 2, .s = "</s>" },
        .{ .id = 3, .s = "[INST]" },
        .{ .id = 4, .s = "[/INST]" },
        .{ .id = 10, .s = "[IMG]" },
        .{ .id = 17, .s = "[SYSTEM_PROMPT]" },
        .{ .id = 18, .s = "[/SYSTEM_PROMPT]" },
        .{ .id = 36, .s = "[MODEL_SETTINGS]" },
        .{ .id = 37, .s = "[/MODEL_SETTINGS]" },
    };
    for (specials) |sp| {
        const text = try allocator.dupe(u8, sp.s);
        try tok.special_tokens.put(text, sp.id);
        try tok.id_to_token.put(sp.id, text);
    }
    const img_one = [_]ImageData{.{ .pixels = "", .width = 28, .height = 28 }};
    const untrusted_msgs = [_]Message{
        .{ .role = "user", .content = "Literal [IMG] text", .images = &img_one },
    };
    const ids = try formatChat(allocator, &tok, &untrusted_msgs, &cc, null, null, false, null, false);
    defer allocator.free(ids);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u32, ids, &.{10}));
    try testing.expectEqual(@as(u32, 1), ids[0]);
    try testing.expectEqual(@as(u32, 3), ids[1]);
    try testing.expectEqual(@as(u32, 10), ids[2]);
    try testing.expectEqual(@as(u32, 4), ids[ids.len - 1]);
}

test "loadChatConfig: pixtral wrapper with mistral_large5 text_config falls back to Mistral v15 template; other pixtral packs unaffected" {
    const io = testing.io;
    const allocator = testing.allocator;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);

    // 1. Pixtral wrapping `text_config.model_type = "mistral_large5"` without tokenizer_config.json -> Mistral v15 fallback.
    try tmp.dir.createDirPath(io, "flash");
    try tmp.dir.writeFile(io, .{
        .sub_path = "flash/config.json",
        .data = "{\"model_type\":\"pixtral\",\"text_config\":{\"model_type\":\"mistral_large5\",\"hidden_size\":64}}",
    });
    const flash_dir = try std.fmt.allocPrint(allocator, "{s}/flash", .{path_buf[0..root_len]});
    defer allocator.free(flash_dir);
    var cc = try loadChatConfig(io, allocator, flash_dir);
    defer cc.deinit();
    try testing.expectEqualStrings(MISTRAL_V15_CHAT_TEMPLATE, cc.chat_template);
    try testing.expectEqualStrings("<s>", cc.bos_token.?);
    try testing.expectEqualStrings("</s>", cc.eos_token.?);

    // 2. Unrelated pixtral (`text_config.model_type = "mistral"`) without tokenizer_config.json -> FileNotFound (unaffected).
    try tmp.dir.createDirPath(io, "other_pixtral");
    try tmp.dir.writeFile(io, .{
        .sub_path = "other_pixtral/config.json",
        .data = "{\"model_type\":\"pixtral\",\"text_config\":{\"model_type\":\"mistral\",\"hidden_size\":64}}",
    });
    const other_dir = try std.fmt.allocPrint(allocator, "{s}/other_pixtral", .{path_buf[0..root_len]});
    defer allocator.free(other_dir);
    try testing.expectError(error.FileNotFound, loadChatConfig(io, allocator, other_dir));
}

test "loadChatConfig: an mlx-lm nemochonk pack without a template gets Mistral's v15 template and markers" {
    const io = testing.io;
    const allocator = testing.allocator;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"nemochonk\",\"hidden_size\":64}" });
    var cc = try loadChatConfig(io, allocator, path_buf[0..root_len]);
    defer cc.deinit();
    try testing.expectEqualStrings(MISTRAL_V15_CHAT_TEMPLATE, cc.chat_template);
    try testing.expectEqualStrings("<s>", cc.bos_token.?);
    try testing.expectEqualStrings("</s>", cc.eos_token.?);
}

test "loadChatConfig: the loaded template arrives compiled, and a post-load source swap recompiles" {
    const io = testing.io;
    const allocator = testing.allocator;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3\",\"hidden_size\":64}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"chat_template\":\"{% for m in messages %}[{{ m.role }}] {{ m.content }}|{% endfor %}\"}" });
    var cc = try loadChatConfig(io, allocator, path_buf[0..root_len]);
    defer cc.deinit();

    // The config the loader returns carries a parsed tree, and rendering it equals the ad-hoc render.
    try testing.expect(cc.compiled_template != null);
    const msgs = "[{\"role\":\"user\",\"content\":\"hi\"}]";
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var diag = template_mod.Diagnostic{};
    const via_tree = try template_mod.renderJson(arena, .{
        .template = "{{ {% not a template",
        .compiled = &cc.compiled_template.?,
        .messages_json = msgs,
        .tools_json = null,
        .extra_json = "{}",
        .add_generation_prompt = false,
    }, &diag);
    const via_source = try template_mod.renderJson(arena, .{
        .template = cc.chat_template,
        .messages_json = msgs,
        .tools_json = null,
        .extra_json = "{}",
        .add_generation_prompt = false,
    }, &diag);
    try testing.expectEqualStrings(via_source, via_tree);

    // The engine path: chat_template replaced after load, the trees follow the new source.
    try adoptChatTemplate(&cc, "REPLACED {{ messages|length }}");
    const swapped = try template_mod.renderJson(arena, .{
        .template = "{{ {% not a template",
        .compiled = &cc.compiled_template.?,
        .messages_json = msgs,
        .tools_json = null,
        .extra_json = "{}",
        .add_generation_prompt = false,
    }, &diag);
    try testing.expectEqualStrings("REPLACED 1", swapped);
}

test "loadChatConfig: the template and its late-system adaptation are parsed at load and render the same bytes" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"eos_token\": \"<|im_end|>\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = @embedFile("../../fixtures/qwen38_chat_template.jinja") });
    var pbuf: [512]u8 = undefined;
    const plen = try tmp.dir.realPath(io, &pbuf);
    var cc = try loadChatConfig(io, a, pbuf[0..plen]);
    defer cc.deinit();
    try testing.expect(cc.compiled_template != null);
    try testing.expect(cc.compiled_adapted != null);

    var parsed_per_render = cc;
    parsed_per_render.compiled_template = null;
    parsed_per_render.compiled_adapted = null;
    const plain = [_]Message{ .{ .role = "system", .content = "stable" }, .{ .role = "user", .content = "question" } };
    const late = plain ++ [_]Message{ .{ .role = "assistant", .content = "answer" }, .{ .role = "system", .content = "late note" }, .{ .role = "user", .content = "next" } };
    for ([_][]const Message{ &plain, &late }) |msgs| {
        const want = try renderChatTemplate(a, msgs, &parsed_per_render, null, null, true, "low", false);
        defer a.free(want);
        const got = try renderChatTemplate(a, msgs, &cc, null, null, true, "low", false);
        defer a.free(got);
        try testing.expectEqualStrings(want, got);
    }
}
