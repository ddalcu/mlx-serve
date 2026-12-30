//! Stamps per-model settings onto a config at every load site.

const std = @import("std");
const model_mod = @import("../../sdk/config/model.zig");
const chat_mod = @import("../chat/chat.zig");
const model_settings = @import("model_settings.zig");
const ModelConfig = model_mod.ModelConfig;
const ChatConfig = chat_mod.ChatConfig;
const testing = std.testing;

/// Both load construction sites (here and main.zig's startup load) stamp the
/// per-model settings onto the config the bills and defaults read.
/// The kwargs strings MOVE to the freshly loaded `chat_config` (same allocator).
/// `mtp_flag` false (`--no-mtp`) stamps the head off unless the model overrides it.
pub fn applyModelSettings(config: *ModelConfig, chat_config: *ChatConfig, o: *model_settings.Override, mtp_flag: bool) void {
    config.settings_key = settingsKey(o.*);
    config.ctx_override = o.ctx_size orelse 0;
    config.kv_quant_override = if (o.kv_quant) |q| q.servable("model-settings.json kv_quant") else null;
    config.mtp_override = o.mtp orelse if (mtp_flag) null else false;
    config.mtp_acceptance_override = o.mtp_acceptance;
    config.mtp_greedy_tail_override = o.mtp_greedy_tail;
    config.int8_prefill_override = o.int8_prefill;
    config.qwen4_w8a8_override = o.qwen4_w8a8;
    config.lm_head_mxfp8_override = o.lm_head_mxfp8;
    config.ane_override = o.aneChoice();
    config.splash_override = o.splashChoice();
    config.stream_experts_override = o.stream_experts;
    config.prefix_cache_mem_override = o.prefix_cache_mem;
    config.drafter_override = o.drafter;
    o.drafter = null;
    chat_config.chat_template_kwargs = o.chat_template_kwargs;
    o.chat_template_kwargs = null;
}

/// Moves what `applyModelSettings` and the context's owner put on a GGUF's stub onto the config and template read from
/// the file itself.
pub fn moveModelSettings(from: *ModelConfig, from_chat: *ChatConfig, to: *ModelConfig, to_chat: *ChatConfig) void {
    @setEvalBranchQuota(20_000);
    inline for (@typeInfo(ModelConfig).@"struct".field_names) |name| {
        if (comptime std.mem.endsWith(u8, name, "_override") or std.mem.eql(u8, name, "settings_key") or std.mem.eql(u8, name, "served"))
            @field(to, name) = @field(from, name);
    }
    from.drafter_override = null;
    to_chat.chat_template_kwargs = from_chat.chat_template_kwargs;
    from_chat.chat_template_kwargs = null;
}

/// The model's whole settings entry as one hash: every field, so a setting added later joins the load key.
/// `keep_resident` and `prefix_cache_mem` are left out: they apply to a loaded model too, and the served context is
/// decided without them.
pub fn settingsKey(o: model_settings.Override) u64 {
    var keyed = o;
    keyed.keep_resident = null;
    keyed.prefix_cache_mem = null;
    var h = std.hash.Wyhash.init(0);
    @import("served_context.zig").hashAll(&h, keyed);
    return h.final();
}

// ── tests ──

test "applyModelSettings: model MTP setting outranks the launch default" {
    var cc = ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = testing.allocator };
    for ([_]struct { flag: bool, setting: ?bool, want: ?bool }{
        .{ .flag = false, .setting = null, .want = false },
        .{ .flag = false, .setting = true, .want = true },
        .{ .flag = false, .setting = false, .want = false },
        .{ .flag = true, .setting = null, .want = null },
        .{ .flag = true, .setting = false, .want = false },
        .{ .flag = true, .setting = true, .want = true },
    }) |c| {
        var cfg = ModelConfig{};
        var o = model_settings.Override{ .mtp = c.setting };
        applyModelSettings(&cfg, &cc, &o, c.flag);
        try testing.expectEqual(c.want, cfg.mtp_override);
    }
}

test "applyModelSettings: a model's cache size reaches the config its load sizes the cache from" {
    var cc = ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = testing.allocator };
    var cfg = ModelConfig{};
    var o = model_settings.Override{ .prefix_cache_mem = 24 << 30 };
    applyModelSettings(&cfg, &cc, &o, true);
    try testing.expectEqual(24 << 30, cfg.prefix_cache_mem_override);
}

test "applyModelSettings: a saved sym8gs16 reaches the load only where its Metal kernels run" {
    var cc = ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = testing.allocator };
    var cfg = ModelConfig{};
    var o = model_settings.Override{ .kv_quant = .symI8() };
    applyModelSettings(&cfg, &cc, &o, true);
    const metal = @import("../../mlx/ffi.zig").metalKernelsAvailable();
    try testing.expectEqual(metal, cfg.kv_quant_override != null);
}

test "moveModelSettings: every setting reaches the new config, and only it frees them" {
    var cc = ChatConfig{ .chat_template = "", .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = testing.allocator };
    var to_cc = cc;
    var stub = ModelConfig{};
    var o = model_settings.Override{ .ctx_size = 4096, .engine = .splash, .drafter = try testing.allocator.dupe(u8, "/d"), .chat_template_kwargs = try testing.allocator.dupe(u8, "{}") };
    applyModelSettings(&stub, &cc, &o, true);
    const key = stub.settings_key;
    var to = ModelConfig{ .hidden_size = 6656 };
    moveModelSettings(&stub, &cc, &to, &to_cc);
    stub.deinit(testing.allocator);
    defer to.deinit(testing.allocator);
    defer testing.allocator.free(to_cc.chat_template_kwargs.?);
    try testing.expect(cc.chat_template_kwargs == null and stub.drafter_override == null);
    try testing.expectEqual(@as(u32, 4096), to.ctx_override);
    try testing.expectEqual(@as(?bool, true), to.splash_override);
    try testing.expectEqualStrings("/d", to.drafter_override.?);
    try testing.expectEqual(key, to.settings_key);
    try testing.expectEqual(@as(u32, 6656), to.hidden_size);
}
