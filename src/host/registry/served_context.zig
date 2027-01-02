//! The one owner of a model's served context (`sdk/config/served_context.zig`): `decide` before the runtime opens,
//! `confirm` with the runtime's answer before the model goes ready. The record lives on the registry entry and
//! survives eviction; every reader reads it and nothing else computes, clamps or writes a context.

const std = @import("std");
const rec = @import("../../sdk/config/served_context.zig");
const log = @import("../../sdk/util/log.zig");

pub const ServedContext = rec.ServedContext;
pub const State = rec.State;
pub const Source = rec.Source;
pub const Runtime = rec.Runtime;

pub const Inputs = struct {
    /// The checkpoint's own maximum (`ModelConfig.contextCap`, a GGUF's trained length); 0 = none.
    model_max: u32 = 0,
    /// The model's `ctx_size` (model-settings.json); 0 = none.
    model_ctx: u32 = 0,
    /// `--ctx-size` (the app's slider); 0 = none.
    launch_ctx: u32 = 0,
    /// The host sizer at the static ceiling; 0 = not applied.
    memory_limit: u32 = 0,
    /// The runtime's answer before it opens: 0 = no limit of its own, null = known only once it opens.
    runtime_limit: ?u32 = 0,
    runtime: Runtime = .mlx,
    /// The runtime a row predicted declined at load (the Neural Engine's live preflight or open): the epoch moves.
    declined: bool = false,
    key: u64 = 0,
};

fn minNonZero(vals: []const u32) u32 {
    var m: u32 = 0;
    for (vals) |v| if (v > 0 and (m == 0 or v < m)) {
        m = v;
    };
    return m;
}

/// The hard limit a manual context is checked against (the model's maximum, a known runtime limit), and what it is.
fn hardLimit(in: Inputs) struct { tokens: u32, by_runtime: bool } {
    const rt = in.runtime_limit orelse 0;
    const h = minNonZero(&.{ in.model_max, rt });
    return .{ .tokens = h, .by_runtime = rt > 0 and rt == h and rt != in.model_max };
}

/// PURE: the record for `in`. A per-model `ctx_size` above a hard limit is refused; `--ctx-size` above one is
/// clamped to it; auto is the smallest of the model's maximum, the memory limit and the runtime's limit.
pub fn decide(in: Inputs) ServedContext {
    var r: ServedContext = .{
        .runtime = in.runtime,
        .model_max = in.model_max,
        .memory_limit = in.memory_limit,
        .runtime_limit = in.runtime_limit orelse 0,
        .key = in.key,
        .state = if (in.runtime_limit == null) .at_load else .decided,
    };
    const hard = hardLimit(in);
    const limit_name: []const u8 = if (hard.by_runtime) "what its runtime serves" else "the model's maximum";
    if (in.model_ctx > 0) {
        if (hard.tokens > 0 and in.model_ctx > hard.tokens) {
            r.state = .unservable;
            r.setWhy("ctx_size {d} (model-settings.json) is more than this model serves: {d} ({s}); set its ctx_size to {d} or less", .{ in.model_ctx, hard.tokens, limit_name, hard.tokens });
            return r;
        }
        r.tokens = in.model_ctx;
        r.source = .model_setting;
    } else if (in.launch_ctx > 0) {
        if (hard.tokens > 0 and in.launch_ctx > hard.tokens) {
            r.tokens = hard.tokens;
            r.source = .launch_flag_clamped;
            r.setWhy("--ctx-size {d} is more than this model serves: clamped to {d} ({s})", .{ in.launch_ctx, hard.tokens, limit_name });
        } else {
            r.tokens = in.launch_ctx;
            r.source = .launch_flag;
        }
    } else {
        r.tokens = minNonZero(&.{ in.model_max, in.memory_limit, in.runtime_limit orelse 0 });
        r.source = if (r.tokens == 0 or r.tokens == in.model_max)
            .model_max
        else if (r.tokens == in.memory_limit)
            .memory
        else
            .runtime;
    }
    if (r.manual() and in.memory_limit > 0 and r.tokens > in.memory_limit and r.why_len == 0)
        r.setWhy("past the {d} the memory sizer picks for this box; a prompt that does not fit gets the memory guard's 400", .{in.memory_limit});
    return r;
}

/// PURE: the memory limit, not the configuration, bounds what `in` serves: the model's resident bill leaves less than
/// the context it is configured for (`decide` without the limit; 0 there = none, which any limit bounds).
pub fn memoryBound(in: Inputs) bool {
    if (in.memory_limit == 0) return false;
    var unbounded = in;
    unbounded.memory_limit = 0;
    const want = decide(unbounded).tokens;
    return want == 0 or in.memory_limit < want;
}

/// How the record asks the runtime: `exact` serves `tokens` or refuses, `at_most` serves the largest up to it,
/// `auto` the largest the runtime serves under the bound `tokens` (0 = the runtime's own). A number the runtime set
/// once (a bank's rung) is asked exactly on a reload: the context never moves with the memory of that moment.
pub const Ask = enum(u8) { auto, at_most, exact };

pub fn askOf(r: *const ServedContext) Ask {
    return switch (r.source) {
        .model_setting, .runtime => .exact,
        .launch_flag, .launch_flag_clamped => .at_most,
        else => .auto,
    };
}

/// PURE: `r` once the runtime opened, holding `opened` (0 = no limit of its own) for the reason `why`. A runtime
/// may hold more than asked; less moves an auto or `--ctx-size` record (the epoch moves with it) and refuses a
/// per-model `ctx_size`.
pub fn confirm(r: ServedContext, opened: u32, why: []const u8) ServedContext {
    if (r.state == .unservable) return r;
    var out = r;
    out.state = .decided;
    if (opened == 0) return out;
    out.runtime_limit = opened;
    if (r.tokens > 0 and opened >= r.tokens) return out;
    if (r.source == .model_setting) {
        out.state = .unservable;
        out.setWhy("ctx_size {d} (model-settings.json) is more than this load serves: {d} ({s}); set its ctx_size to {d} or less", .{ r.tokens, opened, why, opened });
        return out;
    }
    out.tokens = opened;
    if (r.manual()) {
        out.source = .launch_flag_clamped;
        out.setWhy("--ctx-size clamped to {d}: {s}", .{ opened, why });
    } else {
        out.source = .runtime;
        out.setWhy("{s}", .{why});
    }
    // A number this entry advertised before the open (`.decided`) moved: say so through the epoch.
    if (r.state == .decided and r.tokens > 0) out.epoch += 1;
    return out;
}

/// The record a load of `in` serves under, written to `slot` (the entry's): the remembered one when the key and
/// the runtime are unchanged, else a fresh decision whose epoch moves when its number does.
pub fn begin(slot: *ServedContext, in: Inputs) ServedContext {
    const prev = slot.*;
    if (prev.key != 0 and prev.key == in.key and prev.runtime == in.runtime and prev.state == .decided) return prev;
    var next = decide(in);
    next.epoch = prev.epoch;
    const moved = prev.key != 0 and prev.state == .decided and (next.state != .decided or next.tokens != prev.tokens);
    const fell_back = in.declined and (prev.key == 0 or prev.runtime != in.runtime);
    if (moved or fell_back) next.epoch += 1;
    if (fell_back and next.why_len == 0) next.setWhy("the Neural Engine declined it at load; {s} serves it", .{@tagName(in.runtime)});
    return next;
}

/// The load line: the number, the limit that set it and the inputs beside it.
pub fn logDecided(id: []const u8, r: *const ServedContext) void {
    var buf: [160]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    if (r.model_max > 0) w.print("; model max {d}", .{r.model_max}) catch {};
    if (r.memory_limit > 0) w.print("; memory {d}", .{r.memory_limit}) catch {};
    if (r.runtime_limit > 0) w.print("; {s} {d}", .{ @tagName(r.runtime), r.runtime_limit }) catch {};
    switch (r.state) {
        .unservable => log.err("{s}: load refused: {s}\n", .{ id, r.why() }),
        .at_load => log.info("Context size of {s}: decided when its runtime opens (bound {d}{s})\n", .{ id, r.tokens, w.buffered() }),
        .decided => {
            log.info("Context size of {s}: {d} tokens ({s}{s}) [epoch {d}]\n", .{ id, r.tokens, @tagName(r.source), w.buffered(), r.epoch });
            if (r.why_len > 0) log.warn("Context size of {s}: {s}\n", .{ id, r.why() });
        },
    }
}

/// A key over every input that can change the record: the model's path, its whole settings entry
/// (`model_settings_apply.settingsKey`) and the launch flags the sizers and runtimes read (`hashAll` walks every
/// field, so a new one is hashed too).
pub fn keyOf(path: []const u8, settings_key: u64, launch: Launch) u64 {
    var h = std.hash.Wyhash.init(0x5e7c);
    h.update(path);
    hashAll(&h, settings_key);
    hashAll(&h, launch);
    const k = h.final();
    return if (k == 0) 1 else k;
}

/// The launch flags the record depends on (fixed for the process: they tell records of different boots apart).
pub const Launch = struct {
    ctx_size: u32 = 0,
    context_ceiling: u64 = 0,
    wired_margin: u64 = 0,
    prefix_cache_mem: u64 = 0,
    prefix_cache_entries: u32 = 0,
    kv_bits: u8 = 0,
};

pub fn launchNow() Launch {
    const http = @import("../http/server.zig");
    const kv = http.launch().configured_kv_quant;
    return .{
        .ctx_size = http.serverState().server_config.max_context_size,
        .context_ceiling = @import("memory_ceiling.zig").contextCeiling(),
        .wired_margin = http.serverState().wired_limit_margin_bytes,
        .prefix_cache_mem = http.launch().prefix_cache_mem_bytes,
        .prefix_cache_entries = http.launch().prefix_cache_capacity,
        .kv_bits = if (kv) |k| (if (k.isSym8()) @as(u8, 9) else if (k.isQuant()) k.bits else 0) else 0,
    };
}

/// Every field of `v`, deep: slices by content, optionals and unions with their tag.
pub fn hashAll(h: *std.hash.Wyhash, v: anytype) void {
    const T = @TypeOf(v);
    switch (@typeInfo(T)) {
        .@"struct" => |s| inline for (s.field_names) |name| hashAll(h, @field(v, name)),
        .optional => if (v) |x| {
            h.update(&.{1});
            hashAll(h, x);
        } else h.update(&.{0}),
        .pointer => |p| if (p.size == .slice) {
            if (p.child == u8) h.update(v) else for (v) |x| hashAll(h, x);
        } else hashAll(h, v.*),
        .@"union" => |u| {
            if (u.tag_type) |Tag| {
                const tag: Tag = v;
                hashAll(h, tag);
                switch (v) {
                    inline else => |x| hashAll(h, x),
                }
            } else h.update(std.mem.asBytes(&v));
        },
        .@"enum" => hashAll(h, @intFromEnum(v)),
        .bool => h.update(&.{@intFromBool(v)}),
        .int, .float => h.update(std.mem.asBytes(&v)),
        .array => for (v) |x| hashAll(h, x),
        .void => {},
        else => @compileError("served_context.hashAll: no hash for " ++ @typeName(T)),
    }
}

// ── tests ──

const testing = std.testing;

test "decide: auto is the smallest of the model's maximum, the memory limit and the runtime's limit, named" {
    const a = decide(.{ .model_max = 1_048_576, .memory_limit = 900_000 });
    try testing.expectEqual(@as(u32, 900_000), a.tokens);
    try testing.expectEqual(Source.memory, a.source);
    const b = decide(.{ .model_max = 131_072, .memory_limit = 900_000 });
    try testing.expectEqual(@as(u32, 131_072), b.tokens);
    try testing.expectEqual(Source.model_max, b.source);
    const c = decide(.{ .model_max = 131_072, .runtime_limit = 8192, .runtime = .llama });
    try testing.expectEqual(@as(u32, 8192), c.tokens);
    try testing.expectEqual(Source.runtime, c.source);
    try testing.expectEqual(State.decided, c.state);
}

test "memoryBound: only a memory limit under the context the model is configured for binds" {
    // Flash's 1M maximum against a dense bank that leaves 59K: bound, unless a launch asks for no more than fits.
    try testing.expect(memoryBound(.{ .model_max = 1_048_576, .memory_limit = 59_392 }));
    try testing.expect(!memoryBound(.{ .model_max = 1_048_576, .memory_limit = 59_392, .launch_ctx = 32_768 }));
    try testing.expect(memoryBound(.{ .model_max = 1_048_576, .memory_limit = 59_392, .launch_ctx = 131_072 }));
    try testing.expect(memoryBound(.{ .model_max = 1_048_576, .memory_limit = 59_392, .model_ctx = 65_536 }));
    try testing.expect(!memoryBound(.{ .model_max = 1_048_576, .memory_limit = 59_392, .model_ctx = 59_392 }));
    // The model's own maximum or a runtime limit binds first; no limit, or no sizer, binds nothing.
    try testing.expect(!memoryBound(.{ .model_max = 131_072, .memory_limit = 900_000 }));
    try testing.expect(!memoryBound(.{ .model_max = 1_048_576, .memory_limit = 59_392, .runtime_limit = 8192 }));
    try testing.expect(memoryBound(.{ .memory_limit = 59_392 }));
    try testing.expect(!memoryBound(.{ .model_max = 1_048_576 }));
}

test "decide: a per-model ctx_size above the model's limit refuses the load, naming both numbers and the setting" {
    const r = decide(.{ .model_max = 131_072, .model_ctx = 262_144 });
    try testing.expectEqual(State.unservable, r.state);
    try testing.expect(r.advertised() == null);
    try testing.expect(std.mem.indexOf(u8, r.why(), "262144") != null);
    try testing.expect(std.mem.indexOf(u8, r.why(), "131072") != null);
    try testing.expect(std.mem.indexOf(u8, r.why(), "ctx_size") != null);
    // Against a known runtime limit too (an ANE bundle's top rung).
    try testing.expectEqual(State.unservable, decide(.{ .model_max = 262_144, .model_ctx = 131_072, .runtime_limit = 65_536, .runtime = .ane }).state);
    // At or under the limit it is served verbatim, even past the memory sizer (the guard refuses per request).
    const ok = decide(.{ .model_max = 262_144, .model_ctx = 131_072, .memory_limit = 65_536 });
    try testing.expectEqual(@as(u32, 131_072), ok.tokens);
    try testing.expectEqual(Source.model_setting, ok.source);
}

test "decide: one --ctx-size across two models clamps on the smaller one and serves verbatim on the larger" {
    const big = decide(.{ .model_max = 262_144, .launch_ctx = 262_144 });
    const small = decide(.{ .model_max = 131_072, .launch_ctx = 262_144 });
    try testing.expectEqual(@as(u32, 262_144), big.tokens);
    try testing.expectEqual(Source.launch_flag, big.source);
    try testing.expectEqual(@as(u32, 131_072), small.tokens);
    try testing.expectEqual(Source.launch_flag_clamped, small.source);
    try testing.expectEqual(State.decided, small.state);
    try testing.expect(std.mem.indexOf(u8, small.why(), "262144") != null and std.mem.indexOf(u8, small.why(), "131072") != null);
}

test "decide and confirm: a streamed bank decides at load from its grant; the stub has no number until then" {
    const pre = decide(.{ .model_max = 1_048_576, .memory_limit = 1_048_576, .runtime_limit = null, .runtime = .mlx_bank });
    try testing.expectEqual(State.at_load, pre.state);
    try testing.expect(pre.advertised() == null);
    try testing.expectEqual(Ask.auto, askOf(&pre));
    try testing.expectEqual(@as(u32, 1_048_576), pre.tokens);
    const got = confirm(pre, 262_144, "deepseek_v41: streamed bank at the 262144 rung");
    try testing.expectEqual(@as(?u32, 262_144), got.advertised());
    try testing.expectEqual(Source.runtime, got.source);
    try testing.expectEqual(@as(u32, 0), got.epoch);
    // A reload asks the bank for that number exactly, whatever memory reads then.
    try testing.expectEqual(Ask.exact, askOf(&got));
}

test "confirm: a runtime holding more keeps the record; less moves an auto record and refuses a per-model ctx_size" {
    const auto = decide(.{ .model_max = 1_048_576, .runtime_limit = 1_048_576, .runtime = .llama });
    try testing.expectEqual(@as(u32, 1_048_576), confirm(auto, 1_048_576, "").tokens);
    const fell = confirm(auto, 32_768, "llama: trained session refused");
    try testing.expectEqual(@as(u32, 32_768), fell.tokens);
    try testing.expectEqual(@as(u32, 1), fell.epoch);
    const floor = decide(.{ .model_ctx = 1024, .runtime_limit = 2048, .runtime = .llama });
    try testing.expectEqual(@as(u32, 1024), confirm(floor, 2048, "").tokens);
    const exact = decide(.{ .model_max = 1_048_576, .model_ctx = 500_000, .runtime_limit = null, .runtime = .mlx_bank });
    try testing.expectEqual(Ask.exact, askOf(&exact));
    try testing.expectEqual(State.unservable, confirm(exact, 262_144, "bank").state);
    const flag = decide(.{ .model_max = 1_048_576, .launch_ctx = 500_000, .runtime_limit = null, .runtime = .mlx_bank });
    try testing.expectEqual(Ask.at_most, askOf(&flag));
    const clamped = confirm(flag, 262_144, "bank");
    try testing.expectEqual(@as(u32, 262_144), clamped.tokens);
    try testing.expectEqual(Source.launch_flag_clamped, clamped.source);
}

test "begin: a reload under the same key serves the remembered record; a key change decides again and moves the epoch" {
    var slot: ServedContext = .{};
    const in: Inputs = .{ .model_max = 262_144, .memory_limit = 100_000, .key = 7 };
    slot = begin(&slot, in);
    try testing.expectEqual(@as(u32, 100_000), slot.tokens);
    try testing.expectEqual(@as(u32, 0), slot.epoch);
    // The reload reads more memory in use elsewhere: the record holds.
    var busy = in;
    busy.memory_limit = 30_000;
    slot = begin(&slot, busy);
    try testing.expectEqual(@as(u32, 100_000), slot.tokens);
    // A ctx_size edit is a new key: decided again, epoch + 1.
    var edited = in;
    edited.model_ctx = 65_536;
    edited.key = 8;
    slot = begin(&slot, edited);
    try testing.expectEqual(@as(u32, 65_536), slot.tokens);
    try testing.expectEqual(@as(u32, 1), slot.epoch);
    // The Neural Engine declined at load: the GPU decides, the epoch says so.
    var ane = edited;
    ane.runtime = .ane;
    ane.runtime_limit = 65_536;
    slot = begin(&slot, ane);
    var gpu = ane;
    gpu.runtime = .mlx;
    gpu.runtime_limit = 0;
    gpu.model_ctx = 0;
    gpu.declined = true;
    slot = begin(&slot, gpu);
    try testing.expectEqual(Runtime.mlx, slot.runtime);
    try testing.expectEqual(@as(u32, 2), slot.epoch);
}

test "keyOf: every launch flag and every per-model setting field but the live ones moves the key" {
    const Settings = @import("model_settings.zig").Override;
    const settingsKey = @import("model_settings_apply.zig").settingsKey;
    const base_key = keyOf("/m/a", settingsKey(.{}), .{});
    inline for (@typeInfo(Launch).@"struct".field_names) |name| {
        var l: Launch = .{};
        @field(l, name) +%= 1;
        try testing.expect(keyOf("/m/a", settingsKey(.{}), l) != base_key);
    }
    const one: Settings = .{
        .ctx_size = 1,
        .kv_quant = .dense,
        .mtp = true,
        .mtp_acceptance = .exact,
        .mtp_greedy_tail = true,
        .int8_prefill = true,
        .qwen4_w8a8 = .experts,
        .lm_head_mxfp8 = true,
        .ane = true,
        .stream_experts = .on,
        .engine = .mlx,
        .chat_template_kwargs = "{}",
        .tool_reminder = "again",
        .drafter = "off",
        .loopcd = "{}",
        .glp = "{\"path\":\"/v.gguf\"}",
        .config_overrides = "{}",
        .keep_resident = true,
        .prefix_cache_mem = 1,
    };
    inline for (@typeInfo(Settings).@"struct".field_names) |name| {
        var s: Settings = .{};
        @field(s, name) = @field(one, name);
        const live = comptime std.mem.eql(u8, name, "keep_resident") or std.mem.eql(u8, name, "prefix_cache_mem");
        try testing.expectEqual(!live, keyOf("/m/a", settingsKey(s), .{}) != base_key);
    }
    try testing.expect(keyOf("/m/b", settingsKey(.{}), .{}) != base_key);
}
