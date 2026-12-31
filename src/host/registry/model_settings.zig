//! Per-model settings (`~/.mlx-serve/model-settings.json`): a request alias, context size, KV
//! quant and MTP that follow the MODEL, applied at every load construction
//! site. Keyed by the model's absolute path (dir, or the `.gguf` file).
//! The app edits the file; the server owns applying it. A malformed file is
//! logged and treated as empty: a settings typo must never stop a load.
const std = @import("std");
const builtin = @import("builtin");
const env = @import("../../env.zig");
const kv_quant = @import("../../sdk/blocks/attention/kv_quant.zig");
const log = @import("../../sdk/util/log.zig");
const mtp_acceptance = @import("../../sdk/spec/mtp_acceptance.zig");
const generation = @import("../api/generation_settings.zig");
const engine_pick = @import("../../sdk/quant/gguf/engine_pick.zig");
const streamed = @import("../../sdk/weights/streamed.zig");
const gguf_files = @import("../../sdk/quant/gguf/files.zig");
const discovery = @import("discovery.zig");
const ablation_field = @import("../../sdk/request/ablation.zig");
const parseSizeArg = @import("../cli/cli.zig").parseSizeArg;

/// What can serve a model; the per-model `engine` setting (Model Settings' engine picker) and each
/// `/v1/models` row's `engines` use these names. No setting leaves the choice to the server.
pub const Engine = enum { mlx, ane, llama, splash };
pub const Qwen4Mode = @import("../../sdk/blocks/dit/w8a8.zig").Qwen4Mode;

/// A GGUF's engine by its model's setting.
pub const GgufChoice = struct {
    /// The embedded engine the setting forces.
    engine: ?engine_pick.Engine = null,
    /// The setting names an engine beside MLX, llama.cpp or Splash: `--mlx-gguf` does not claim the file.
    off_mlx: bool = false,
};

pub const Override = struct {
    ctx_size: ?u32 = null,
    kv_quant: ?kv_quant.KVQuantConfig = null,
    mtp: ?bool = null,
    mtp_acceptance: ?mtp_acceptance.Mode = null,
    mtp_greedy_tail: ?bool = null,
    /// LOSSY int8-activation prefill for 2-bit Prism packs (`qmm_int8`).
    int8_prefill: ?bool = null,
    qwen4_w8a8: ?Qwen4Mode = null,
    /// LOSSY: a dense bf16 head quantized to MXFP8 at load (`--lm-head-mxfp8`, on by default on integrated CUDA).
    lm_head_mxfp8: ?bool = null,
    /// Serve this model on the Neural Engine (`arch/ane_lm.zig`) instead of the GPU.
    ane: ?bool = null,
    /// Stream the routed experts from the pack as downloaded: `true`, or the slot rows per layer.
    stream_experts: ?streamed.Setting = null,
    /// The engine serving the model; outranks `ane` and, on a GGUF, `--engine`.
    engine: ?Engine = null,
    /// Extra template variables as a JSON object (vLLM/llama.cpp
    /// `chat_template_kwargs`), e.g. `{"preserve_thinking": true}`. Owned.
    chat_template_kwargs: ?[]const u8 = null,
    /// A JSON object deep-merged into the pack's `config.json` before it is parsed — this model's share of
    /// `--config-overrides` (the launch flag still wins a key both name): the per-model way to state a rope
    /// scaling the checkpoint does not carry. Owned.
    config_overrides: ?[]const u8 = null,
    /// The speculation sidecar: "off", "auto" (the pack's own `drafter/`) or an
    /// absolute path. Owned.
    drafter: ?[]const u8 = null,
    /// A looped model's LoopCD decoding, as its plugin's parse reads it: the entry's JSON value. Owned.
    loopcd: ?[]const u8 = null,
    /// A model's GLP vector as a JSON `{path, alpha?}` object, armed at load. Owned.
    glp: ?[]const u8 = null,
    /// Never picked by automatic eviction once loaded (resident caps, idle sweep, RAM preflight).
    keep_resident: ?bool = null,
    /// The hot prefix cache's byte budget; null = `--prefix-cache-mem`.
    prefix_cache_mem: ?u64 = null,

    pub fn isEmpty(o: Override) bool {
        return o.keep_resident == null and o.prefix_cache_mem == null and o.ctx_size == null and o.kv_quant == null and o.mtp == null and o.mtp_acceptance == null and
            o.mtp_greedy_tail == null and o.int8_prefill == null and o.qwen4_w8a8 == null and o.lm_head_mxfp8 == null and o.ane == null and o.stream_experts == null and o.engine == null and o.chat_template_kwargs == null and o.config_overrides == null and o.drafter == null and o.loopcd == null and o.glp == null;
    }

    /// Whether the model runs on the Neural Engine: the engine setting's choice, else the `ane` switch.
    pub fn aneChoice(o: Override) ?bool {
        return switch (o.engine orelse return o.ane) {
            .ane => true,
            .mlx, .splash => false,
            .llama => o.ane,
        };
    }

    /// Whether the model runs on Splash: `true` for `"splash"`, `false` when another engine is pinned, null for auto.
    pub fn splashChoice(o: Override) ?bool {
        return switch (o.engine orelse return null) {
            .splash => true,
            .mlx, .ane, .llama => false,
        };
    }

    /// What the setting says of a GGUF's engine.
    pub fn ggufChoice(o: Override) GgufChoice {
        return switch (o.engine orelse return .{}) {
            .llama => .{ .engine = .llama, .off_mlx = true },
            .splash => .{ .off_mlx = builtin.os.tag == .macos }, // elsewhere the setting means nothing
            .mlx, .ane => .{},
        };
    }

    pub fn deinit(o: *Override, alloc: std.mem.Allocator) void {
        if (o.chat_template_kwargs) |k| alloc.free(k);
        if (o.config_overrides) |c| alloc.free(c);
        if (o.drafter) |d| alloc.free(d);
        if (o.loopcd) |l| alloc.free(l);
        if (o.glp) |g| alloc.free(g);
        o.glp = null;
        o.chat_template_kwargs = null;
        o.config_overrides = null;
        o.drafter = null;
        o.loopcd = null;
    }
};

/// A registered model as the request path names it: the path it was registered at and the
/// real path the registry resolved then ("" when it could not), so a lookup does no I/O.
pub const ModelPath = struct {
    path: []const u8,
    real: []const u8 = "",
    /// Its other name, asked after the first: the `.gguf` its folder serves, or the folder it was discovered by.
    also: []const u8 = "",
    also_real: []const u8 = "",

    /// The names of the model `--model named`, whose registry entry is at `path`. The caller owns them.
    pub fn ofLaunch(alloc: std.mem.Allocator, io: std.Io, named: []const u8, path: []const u8) !ModelPath {
        const own = try alloc.dupe(u8, gguf_files.trimTrailingSlash(named));
        errdefer alloc.free(own);
        const other = ggufOf(alloc, io, own) orelse ModelPath{ .path = try alloc.dupe(u8, path), .real = discovery.realPathOrEmpty(io, alloc, path) };
        return .{ .path = own, .real = discovery.realPathOrEmpty(io, alloc, own), .also = other.path, .also_real = other.real };
    }

    pub fn dupe(self: ModelPath, arena: std.mem.Allocator) !ModelPath {
        return .{ .path = try arena.dupe(u8, self.path), .real = try arena.dupe(u8, self.real), .also = try arena.dupe(u8, self.also), .also_real = try arena.dupe(u8, self.also_real) };
    }

    pub fn deinit(self: ModelPath, alloc: std.mem.Allocator) void {
        for ([_][]const u8{ self.path, self.real, self.also, self.also_real }) |s| alloc.free(s);
    }
};

pub const RequestLimit = struct {
    max_concurrent: u32,
    queue: u32,
    queue_timeout_s: u32,

    fn fromValue(v: std.json.Value) ?RequestLimit {
        if (v != .object) return null;
        const max = uint(v.object.get("max_concurrent")) orelse return null;
        if (max == 0) return null;
        const timeout = uint(v.object.get("queue_timeout_s")) orelse 0;
        return .{
            .max_concurrent = max,
            .queue = uint(v.object.get("queue")) orelse max *| 4,
            .queue_timeout_s = if (timeout > 0) timeout else 120,
        };
    }

    fn uint(value: ?std.json.Value) ?u32 {
        const v = value orelse return null;
        return if (v == .integer) std.math.cast(u32, v.integer) else null;
    }
};

pub const Settings = struct {
    parsed: ?std.json.Parsed(std.json.Value) = null,

    pub fn deinit(self: *Settings) void {
        if (self.parsed) |*p| p.deinit();
        self.parsed = null;
    }

    /// The returned Override owns its strings (`deinit`).
    pub fn lookup(self: *const Settings, alloc: std.mem.Allocator, model_path: []const u8) Override {
        return fromValue(alloc, self.entry(model_path) orelse return .{});
    }

    /// The raw entry of `model_path`, borrowed from the parsed file.
    pub fn entry(self: *const Settings, model_path: []const u8) ?std.json.Value {
        const root = self.rootObject() orelse return null;
        const want = trimSlash(model_path);
        var it = root.iterator();
        while (it.next()) |kv| {
            if (std.mem.eql(u8, trimSlash(kv.key_ptr.*), want)) return kv.value_ptr.*;
        }
        return null;
    }

    /// The spelling `m`'s entry is keyed by: its own, else its real path (the app keys a
    /// folder reached through a symlink by the folder it resolves to), else its other name's.
    fn keyOf(self: *const Settings, m: ModelPath) []const u8 {
        for ([_][]const u8{ m.path, m.real, m.also, m.also_real }) |name| if (name.len > 0 and self.entry(name) != null) return name;
        return if (m.real.len == 0) m.path else m.real;
    }

    /// The model path whose `alias` is `name`; a name claimed twice goes to the
    /// lowest path. Borrowed from the parsed file.
    pub fn pathForAlias(self: *const Settings, name: []const u8) ?[]const u8 {
        const root = self.rootObject() orelse return null;
        var best: ?[]const u8 = null;
        var it = root.iterator();
        while (it.next()) |kv| {
            const a = aliasOf(kv.value_ptr.*) orelse continue;
            if (!std.mem.eql(u8, a, name)) continue;
            const p = trimSlash(kv.key_ptr.*);
            if (best == null or std.mem.lessThan(u8, p, best.?)) best = p;
        }
        return best;
    }

    /// The path of `model_path`'s saved GLP vector unless it is switched off (`"enabled": false`), borrowed from the
    /// parsed file.
    pub fn glpPath(self: *const Settings, model_path: []const u8) ?[]const u8 {
        const e = self.entry(model_path) orelse return null;
        if (e != .object) return null;
        const g = e.object.get("glp") orelse return null;
        if (g != .object) return null;
        if (g.object.get("enabled")) |on| if (on == .bool and !on.bool) return null;
        const path = g.object.get("path") orelse return null;
        return if (path == .string) path.string else null;
    }

    fn hasRequestLimits(self: *const Settings) bool {
        const root = self.rootObject() orelse return false;
        for (root.values()) |v| if (RequestLimit.fromValue(v) != null) return true;
        return false;
    }

    fn namesCacheMem(self: *const Settings) bool {
        const root = self.rootObject() orelse return false;
        for (root.values()) |v| if (v == .object and v.object.contains("prefix_cache_mem")) return true;
        return false;
    }

    /// The `prefix_cache_mem` of the entry `lookupPack` finds, null when nothing names one.
    fn cacheMem(self: *const Settings, model: ModelPath, gguf: ?ModelPath) error{ InvalidEntry, InvalidSize }!?u64 {
        const e = self.entry(self.keyOf(model)) orelse self.entry(self.keyOf(gguf orelse return null)) orelse return null;
        if (e != .object) return error.InvalidEntry;
        return cacheMemValue(e.object.get("prefix_cache_mem") orelse return null);
    }

    /// The valid alias set for `model_path`, borrowed from the parsed file.
    pub fn aliasForPath(self: *const Settings, model_path: []const u8) ?[]const u8 {
        return aliasOf(self.entry(model_path) orelse return null);
    }

    /// The `ctx_size` pinned for `model_path`; 0 when the file sets none or
    /// names it badly — the same parse rule `lookup` applies, on the folder's
    /// own key (a load's `.gguf`-file fallback lives in `lookupPack`).
    pub fn ctxSize(self: *const Settings, model_path: []const u8) u32 {
        const e = self.entry(model_path) orelse return 0;
        if (e != .object) return 0;
        const c = e.object.get("ctx_size") orelse return 0;
        return ctxSizeValue(c);
    }

    pub const Duplicate = struct { alias: []const u8, a: []const u8, b: []const u8 };

    /// The first alias that two model paths both claim, if any.
    pub fn duplicateAlias(self: *const Settings) ?Duplicate {
        const root = self.rootObject() orelse return null;
        const keys = root.keys();
        const vals = root.values();
        for (vals, 0..) |v, i| {
            const a = aliasOf(v) orelse continue;
            for (vals[i + 1 ..], keys[i + 1 ..]) |w, k| {
                const b = aliasOf(w) orelse continue;
                if (std.mem.eql(u8, a, b)) return .{ .alias = a, .a = trimSlash(keys[i]), .b = trimSlash(k) };
            }
        }
        return null;
    }

    fn rootObject(self: *const Settings) ?std.json.ObjectMap {
        const p = self.parsed orelse return null;
        return switch (p.value) {
            .object => |o| o,
            else => null,
        };
    }
};

/// An alias is a bare request name: `@` would route it to a LAN peer or a
/// provider, `/` reads as an org/repo id, and "mlx-serve" means the default.
pub fn validAlias(name: []const u8) bool {
    if (name.len == 0 or name.len > 128 or std.mem.eql(u8, name, "mlx-serve")) return false;
    for (name) |c| if (c <= ' ' or c == '@' or c == '/' or c == '"' or c == '\\' or c == 0x7f) return false;
    return true;
}

fn aliasOf(v: std.json.Value) ?[]const u8 {
    if (v != .object) return null;
    const a = v.object.get("alias") orelse return null;
    if (a != .string or !validAlias(a.string)) return null;
    return a.string;
}

fn trimSlash(p: []const u8) []const u8 {
    var s = p;
    while (s.len > 1 and s[s.len - 1] == '/') s = s[0 .. s.len - 1];
    return s;
}

/// The `ctx_size` a JSON value pins; 0 when it is absent, not an integer, or
/// outside a positive u32 — the one parse rule every reader shares.
fn ctxSizeValue(c: std.json.Value) u32 {
    return switch (c) {
        .integer => |i| if (i > 0 and i <= std.math.maxInt(u32)) @intCast(i) else 0,
        else => 0,
    };
}

fn cacheMemValue(v: std.json.Value) error{InvalidSize}!?u64 {
    return switch (v) {
        .null => null,
        .string => |s| try parseSizeArg(s),
        else => error.InvalidSize,
    };
}

fn fromValue(alloc: std.mem.Allocator, v: std.json.Value) Override {
    const obj = switch (v) {
        .object => |o| o,
        else => return .{},
    };
    var o: Override = .{};
    if (obj.get("ctx_size")) |c| {
        const pin = ctxSizeValue(c);
        if (pin > 0) o.ctx_size = pin;
    }
    if (obj.get("kv_quant")) |k| o.kv_quant = kv_quant.KVQuantConfig.fromJsonValue(k);
    if (obj.get("mtp")) |m| switch (m) {
        .bool => |b| o.mtp = b,
        else => {},
    };
    if (obj.get("mtp_acceptance")) |a| switch (a) {
        .string => |name| o.mtp_acceptance = mtp_acceptance.fromName(name),
        else => {},
    };
    if (obj.get("int8_prefill")) |m| switch (m) {
        .bool => |b| o.int8_prefill = b,
        else => {},
    };
    if (obj.get("qwen4_w8a8")) |m| switch (m) {
        .string => |name| o.qwen4_w8a8 = std.meta.stringToEnum(Qwen4Mode, name),
        else => {},
    };
    if (obj.get("lm_head_mxfp8")) |m| switch (m) {
        .bool => |b| o.lm_head_mxfp8 = b,
        else => {},
    };
    if (obj.get("ane")) |m| switch (m) {
        .bool => |b| o.ane = b,
        else => {},
    };
    if (obj.get("keep_resident")) |m| switch (m) {
        .bool => |b| o.keep_resident = b,
        else => {},
    };
    if (obj.get("prefix_cache_mem")) |m| o.prefix_cache_mem = cacheMemValue(m) catch null;
    if (obj.get("stream_experts")) |se| o.stream_experts = streamed.Setting.of(se);
    if (obj.get("engine")) |e| if (e == .string) {
        o.engine = std.meta.stringToEnum(Engine, e.string);
    };
    if (obj.get("mtp_greedy_tail")) |g| switch (g) {
        .bool => |b| o.mtp_greedy_tail = b,
        else => {},
    };
    if (obj.get("drafter")) |d| if (d == .string) {
        const name = d.string;
        if (std.mem.eql(u8, name, "off") or std.mem.eql(u8, name, "auto") or std.fs.path.isAbsolute(name))
            o.drafter = alloc.dupe(u8, name) catch null;
    };
    if (obj.get("chat_template_kwargs")) |k| if (k == .object) {
        o.chat_template_kwargs = std.json.Stringify.valueAlloc(alloc, k, .{}) catch null;
    };
    // An object that names nothing overrides nothing, so it reads as unset.
    if (obj.get("config_overrides")) |c| if (c == .object and c.object.count() > 0) {
        o.config_overrides = std.json.Stringify.valueAlloc(alloc, c, .{}) catch null;
    };
    if (obj.get("loopcd")) |l| o.loopcd = std.json.Stringify.valueAlloc(alloc, l, .{}) catch null;
    if (obj.get("glp")) |value| {
        if (value == .object) o.glp = std.json.Stringify.valueAlloc(alloc, value, .{}) catch null;
    }
    return o;
}

/// A model entry's generation rules: its `generation_defaults`, plus the `enable_thinking` /
/// `reasoning_effort` of its `chat_template_kwargs` where no rule names them.
fn generationProfile(obj: std.json.ObjectMap) generation.Profile {
    var p = if (obj.get("generation_defaults")) |v| generation.parseProfile(v) catch |err| blk: {
        log.warn("[model-settings] generation_defaults ignored ({s})\n", .{@errorName(err)});
        break :blk generation.Profile{};
    } else generation.Profile{};
    const kw = obj.get("chat_template_kwargs") orelse return p;
    if (kw != .object) return p;
    if (p.rules.get(.enable_thinking) == null) if (kw.object.get("enable_thinking")) |v| if (v == .bool)
        p.set(.enable_thinking, .{ .boolean = v.bool }, false);
    if (p.rules.get(.reasoning_effort) == null) if (kw.object.get("reasoning_effort")) |v| if (v == .string)
        if (std.meta.stringToEnum(generation.Effort, v.string)) |e| p.set(.reasoning_effort, .{ .effort = e }, false);
    return p;
}

pub fn parse(alloc: std.mem.Allocator, body: []const u8) !Settings {
    return .{ .parsed = try std.json.parseFromSlice(std.json.Value, alloc, body, .{}) };
}

/// Missing file = empty. Unreadable or malformed = empty, logged.
pub fn load(alloc: std.mem.Allocator, io: std.Io, path: []const u8) Settings {
    return read(alloc, io, path) catch |err| {
        log.warn("[model-settings] {s}: unreadable ({s}), ignored\n", .{ path, @errorName(err) });
        return .{};
    };
}

/// `load`, with an unreadable file as the error.
fn read(alloc: std.mem.Allocator, io: std.Io, path: []const u8) !Settings {
    const body = std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(1 << 20)) catch |err|
        return if (err == error.FileNotFound) .{} else err;
    defer alloc.free(body);
    var s = parse(alloc, body) catch |err| {
        log.warn("[model-settings] {s}: malformed ({s}), ignored\n", .{ path, @errorName(err) });
        return .{};
    };
    if (s.rootObject() == null) {
        log.warn("[model-settings] {s}: malformed (not an object), ignored\n", .{path});
        s.deinit();
    }
    return s;
}

pub fn defaultPath(buf: []u8) []const u8 {
    return homeFile(buf, "model-settings.json");
}

/// `~/.mlx-serve/<name>`; "" when it does not fit `buf`.
pub fn homeFile(buf: []u8, name: []const u8) []const u8 {
    const home = std.mem.span(env.get(.HOME) orelse "/tmp");
    return std.fmt.bufPrint(buf, "{s}/.mlx-serve/{s}", .{ home, name }) catch "";
}

/// A model's `ablation` setting as the request path reads it: the profile name copied out of the parse (the next
/// refresh frees that), or why an entry that is there cannot be read.
pub const AblationSetting = union(enum) {
    none,
    set: Set,
    malformed: Msg,

    pub const Set = struct {
        name_buf: [128]u8 = undefined,
        name_len: usize = 0,
        strength: f32 = 1,
        /// Null is `isolated`. Only a setting may choose `shared` (`ablation.Prefix`): the operator owns the file.
        prefix: ?ablation_field.Prefix = null,

        pub fn field(self: *const Set) ablation_field.Field {
            return .{ .profile = self.name_buf[0..self.name_len], .strength = self.strength, .prefix = self.prefix };
        }
    };

    pub const Msg = struct {
        buf: [160]u8 = undefined,
        len: usize = 0,

        pub fn text(self: *const Msg) []const u8 {
            return self.buf[0..self.len];
        }
    };

    /// A setting's `ablation` object: what a request names (`profile`, `strength`) plus `prefix_cache`.
    pub fn fromJson(v: std.json.Value) AblationSetting {
        var tmp: [96]u8 = undefined;
        const why: []const u8 = switch (ablation_field.parseField(v, &tmp, .{ .prefix_cache = true })) {
            .ok => |f| if (f.profile.len <= (Set{}).name_buf.len) {
                var set: Set = .{ .strength = f.strength, .prefix = f.prefix, .name_len = f.profile.len };
                @memcpy(set.name_buf[0..f.profile.len], f.profile);
                return .{ .set = set };
            } else "ablation.profile is too long",
            .bad => |m| m,
        };
        return malformedOf(why);
    }

    fn malformedOf(why: []const u8) AblationSetting {
        var msg: Msg = .{};
        msg.len = @min(why.len, msg.buf.len);
        @memcpy(msg.buf[0..msg.len], why[0..msg.len]);
        return .{ .malformed = msg };
    }
};

/// The parsed file kept for the request path: re-stats at most once per
/// `recheck_ms` and re-parses only when size, mtime or inode moved (the app
/// saves atomically, so a save is a new inode).
pub const Cache = struct {
    path: []const u8,
    /// Owns every parse; set with `path`. Null (or an empty path) = never reads.
    alloc: ?std.mem.Allocator = null,
    recheck_ms: i64 = 1000,
    mutex: std.Io.Mutex = .init,
    settings: Settings = .{},
    stamp: ?Stamp = null,
    /// The file is there and cannot be read (logged): what it said last stands, and the next look tries again.
    unreadable: bool = false,
    /// Counts the versions of the file taken over.
    parses: u32 = 0,
    checked_ms: std.atomic.Value(i64) = .init(-1),
    has_request_limits: std.atomic.Value(bool) = .init(false),
    /// The file has named a `prefix_cache_mem`. Never cleared: taking the key back is an edit to follow too.
    names_cache_mem: std.atomic.Value(bool) = .init(false),

    const Stamp = struct { size: u64, mtime: i96, inode: u64 };

    pub fn deinit(self: *Cache) void {
        self.settings.deinit();
    }

    /// The model path answering to `name`, copied into `buf`.
    pub fn pathForAlias(self: *Cache, io: std.Io, name: []const u8, buf: []u8) ?[]const u8 {
        if (!validAlias(name)) return null;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.refresh(io);
        return copyInto(buf, self.settings.pathForAlias(name));
    }

    /// The alias of `model`, copied into `buf`.
    pub fn aliasForPath(self: *Cache, io: std.Io, model: ModelPath, buf: []u8) ?[]const u8 {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.refresh(io);
        return copyInto(buf, self.settings.aliasForPath(self.settings.keyOf(model)));
    }

    /// The path of `model`'s saved, enabled GLP vector, copied into `buf`.
    pub fn glpPathFor(self: *Cache, io: std.Io, model: ModelPath, buf: []u8) ?[]const u8 {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.refresh(io);
        return copyInto(buf, self.settings.glpPath(self.settings.keyOf(model)));
    }

    pub fn requestLimit(self: *Cache, io: std.Io, model: ModelPath) ?RequestLimit {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.refresh(io);
        return RequestLimit.fromValue(self.settings.entry(self.settings.keyOf(model)) orelse return null);
    }

    /// The `ctx_size` pinned for `model`, 0 when none: the window a load
    /// will enforce (`served_context.zig` decides with it), for a row that must
    /// advertise it before the model is resident.
    pub fn ctxSizeFor(self: *Cache, io: std.Io, model: ModelPath) u32 {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.refresh(io);
        return self.settings.ctxSize(self.settings.keyOf(model));
    }

    /// `model`'s whole entry, as a load reads it (`lookupModel`), from the kept file; the caller owns it.
    pub fn overrideFor(self: *Cache, io: std.Io, alloc: std.mem.Allocator, model: ModelPath) Override {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.refresh(io);
        return lookupModel(&self.settings, alloc, io, model);
    }

    pub const CacheMemEdit = struct { bytes: ?u64 };

    /// A loaded model's `prefix_cache_mem` when the file changed since `seen` (`parses`), under the names its load
    /// remembered, so no path is resolved here. Null keeps what the caller has: nothing new, a malformed file or a value
    /// that is no size (both logged).
    pub fn cacheMemEdit(self: *Cache, io: std.Io, model: ModelPath, gguf: ?ModelPath, seen: *u32) ?CacheMemEdit {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.refresh(io);
        if (seen.* == self.parses) return null;
        seen.* = self.parses;
        if (self.settings.parsed == null and self.stamp != null) return null;
        return .{ .bytes = self.settings.cacheMem(model, gguf) catch |err| {
            log.warn("[model-settings] {s}: prefix_cache_mem not applied ({s}), the loaded model keeps its budget; a size reads \"24GB\"\n", .{ model.path, @errorName(err) });
            return null;
        } };
    }

    /// The generation rules of `model`'s entry; null reads the whole file as one
    /// profile (`generation-settings.json`). Read per request, so an edit applies to the next one.
    pub fn generationDefaults(self: *Cache, io: std.Io, model: ?ModelPath) generation.Profile {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.refresh(io);
        const parsed = self.settings.parsed orelse return .{};
        const m = model orelse return generation.parseProfile(parsed.value) catch |err| {
            log.warn("[generation-settings] {s} ignored ({s})\n", .{ self.path, @errorName(err) });
            return .{};
        };
        const e = self.settings.entry(self.settings.keyOf(m)) orelse return .{};
        return if (e == .object) generationProfile(e.object) else .{};
    }

    /// `model`'s `ablation` setting (`api/ablation.zig` resolves it), under its path or the registry's real path for a
    /// symlinked folder (`keyOf`). Read per request, so an edit applies to the next one.
    pub fn ablationSetting(self: *Cache, io: std.Io, model: ModelPath) AblationSetting {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.refresh(io);
        const e = self.settings.entry(self.settings.keyOf(model)) orelse return .none;
        if (e != .object) return .none;
        const v = e.object.get("ablation") orelse return .none;
        return if (v == .null) .none else AblationSetting.fromJson(v);
    }

    /// `parses`, for a caller holding another lock.
    pub fn version(self: *const Cache) u32 {
        return @atomicLoad(u32, &self.parses, .acquire);
    }

    /// Re-read the file if it changed; lookups call it, and a caller that must
    /// not do I/O later (under another lock) can call it first.
    pub fn refreshNow(self: *Cache, io: std.Io) void {
        if (self.fresh(std.Io.Timestamp.now(io, .boot).toMilliseconds())) return;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.refresh(io);
    }

    fn fresh(self: *const Cache, now: i64) bool {
        const checked = self.checked_ms.load(.acquire);
        return checked >= 0 and now - checked < self.recheck_ms;
    }

    fn refresh(self: *Cache, io: std.Io) void {
        const alloc = self.alloc orelse return;
        if (self.path.len == 0) return;
        const now = std.Io.Timestamp.now(io, .boot).toMilliseconds();
        if (self.fresh(now)) return;
        // Lock-free readers must see the new limits before they see this check.
        defer self.checked_ms.store(now, .release);
        const stamp: ?Stamp = if (std.Io.Dir.cwd().statFile(io, self.path, .{})) |st|
            .{ .size = st.size, .mtime = st.mtime.nanoseconds, .inode = @intCast(st.inode) }
        else |err| if (err == error.FileNotFound) null else return self.keepLast(err);
        const changed = !std.meta.eql(stamp, self.stamp);
        const next: Settings = if (changed) read(alloc, io, self.path) catch |err| return self.keepLast(err) else .{};
        self.unreadable = false;
        if (!changed) return;
        self.stamp = stamp;
        _ = @atomicRmw(u32, &self.parses, .Add, 1, .release);
        self.settings.deinit();
        self.settings = next;
        self.has_request_limits.store(self.settings.hasRequestLimits(), .release);
        if (self.settings.namesCacheMem()) self.names_cache_mem.store(true, .release);
        if (self.settings.duplicateAlias()) |d|
            log.warn("[model-settings] alias \"{s}\" claimed by {s} and {s}; the lower path wins\n", .{ d.alias, d.a, d.b });
    }

    fn keepLast(self: *Cache, err: anyerror) void {
        if (!self.unreadable) log.warn("[model-settings] {s}: unreadable ({s}), its last version stands\n", .{ self.path, @errorName(err) });
        self.unreadable = true;
    }

    fn copyInto(buf: []u8, s: ?[]const u8) ?[]const u8 {
        const v = s orelse return null;
        if (v.len > buf.len) return null;
        @memcpy(buf[0..v.len], v);
        return buf[0..v.len];
    }
};

/// `ggufChoice` of `model_path`'s setting, read without the load log (main.zig's GGUF route).
pub fn ggufChoiceFor(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8) GgufChoice {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    var s = load(alloc, io, defaultPath(&buf));
    defer s.deinit();
    var o = lookupPack(&s, alloc, io, model_path);
    defer o.deinit(alloc);
    return o.ggufChoice();
}

/// `model_path`'s entry, the one lookup a load makes: its own key, else its real path's (a folder or file reached
/// through a symlink); a GGUF pack, registered by its folder, also answers to the `.gguf` the folder serves (the app
/// keys a GGUF by its file), under that spelling or its real path. The model's own key wins.
pub fn lookupPack(s: *const Settings, alloc: std.mem.Allocator, io: std.Io, model_path: []const u8) Override {
    if (s.entry(model_path) != null) return s.lookup(alloc, model_path);
    if (!std.fs.path.isAbsolute(model_path)) return .{};
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const real = buf[0 .. std.Io.Dir.realPathFileAbsolute(io, model_path, &buf) catch return .{}];
    if (s.entry(real) != null) return s.lookup(alloc, real);
    const file = ggufOf(alloc, io, model_path) orelse return .{};
    defer file.deinit(alloc);
    return s.lookup(alloc, s.keyOf(file));
}

/// The entry of a registered `model` under any of its names, else as `lookupPack` finds it.
pub fn lookupModel(s: *const Settings, alloc: std.mem.Allocator, io: std.Io, model: ModelPath) Override {
    const key = s.keyOf(model);
    return if (s.entry(key) != null) s.lookup(alloc, key) else lookupPack(s, alloc, io, model.path);
}

/// The `.gguf` a pack registered by its folder serves; null for any other model. The caller owns it.
pub fn ggufOf(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8) ?ModelPath {
    if (std.mem.endsWith(u8, model_path, ".gguf")) return null;
    const file = gguf_files.resolveGgufFile(io, alloc, model_path) catch return null;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const real = buf[0 .. std.Io.Dir.realPathFileAbsolute(io, file, &buf) catch 0];
    return .{ .path = file, .real = alloc.dupe(u8, real) catch "" };
}

/// The one call load sites make: read the default file, look the model up, log
/// a hit. The caller owns the result (`Override.deinit`).
pub fn overrideFor(alloc: std.mem.Allocator, io: std.Io, model: ModelPath) Override {
    const model_path = model.path;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    var s = load(alloc, io, defaultPath(&buf));
    defer s.deinit();
    var o = lookupModel(&s, alloc, io, model);
    if (o.drafter) |d| if (std.fs.path.isAbsolute(d)) {
        var cfg_buf: [std.fs.max_path_bytes]u8 = undefined;
        const cfg = std.fmt.bufPrint(&cfg_buf, "{s}/config.json", .{d}) catch "";
        std.Io.Dir.cwd().access(io, cfg, .{}) catch {
            log.warn("[model-settings] {s}: drafter {s} has no config.json, using auto\n", .{ model_path, d });
            alloc.free(d);
            o.drafter = null;
        };
    };
    var rows_buf: [16]u8 = undefined;
    var mem_buf: [24]u8 = undefined;
    if (!o.isEmpty()) log.info("[model-settings] {s}: ctx={d} kv={s} mtp={s} accept={s} greedy_tail={s} int8={s} lm_head_mxfp8={s} ane={s} stream_experts={s} engine={s} drafter={s} kwargs={s} cfg={s} loopcd={s} keep_resident={s} prefix_cache_mem={s}\n", .{
        model_path,
        o.ctx_size orelse 0,
        if (o.kv_quant) |k| k.wireName() else "default",
        if (o.mtp) |m| (if (m) "on" else "off") else "default",
        if (o.mtp_acceptance) |a| mtp_acceptance.name(a) else "default",
        if (o.mtp_greedy_tail) |g| (if (g) "on" else "off") else "default",
        if (o.int8_prefill) |b| (if (b) "on" else "off") else "default",
        if (o.lm_head_mxfp8) |b| (if (b) "on" else "off") else "default",
        if (o.ane) |b| (if (b) "on" else "off") else "default",
        if (o.stream_experts) |x| switch (x) {
            .on => "on",
            .rows => |n| std.fmt.bufPrint(&rows_buf, "{d} rows", .{n}) catch "on",
        } else "off",
        if (o.engine) |e| @tagName(e) else "auto",
        o.drafter orelse "auto",
        o.chat_template_kwargs orelse "none",
        o.config_overrides orelse "none",
        o.loopcd orelse "off",
        if (o.keep_resident orelse false) "on" else "off",
        if (o.prefix_cache_mem) |b| std.fmt.bufPrint(&mem_buf, "{d}MB", .{b >> 20}) catch "set" else "default",
    });
    return o;
}

/// `model_path`'s entry as an `Override`, without the load log: the one read a parse or a fingerprint makes.
/// The caller owns it (`Override.deinit`).
pub fn settingsForPack(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8) Override {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    var s = load(alloc, io, defaultPath(&buf));
    defer s.deinit();
    return lookupPack(&s, alloc, io, model_path);
}

/// The pack's `config_overrides` document, deep-merged into its `config.json` where a parse reads it; null when
/// the model names none. The caller owns the text (`alloc`).
pub fn configOverridesFor(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8) ?[]const u8 {
    var o = settingsForPack(alloc, io, model_path);
    const ov = o.config_overrides;
    o.config_overrides = null;
    o.deinit(alloc);
    return ov;
}

test "model_settings: parse + lookup with and without trailing slash" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a/": {"ctx_size": 65536, "kv_quant": "8", "mtp": false}, "/m/b": {"kv_quant": 4}}
    );
    defer s.deinit();
    const t = std.testing.allocator;
    const a = s.lookup(t, "/m/a");
    try std.testing.expectEqual(@as(?u32, 65536), a.ctx_size);
    try std.testing.expectEqual(@as(u8, 8), a.kv_quant.?.bits);
    try std.testing.expectEqual(@as(?bool, false), a.mtp);
    const b = s.lookup(t, "/m/b/");
    try std.testing.expectEqual(@as(?u32, null), b.ctx_size);
    try std.testing.expectEqual(@as(u8, 4), b.kv_quant.?.bits);
    try std.testing.expectEqual(@as(?bool, null), b.mtp);
    try std.testing.expect(s.lookup(t, "/m/c").isEmpty());
}

test "glpPath: a saved vector's path unless switched off; none for a malformed or a missing one" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"glp": {"path": "/v/a.gguf", "alpha": 0.5}}, "/m/b": {"glp": {"path": "/v/b.gguf", "enabled": false}},
        \\ "/m/c": {"glp": "/v/c.gguf"}, "/m/d": {"glp": {"alpha": 1}}, "/m/e": {"ctx_size": 8}}
    );
    defer s.deinit();
    try std.testing.expectEqualStrings("/v/a.gguf", s.glpPath("/m/a/").?);
    for ([_][]const u8{ "/m/b", "/m/c", "/m/d", "/m/e", "/m/none" }) |m| try std.testing.expect(s.glpPath(m) == null);
}

test "model_settings: sym8gs16 aliases parse to sym_i8 while numeric/string 8 stays affine" {
    var s = try parse(std.testing.allocator,
        \\{"/m/s1": {"kv_quant": "sym8gs16"}, "/m/s2": {"kv_quant": "sym8"}, "/m/s3": {"kv_quant": "sym_i8"}, "/m/a8": {"kv_quant": "8"}}
    );
    defer s.deinit();
    const t = std.testing.allocator;
    for ([_][]const u8{ "/m/s1", "/m/s2", "/m/s3" }) |p| {
        const got = s.lookup(t, p).kv_quant.?;
        try std.testing.expectEqual(kv_quant.KVQuantConfig.symI8(), got);
        try std.testing.expectEqualStrings("sym8gs16", got.wireName());
    }
    try std.testing.expectEqual(kv_quant.KVQuantConfig.affine(8), s.lookup(t, "/m/a8").kv_quant.?);
}

test "ctxSize: the pin; 0 for absent, zero, non-integer, over-u32, or a non-object entry" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"ctx_size": 65536}, "/m/b": {"ctx_size": 0}, "/m/c": {"ctx_size": "big"}, "/m/d": 3, "/m/e": {"ctx_size": -1}, "/m/f": {"ctx_size": 99999999999}}
    );
    defer s.deinit();
    const t = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 65536), s.ctxSize("/m/a"));
    try std.testing.expectEqual(@as(u32, 65536), s.ctxSize("/m/a/"));
    try std.testing.expectEqual(@as(u32, 0), s.ctxSize("/m/b"));
    try std.testing.expectEqual(@as(u32, 0), s.ctxSize("/m/c"));
    try std.testing.expectEqual(@as(u32, 0), s.ctxSize("/m/d"));
    try std.testing.expectEqual(@as(u32, 0), s.ctxSize("/m/e"));
    try std.testing.expectEqual(@as(u32, 0), s.ctxSize("/m/f")); // past maxInt(u32)
    try std.testing.expectEqual(@as(u32, 0), s.ctxSize("/m/none"));
    // The request-path Cache with an empty path: answers from the held settings, never reads a file.
    var cache: Cache = .{ .path = "", .settings = try parse(t,
        \\{"/m/p": {"ctx_size": 262144}}
    ) };
    defer cache.deinit();
    const io = std.Io.Threaded.global_single_threaded.io();
    try std.testing.expectEqual(@as(u32, 262144), cache.ctxSizeFor(io, .{ .path = "/m/p" }));
    try std.testing.expectEqual(@as(u32, 0), cache.ctxSizeFor(io, .{ .path = "/m/gone" }));
}

test "model_settings: a GGUF folder answers to the key of the .gguf it serves, by its spelling or real path" {
    const t = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "real/pack");
    try tmp.dir.writeFile(io, .{ .sub_path = "real/pack/m.gguf", .data = "GGUF" });
    try tmp.dir.symLink(io, "real/pack", "link", .{ .is_directory = true });
    var rbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = rbuf[0..try tmp.dir.realPath(io, &rbuf)];
    const link = try std.fs.path.join(t, &.{ root, "link" });
    defer t.free(link);
    const json = try std.fmt.allocPrint(t, "{{\"{s}/real/pack/m.gguf\": {{\"ctx_size\": 393216}}}}", .{root});
    defer t.free(json);
    var s = try parse(t, json);
    defer s.deinit();
    // The scan registers the pack by its symlinked folder; the app keyed the real .gguf.
    try std.testing.expectEqual(@as(?u32, 393216), lookupPack(&s, t, io, link).ctx_size);
    const both = try std.fmt.allocPrint(t, "{{\"{s}\": {{\"ctx_size\": 65536}}, \"{s}/real/pack/m.gguf\": {{\"ctx_size\": 393216}}}}", .{ link, root });
    defer t.free(both);
    var s2 = try parse(t, both);
    defer s2.deinit();
    try std.testing.expectEqual(@as(?u32, 65536), lookupPack(&s2, t, io, link).ctx_size);
    // A folder with no GGUF has no fallback.
    try tmp.dir.createDirPath(io, "mlx");
    const mlx = try std.fs.path.join(t, &.{ root, "mlx" });
    defer t.free(mlx);
    try std.testing.expect(lookupPack(&s, t, io, mlx).isEmpty());
}

test "model_settings: a folder reached through a symlink answers to its real path's key; its own key wins" {
    const t = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "real/m");
    try tmp.dir.symLink(io, "real/m", "link", .{ .is_directory = true });
    var rbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = rbuf[0..try tmp.dir.realPath(io, &rbuf)];
    const link = try std.fs.path.join(t, &.{ root, "link" });
    defer t.free(link);
    const json = try std.fmt.allocPrint(t, "{{\"{s}/real/m\": {{\"ctx_size\": 4096}}}}", .{root});
    defer t.free(json);
    var s = try parse(t, json);
    defer s.deinit();
    try std.testing.expectEqual(@as(?u32, 4096), lookupPack(&s, t, io, link).ctx_size);
    const both = try std.fmt.allocPrint(t, "{{\"{s}/real/m\": {{\"ctx_size\": 4096}}, \"{s}\": {{\"ctx_size\": 8192}}}}", .{ root, link });
    defer t.free(both);
    var s2 = try parse(t, both);
    defer s2.deinit();
    try std.testing.expectEqual(@as(?u32, 8192), lookupPack(&s2, t, io, link).ctx_size);
}

test "model_settings: the request-path lookups read a model's stored real path, never an empty one" {
    const t = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var c: Cache = .{ .path = "", .settings = try parse(t,
        \\{"/vol/m": {"ctx_size": 4096, "alias": "linky",
        \\  "generation_defaults": {"max_tokens": {"value": 3, "ignore_client": true}}},
        \\ "/link/own": {"ctx_size": 8192}, "/vol/own": {"ctx_size": 4096}, "": {"ctx_size": 1}}
    ) };
    defer c.deinit();
    var buf: [64]u8 = undefined;
    const linked: ModelPath = .{ .path = "/models/t/linked", .real = "/vol/m" };
    try std.testing.expectEqual(@as(u32, 4096), c.ctxSizeFor(io, linked));
    try std.testing.expectEqualStrings("linky", c.aliasForPath(io, linked, &buf).?);
    try std.testing.expectEqual(@as(u32, 3), c.generationDefaults(io, linked).resolve(u32, .max_tokens, 32, 0));
    try std.testing.expectEqual(@as(u32, 8192), c.ctxSizeFor(io, .{ .path = "/link/own", .real = "/vol/own" }));
    try std.testing.expectEqual(@as(u32, 0), c.ctxSizeFor(io, .{ .path = "/models/t/unresolved" }));
}

test "model_settings: a model's ablation setting is read per request, its name copied, a bad one named" {
    const t = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var rbuf: [std.fs.max_path_bytes]u8 = undefined;
    const root = rbuf[0..try tmp.dir.realPath(io, &rbuf)];
    const path = try std.fs.path.join(t, &.{ root, "model-settings.json" });
    defer t.free(path);
    var c: Cache = .{ .path = path, .alloc = t, .recheck_ms = 0 };
    defer c.deinit();
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data =
        \\{"/m/a": {"ablation": {"profile": "pc1", "strength": 0.5, "prefix_cache": "shared"}},
        \\ "/m/b": {"ablation": null}, "/m/c": {"ablation": {"strength": 1}}, "/m/d": {"alias": "d"}}
    });
    const a = c.ablationSetting(io, .{ .path = "/m/a/" });
    try std.testing.expectEqualStrings("pc1", a.set.field().profile);
    try std.testing.expectEqual(@as(f32, 0.5), a.set.strength);
    try std.testing.expectEqual(@as(?ablation_field.Prefix, .shared), a.set.prefix);
    // A model registered through a symlink: the app keys the entry by its real path.
    try std.testing.expectEqualStrings("pc1", c.ablationSetting(io, .{ .path = "/m/link", .real = "/m/a" }).set.field().profile);
    try std.testing.expect(c.ablationSetting(io, .{ .path = "/m/b" }) == .none);
    try std.testing.expect(c.ablationSetting(io, .{ .path = "/m/d" }) == .none);
    try std.testing.expect(c.ablationSetting(io, .{ .path = "/m/none" }) == .none);
    const bad = c.ablationSetting(io, .{ .path = "/m/c" });
    try std.testing.expect(std.mem.indexOf(u8, bad.malformed.text(), "profile is required") != null);
}

test "model_settings: entry is the model's raw object, keys the Override does not read included" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a/": {"ctx_size": 65536, "numeric_tier": "stock"}, "/m/b": 3}
    );
    defer s.deinit();
    try std.testing.expectEqualStrings("stock", s.entry("/m/a").?.object.get("numeric_tier").?.string);
    try std.testing.expectEqual(@as(i64, 3), s.entry("/m/b/").?.integer);
    try std.testing.expect(s.entry("/m/c") == null);
}

test "model_settings: chat_template_kwargs is an object carried verbatim, anything else is unset" {
    const t = std.testing.allocator;
    var s = try parse(t,
        \\{"/m/a": {"chat_template_kwargs": {"preserve_thinking": true, "x": [1]}}, "/m/b": {"chat_template_kwargs": "yes"},
        \\ "/m/c": {"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "high"}}}
    );
    defer s.deinit();
    var a = s.lookup(t, "/m/a");
    defer a.deinit(t);
    try std.testing.expectEqualStrings("{\"preserve_thinking\":true,\"x\":[1]}", a.chat_template_kwargs.?);
    try std.testing.expect(s.lookup(t, "/m/b").isEmpty());
}

test "model_settings: config_overrides is a JSON object carried verbatim; anything else is unset" {
    const t = std.testing.allocator;
    var s = try parse(t,
        \\{"/m/a": {"config_overrides": {"text_config":{"rope_parameters":{"rope_type":"yarn","factor":4}}}},
        \\ "/m/b": {"config_overrides": "yarn"}, "/m/c": {"config_overrides": [1]},
        \\ "/m/d": {"config_overrides": {}}, "/m/e": {"config_overrides": {"max_position_embeddings": 1048576}}}
    );
    defer s.deinit();
    var a = s.lookup(t, "/m/a");
    defer a.deinit(t);
    var doc = try std.json.parseFromSlice(std.json.Value, t, a.config_overrides.?, .{});
    defer doc.deinit();
    try std.testing.expectEqualStrings("yarn", doc.value.object.get("text_config").?.object.get("rope_parameters").?.object.get("rope_type").?.string);
    try std.testing.expect(!a.isEmpty());
    var e = s.lookup(t, "/m/e");
    defer e.deinit(t);
    try std.testing.expectEqualStrings("{\"max_position_embeddings\":1048576}", e.config_overrides.?);
    // A non-object and an object that names nothing both override nothing.
    for ([_][]const u8{ "/m/b", "/m/c", "/m/d" }) |p| {
        var o = s.lookup(t, p);
        defer o.deinit(t);
        try std.testing.expectEqual(@as(?[]const u8, null), o.config_overrides);
        try std.testing.expect(o.isEmpty());
    }
}

test "model_settings: generation rules re-read per request; kwargs thinking keys fill rules the entry leaves unset" {
    const t = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    const path = try std.fs.path.join(t, &.{ dir, "model-settings.json" });
    defer t.free(path);
    var c: Cache = .{ .path = path, .alloc = t, .recheck_ms = 0 };
    defer c.deinit();
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data =
        \\{"/m/a/": {"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "high"},
        \\  "generation_defaults": {"reasoning_effort": {"value": "low", "ignore_client": true}}}}
    });
    var p = c.generationDefaults(io, .{ .path = "/m/a" });
    try std.testing.expectEqual(true, p.value(bool, .enable_thinking).?);
    try std.testing.expectEqual(generation.Effort.low, p.value(generation.Effort, .reasoning_effort).?);
    try std.testing.expect(p.forced(.reasoning_effort));
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data =
        \\{"/m/a": {"generation_defaults": {"temperature": {"value": 0.5}, "top_k": {"value": -1}}}}
    });
    p = c.generationDefaults(io, .{ .path = "/m/a" }); // a bad rule drops the profile, never the request
    try std.testing.expect(p.rules.get(.temperature) == null);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = "{\"max_tokens\": {\"value\": 12, \"ignore_client\": true}}" });
    p = c.generationDefaults(io, null);
    try std.testing.expectEqual(@as(u32, 12), p.resolve(u32, .max_tokens, 64, 0));
}

test "model_settings: mtp_acceptance names a mode at its default threshold" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"mtp_acceptance": "typical"}, "/m/b": {"mtp_acceptance": "tokenv3"}, "/m/c": {"mtp_acceptance": "exact"}, "/m/d": {"mtp_acceptance": "fast"}}
    );
    defer s.deinit();
    const t = std.testing.allocator;
    try std.testing.expectEqual(@as(f32, 0.2), s.lookup(t, "/m/a").mtp_acceptance.?.typical.delta);
    try std.testing.expectEqual(@as(f32, 0.95), s.lookup(t, "/m/b").mtp_acceptance.?.tokenv3);
    try std.testing.expect(s.lookup(t, "/m/c").mtp_acceptance.? == .exact);
    try std.testing.expect(s.lookup(t, "/m/d").isEmpty());
}

test "model_settings: the greedy tail (mtp_greedy_tail) is a bool, anything else is unset" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"mtp_greedy_tail": true}, "/m/b": {"mtp_greedy_tail": false}, "/m/c": {"mtp_greedy_tail": "on"}}
    );
    defer s.deinit();
    const t = std.testing.allocator;
    try std.testing.expectEqual(@as(?bool, true), s.lookup(t, "/m/a").mtp_greedy_tail);
    try std.testing.expectEqual(@as(?bool, false), s.lookup(t, "/m/b").mtp_greedy_tail);
    try std.testing.expect(!s.lookup(t, "/m/b").isEmpty());
    try std.testing.expect(s.lookup(t, "/m/c").isEmpty());
}

test "model_settings: ane is a boolean, anything else is unset" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"ane": true}, "/m/b": {"ane": false}, "/m/c": {"ane": "yes"}}
    );
    defer s.deinit();
    const t = std.testing.allocator;
    try std.testing.expectEqual(@as(?bool, true), s.lookup(t, "/m/a").ane);
    try std.testing.expectEqual(@as(?bool, false), s.lookup(t, "/m/b").ane);
    try std.testing.expectEqual(@as(?bool, null), s.lookup(t, "/m/c").ane);
}

test "model_settings: engine names an engine; it outranks the ane switch and forces a GGUF's embedded engine" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"engine": "ane"}, "/m/b": {"engine": "mlx", "ane": true}, "/m/c": {"engine": "ds4"},
        \\ "/m/d": {"engine": "llama", "ane": true}, "/m/e": {"engine": "auto"}, "/m/f": {"engine": 1}, "/m/g": {"ane": true}}
    );
    defer s.deinit();
    const t = std.testing.allocator;
    const a = s.lookup(t, "/m/a");
    try std.testing.expectEqual(@as(?bool, true), a.aneChoice());
    try std.testing.expectEqual(GgufChoice{}, a.ggufChoice());
    try std.testing.expectEqual(@as(?bool, false), s.lookup(t, "/m/b").aneChoice());
    // A removed engine's name reads as no setting.
    try std.testing.expect(s.lookup(t, "/m/c").isEmpty());
    try std.testing.expectEqual(GgufChoice{ .engine = .llama, .off_mlx = true }, s.lookup(t, "/m/d").ggufChoice());
    try std.testing.expectEqual(@as(?bool, true), s.lookup(t, "/m/d").aneChoice());
    try std.testing.expect(s.lookup(t, "/m/e").isEmpty());
    try std.testing.expect(s.lookup(t, "/m/f").isEmpty());
    try std.testing.expectEqual(@as(?bool, true), s.lookup(t, "/m/g").aneChoice());
    try std.testing.expectEqual(@as(?bool, null), s.lookup(t, "/m/g").splashChoice());
    try std.testing.expectEqual(@as(?bool, false), s.lookup(t, "/m/b").splashChoice());
    var sp = try parse(std.testing.allocator, "{\"\\/m\\/s\": {\"engine\": \"splash\"}}");
    defer sp.deinit();
    try std.testing.expectEqual(@as(?bool, true), sp.lookup(t, "/m/s").splashChoice());
    try std.testing.expectEqual(@as(?bool, false), sp.lookup(t, "/m/s").aneChoice());
}

test "qwen4 W8A8 settings select a per-model mode" {
    const a = std.testing.allocator;
    var s = try parse(a,
        \\{"/a":{"qwen4_w8a8":"off"},"/b":{"qwen4_w8a8":"experts"},"/c":{"qwen4_w8a8":"bogus"}}
    );
    defer s.deinit();
    try std.testing.expectEqual(.off, s.lookup(a, "/a").qwen4_w8a8.?);
    try std.testing.expectEqual(.experts, s.lookup(a, "/b").qwen4_w8a8.?);
    try std.testing.expect(s.lookup(a, "/c").isEmpty());
}

test "model_settings: int8_prefill is a boolean, anything else is unset" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"int8_prefill": true}, "/m/b": {"int8_prefill": false}, "/m/c": {"int8_prefill": "yes"}}
    );
    defer s.deinit();
    const t = std.testing.allocator;
    try std.testing.expectEqual(@as(?bool, true), s.lookup(t, "/m/a").int8_prefill);
    try std.testing.expectEqual(@as(?bool, false), s.lookup(t, "/m/b").int8_prefill);
    try std.testing.expect(!s.lookup(t, "/m/b").isEmpty());
    try std.testing.expect(s.lookup(t, "/m/c").isEmpty());
}

test "model_settings: lm_head_mxfp8 is a boolean, anything else is unset" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"lm_head_mxfp8": true}, "/m/b": {"lm_head_mxfp8": false}, "/m/c": {"lm_head_mxfp8": 1}}
    );
    defer s.deinit();
    const t = std.testing.allocator;
    try std.testing.expectEqual(@as(?bool, true), s.lookup(t, "/m/a").lm_head_mxfp8);
    try std.testing.expectEqual(@as(?bool, false), s.lookup(t, "/m/b").lm_head_mxfp8);
    try std.testing.expect(!s.lookup(t, "/m/b").isEmpty());
    try std.testing.expect(s.lookup(t, "/m/c").isEmpty());
}

test "model_settings: stream_experts is true or a row count, anything else is unset" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"stream_experts": true}, "/m/b": {"stream_experts": 32}, "/m/c": {"stream_experts": false}, "/m/d": {"stream_experts": "on"}}
    );
    defer s.deinit();
    const t = std.testing.allocator;
    try std.testing.expectEqual(@as(?streamed.Setting, .on), s.lookup(t, "/m/a").stream_experts);
    try std.testing.expectEqual(@as(?streamed.Setting, .{ .rows = 32 }), s.lookup(t, "/m/b").stream_experts);
    try std.testing.expect(s.lookup(t, "/m/c").isEmpty());
    try std.testing.expect(s.lookup(t, "/m/d").isEmpty());
}

test "model_settings: loopcd is kept as its JSON for the plugin's parse" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"loopcd": "hidden"}, "/m/b": {"loopcd": {"mode": "logits", "omega": 0.4}}}
    );
    defer s.deinit();
    const t = std.testing.allocator;
    var a = s.lookup(t, "/m/a");
    defer a.deinit(t);
    try std.testing.expectEqualStrings("\"hidden\"", a.loopcd.?);
    var b = s.lookup(t, "/m/b");
    defer b.deinit(t);
    try std.testing.expectEqualStrings("{\"mode\":\"logits\",\"omega\":0.4}", b.loopcd.?);
    try std.testing.expect(!b.isEmpty());
}

test "model_settings: bad values ignored, bad JSON = empty" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"ctx_size": 0, "kv_quant": "16", "mtp": "yes", "future": 1}}
    );
    defer s.deinit();
    try std.testing.expect(s.lookup(std.testing.allocator, "/m/a").isEmpty());
    try std.testing.expectError(error.SyntaxError, parse(std.testing.allocator, "{nope"));
    var empty = load(std.testing.allocator, std.testing.io, "/nonexistent/model-settings.json");
    defer empty.deinit();
    try std.testing.expect(empty.lookup(std.testing.allocator, "/m/a").isEmpty());
}

test "model_settings: drafter is off, auto or an absolute path; anything else is unset" {
    const t = std.testing.allocator;
    var s = try parse(t,
        \\{"/m/a": {"drafter": "off"}, "/m/b": {"drafter": "/d/x"}, "/m/c": {"drafter": "auto"}, "/m/d": {"drafter": "rel/x"}, "/m/e": {"drafter": true}}
    );
    defer s.deinit();
    inline for (.{ .{ "/m/a", "off" }, .{ "/m/b", "/d/x" }, .{ "/m/c", "auto" } }) |c| {
        var o = s.lookup(t, c[0]);
        defer o.deinit(t);
        try std.testing.expectEqualStrings(c[1], o.drafter.?);
        try std.testing.expect(!o.isEmpty());
    }
    try std.testing.expect(s.lookup(t, "/m/d").isEmpty());
    try std.testing.expect(s.lookup(t, "/m/e").isEmpty());
}

test "model_settings: an alias names its model path; an invalid alias names nothing" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a/": {"alias": "qwen"}, "/m/b": {"alias": "mlx-serve"}, "/m/c": {"alias": "x@peer"},
        \\ "/m/d": {"alias": "org/x"}, "/m/e": {"alias": ""}, "/m/f": {"alias": 3}, "/m/g": {"alias": "two words"}}
    );
    defer s.deinit();
    try std.testing.expectEqualStrings("/m/a", s.pathForAlias("qwen").?);
    try std.testing.expectEqualStrings("qwen", s.aliasForPath("/m/a/").?);
    for ([_][]const u8{ "mlx-serve", "x@peer", "org/x", "", "3", "two words", "Qwen" }) |name|
        try std.testing.expect(s.pathForAlias(name) == null);
    for ([_][]const u8{ "/m/b", "/m/c", "/m/d", "/m/e", "/m/f", "/m/g" }) |p|
        try std.testing.expect(s.aliasForPath(p) == null);
    // An alias is a name, not a load setting.
    try std.testing.expect(s.lookup(std.testing.allocator, "/m/a").isEmpty());
}

test "model_settings: an alias claimed twice resolves to the lowest path" {
    var s = try parse(std.testing.allocator,
        \\{"/m/z": {"alias": "q"}, "/m/b": {"alias": "q"}, "/m/k": {"alias": "q"}}
    );
    defer s.deinit();
    try std.testing.expectEqualStrings("/m/b", s.pathForAlias("q").?);
}

test "model_settings: the alias cache rereads the file only after it changes, at most once per interval" {
    const t = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    const path = try std.fs.path.join(t, &.{ dir, "model-settings.json" });
    defer t.free(path);

    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = "{\"/m/a\": {\"alias\": \"q\"}}" });
    var c: Cache = .{ .path = path, .alloc = t, .recheck_ms = std.math.maxInt(i64) };
    defer c.deinit();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    try std.testing.expectEqualStrings("/m/a", c.pathForAlias(io, "q", &buf).?);

    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = "{\"/m/bb\": {\"alias\": \"q\"}}" });
    // Inside the interval the parsed copy answers; no stat, no read.
    try std.testing.expectEqualStrings("/m/a", c.pathForAlias(io, "q", &buf).?);
    c.recheck_ms = 0;
    try std.testing.expectEqualStrings("/m/bb", c.pathForAlias(io, "q", &buf).?);
    try std.testing.expectEqualStrings("q", c.aliasForPath(io, .{ .path = "/m/bb/" }, &buf).?);
    try std.testing.expect(c.aliasForPath(io, .{ .path = "/m/a" }, &buf) == null);
}

test "model_settings: prefix_cache_mem is read once per edit; only a missing file or key takes it back" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fs.path.join(t.allocator, &.{ dir_buf[0..try tmp.dir.realPath(io, &dir_buf)], "model-settings.json" });
    defer t.allocator.free(path);
    var c: Cache = .{ .path = path, .alloc = t.allocator, .recheck_ms = 0 };
    defer c.deinit();
    var seen: u32 = 0;
    // As a load remembers a GGUF folder reached through a symlink.
    const model: ModelPath = .{ .path = "/m/a", .real = "/real/a" };
    const gguf: ModelPath = .{ .path = "/m/a/q.gguf", .real = "/real/a/q.gguf" };
    try t.expectEqual(null, c.cacheMemEdit(io, model, gguf, &seen));
    // `mem` null: the budget stays. Every file differs from the one before in length, whatever the clock's step.
    const Case = struct { file: []const u8, mem: ?Cache.CacheMemEdit = null };
    for ([_]Case{
        .{ .file = "{\"/m/a\": {\"prefix_cache_mem\": \"24GB\"}}", .mem = .{ .bytes = 24 << 30 } },
        .{ .file = "{\"/m/a\": {\"prefix_cache_mem\": \"off\"}}", .mem = .{ .bytes = 0 } },
        .{ .file = "{\"/m/a\": {\"prefix_cache_mem\": \"a lot\"}}" },
        .{ .file = "{\"/m/a\": {\"prefix_cache_mem\": 24}}" },
        .{ .file = "{\"/m/a\": \"mistake\"}" },
        .{ .file = "{\"/m/a\": {\"prefix_cache_mem\"" },
        .{ .file = "[]" },
        .{ .file = "{\"/m/a\": {\"ctx_size\": 8192}}", .mem = .{ .bytes = null } },
        .{ .file = "{\"/real/a\": {\"prefix_cache_mem\": \"1GB\"}}", .mem = .{ .bytes = 1 << 30 } },
        .{ .file = "{\"/real/a/q.gguf\": {\"prefix_cache_mem\": \"2GB\"}}", .mem = .{ .bytes = 2 << 30 } },
        .{ .file = "{\"/m/b\": {\"prefix_cache_mem\": \"4GB\"}}", .mem = .{ .bytes = null } },
    }) |case| {
        try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = case.file });
        try t.expectEqual(case.mem, c.cacheMemEdit(io, model, gguf, &seen));
        try t.expectEqual(null, c.cacheMemEdit(io, model, gguf, &seen));
    }
    // A stat or a read that fails says nothing, and the same version is read once it can be.
    try tmp.dir.deleteFile(io, "model-settings.json");
    try tmp.dir.symLink(io, "model-settings.json", "model-settings.json", .{});
    try t.expectEqual(null, c.cacheMemEdit(io, model, gguf, &seen));
    try tmp.dir.deleteFile(io, "model-settings.json");
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = "{\"/m/a\": {\"prefix_cache_mem\": \"16GB\"}}" });
    c.alloc = t.failing_allocator;
    try t.expectEqual(null, c.cacheMemEdit(io, model, gguf, &seen));
    c.alloc = t.allocator;
    try t.expectEqual(Cache.CacheMemEdit{ .bytes = 16 << 30 }, c.cacheMemEdit(io, model, gguf, &seen).?);
    // A missing file is a setting taken back.
    try tmp.dir.deleteFile(io, "model-settings.json");
    try t.expectEqual(Cache.CacheMemEdit{ .bytes = null }, c.cacheMemEdit(io, model, gguf, &seen).?);
}

test "model_settings: a GLP vector survives lookup and deinit" {
    var s = try parse(std.testing.allocator,
        \\{"/m/a": {"glp": {"path": "/tmp/v.gguf", "alpha": 1.5}}}
    );
    defer s.deinit();
    var o = lookupPack(&s, std.testing.allocator, std.testing.io, "/m/a");
    defer o.deinit(std.testing.allocator);
    try std.testing.expect(o.glp != null);
    try std.testing.expect(std.mem.indexOf(u8, o.glp.?, "/tmp/v.gguf") != null);
    try std.testing.expect(std.mem.indexOf(u8, o.glp.?, "1.5") != null);
    try std.testing.expect(!o.isEmpty());
}

test "model_settings: an alias two models claim is named with both paths" {
    var s = try parse(std.testing.allocator,
        \\{"/m/z": {"alias": "q"}, "/m/b": {"alias": "q"}, "/m/k": {"alias": "k"}}
    );
    defer s.deinit();
    const d = s.duplicateAlias().?;
    try std.testing.expectEqualStrings("q", d.alias);
    try std.testing.expect(!std.mem.eql(u8, d.a, d.b));
    var one = try parse(std.testing.allocator,
        \\{"/m/z": {"alias": "q"}, "/m/k": {"alias": "k"}}
    );
    defer one.deinit();
    try std.testing.expect(one.duplicateAlias() == null);
}

test "model queue: the registered path wins, defaults are bounded and only a positive integer limits requests" {
    const io = std.testing.io;
    var c: Cache = .{ .path = "", .settings = try parse(std.testing.allocator,
        \\{"/m/speech/":{"max_concurrent":16},"/link":{"max_concurrent":2,"queue":0,"queue_timeout_s":3},
        \\ "/bad":{"max_concurrent":1,"queue":-1,"queue_timeout_s":0},
        \\ "/zero":{"max_concurrent":0},"/big":{"max_concurrent":4294967296},"/text":{"max_concurrent":"2"},
        \\ "/partial":{"queue":8,"queue_timeout_s":5}}
    ) };
    defer c.deinit();
    const defaults = c.requestLimit(io, .{ .path = "/alias", .real = "/m/speech" }) orelse return error.MissingDefaultLimit;
    try std.testing.expectEqual(16, defaults.max_concurrent);
    try std.testing.expectEqual(64, defaults.queue);
    try std.testing.expectEqual(120, defaults.queue_timeout_s);
    const explicit = c.requestLimit(io, .{ .path = "/link", .real = "/m/speech" }).?;
    try std.testing.expectEqual(2, explicit.max_concurrent);
    try std.testing.expectEqual(0, explicit.queue);
    try std.testing.expectEqual(3, explicit.queue_timeout_s);
    const bad = c.requestLimit(io, .{ .path = "/bad" }).?;
    try std.testing.expectEqual(4, bad.queue);
    try std.testing.expectEqual(120, bad.queue_timeout_s);
    for ([_][]const u8{ "/zero", "/text", "/big", "/partial", "/absent" }) |path|
        try std.testing.expectEqual(null, c.requestLimit(io, .{ .path = path }));
}
