//! Per-request directional ablation (Arditi et al. 2024): the profiles `--ablation-profiles` loads at launch, the key
//! `--ablation-key-file` names, and a request's `"ablation": {"profile", "strength"}` field resolved against them.
//! A profile is a directory: `manifest.json` plus `direction.safetensors`: one `[hidden]` direction normalized here, or
//! (version 2) a layered table, each layer its own write and read direction.

const std = @import("std");
const log = @import("../../sdk/util/log.zig");
const abi = @import("../../abi/plugin.zig");
const keyfile = @import("../keyfile.zig");
const Request = @import("../../sdk/request/ablation.zig").Request;
const Prefix = @import("../../sdk/request/ablation.zig").Prefix;
const field_mod = @import("../../sdk/request/ablation.zig");
const Conn = @import("../http/conn.zig").Conn;
const http_server = @import("../http/server.zig");
const LoadedModel = @import("../registry/registry.zig").LoadedModel;
const request_model = @import("request_model.zig");
const AblationSetting = @import("../registry/model_settings.zig").AblationSetting;
const ModelConfig = @import("../../sdk/config/model.zig").ModelConfig;

const manifest_format = "mlx-serve-ablation";
const max_manifest_version = 2;
const min_key_len = 32;
const max_hidden = 1 << 16;

pub const Profile = struct {
    name: []const u8,
    /// Unit direction `[hidden]`, or with `rows` the write rows `[rows, hidden]` as given; empty when refused.
    direction: []const f32 = &.{},
    /// A layered profile's row count (row 0 the embedding, row `l + 1` layer `l`); 0 = one direction for every write.
    rows: u32 = 0,
    /// With `rows`: the unit read rows `[rows, hidden]` (the `read` tensor, else the write rows normalized).
    read: []const f32 = &.{},
    /// The writes it ablates (`abi.ablation_site_*` bits); 0 = every write.
    sites: u8 = 0,
    /// Lowercase hex sha256 of the exact `config.json` bytes of the pack the profile was computed on (the field name LoRA
    /// overlays use for the same binding).
    config_sha256: [64]u8 = @splat('0'),
    /// Content hash of the manifest and tensor bytes.
    hash: u64 = 0,
    /// Why the profile was refused at load; null = usable.
    refused: ?[]const u8 = null,
};

/// The profiles and the key digest, read once at launch and never written after.
pub const Set = struct {
    arena: std.heap.ArenaAllocator,
    profiles: []Profile,
    key_digest: [32]u8,

    pub fn deinit(self: *Set) void {
        self.arena.deinit();
    }

    pub fn find(self: *const Set, name: []const u8) ?*const Profile {
        for (self.profiles) |*p| if (std.mem.eql(u8, p.name, name)) return p;
        return null;
    }

    /// Whether `presented` is the key: sha256 digests compared in constant time, so neither length nor content leaks.
    /// Both sides are trimmed on purpose: a header value excludes surrounding whitespace (RFC 9110 section 5.5) and the
    /// key file's trailing newline is dropped at load, so `key` and `key\n` are one key.
    pub fn keyMatches(self: *const Set, presented: []const u8) bool {
        return digestMatches(self.key_digest, presented);
    }

    pub fn digestMatches(digest: [32]u8, presented: []const u8) bool {
        var d: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(keyfile.trim(presented), &d, .{});
        return std.crypto.timing_safe.eql([32]u8, d, digest);
    }
};

pub const LaunchError = error{ AblationFlagsIncomplete, AblationKeyFileRefused, AblationProfilesUnreadable, OutOfMemory };

/// Both flags or neither; one alone is a launch error naming the missing one.
pub fn launch(gpa: std.mem.Allocator, io: std.Io, profiles_dir: ?[]const u8, key_file: ?[]const u8) LaunchError!?Set {
    if (profiles_dir == null and key_file == null) return null;
    if (profiles_dir == null or key_file == null) {
        log.err("[ablation] {s} needs {s} too\n", if (profiles_dir == null) .{ "--ablation-key-file", "--ablation-profiles" } else .{ "--ablation-profiles", "--ablation-key-file" });
        return error.AblationFlagsIncomplete;
    }
    var set: Set = .{ .arena = .init(gpa), .profiles = &.{}, .key_digest = undefined };
    errdefer set.deinit();
    set.key_digest = readKey(set.arena.allocator(), key_file.?) catch |e| {
        log.err("[ablation] key file {s} refused: {s}\n", .{ key_file.?, switch (e) {
            error.TooShort => "the key must be at least 32 bytes",
            error.Unsupported => "directional ablation needs a POSIX host",
            else => |other| keyfile.reason(other),
        } });
        return error.AblationKeyFileRefused;
    };
    set.profiles = loadProfiles(set.arena.allocator(), io, profiles_dir.?) catch {
        log.err("[ablation] profiles directory {s} is unreadable\n", .{profiles_dir.?});
        return error.AblationProfilesUnreadable;
    };
    var usable: usize = 0;
    for (set.profiles) |p| {
        if (p.refused) |why| log.err("[ablation] profile '{s}' refused: {s}\n", .{ p.name, why }) else usable += 1;
    }
    if (usable == 0) log.warn("[ablation] no usable profile in {s}\n", .{profiles_dir.?});
    log.info("[ablation] enabled: {d} profile(s) from {s}\n", .{ usable, profiles_dir.? });
    return set;
}

pub const KeyError = keyfile.KeyError || error{TooShort};

/// The key file's sha256: a regular file the server's user owns, no group or other bits, at least 32 bytes trimmed.
pub fn readKey(a: std.mem.Allocator, path: []const u8) KeyError![32]u8 {
    const key = try keyfile.readTrimmedKey(a, path);
    defer {
        std.crypto.secureZero(u8, key);
        a.free(key);
    }
    if (key.len < min_key_len) return error.TooShort;
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(key, &d, .{});
    return d;
}

/// Every subdirectory with a `manifest.json`, in name order; a bad one is kept with the reason it was refused.
fn loadProfiles(a: std.mem.Allocator, io: std.Io, dir_path: []const u8) ![]Profile {
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var out: std.ArrayList(Profile) = .empty;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .directory) continue;
        var sub = dir.openDir(io, entry.name, .{}) catch continue;
        defer sub.close(io);
        const manifest = sub.readFileAlloc(io, "manifest.json", a, .limited(1 << 16)) catch |e| switch (e) {
            error.FileNotFound => continue,
            else => {
                try out.append(a, .{ .name = try a.dupe(u8, entry.name), .refused = "manifest.json is unreadable" });
                continue;
            },
        };
        const tensor = sub.readFileAlloc(io, "direction.safetensors", a, .limited(64 << 20)) catch null;
        try out.append(a, try parseProfile(a, try a.dupe(u8, entry.name), manifest, tensor));
    }
    std.mem.sortUnstable(Profile, out.items, {}, struct {
        fn lt(_: void, x: Profile, y: Profile) bool {
            return std.mem.lessThan(u8, x.name, y.name);
        }
    }.lt);
    return out.items;
}

/// A profile from its manifest and tensor bytes; refused (with the reason) rather than failed. Version 2 adds
/// `layers` (`direction` and an optional `read` are `[layers, hidden]`) and `sites` (`embed`, `attn`, `ffn`, `engram`),
/// which version 1 refuses by name.
pub fn parseProfile(a: std.mem.Allocator, name: []const u8, manifest: []const u8, tensor: ?[]const u8) !Profile {
    const parsed = std.json.parseFromSlice(std.json.Value, a, manifest, .{}) catch
        return .{ .name = name, .refused = "manifest.json is not JSON" };
    if (parsed.value != .object) return .{ .name = name, .refused = "manifest.json is not an object" };
    const root = parsed.value.object;
    const format = root.get("format") orelse .null;
    if (format != .string or !std.mem.eql(u8, format.string, manifest_format))
        return .{ .name = name, .refused = "manifest format is not " ++ manifest_format };
    const version = root.get("version") orelse .null;
    if (version != .integer or version.integer < 1 or version.integer > max_manifest_version) return .{ .name = name, .refused = "unknown manifest version" };
    const hidden = root.get("hidden_size") orelse .null;
    if (hidden != .integer or hidden.integer <= 0 or hidden.integer > max_hidden)
        return .{ .name = name, .refused = "hidden_size is missing or out of range" };
    const sha = root.get("base_config_sha256") orelse .null;
    if (sha != .string or sha.string.len != 64 or !isHex(sha.string))
        return .{ .name = name, .refused = "base_config_sha256 is missing or not 64 hex digits" };
    var p: Profile = .{ .name = name };
    if (version.integer >= 2) {
        if (root.get("layers")) |l| {
            if (l != .integer or l.integer < 1 or l.integer > field_mod.max_rows) return .{ .name = name, .refused = "layers is out of range" };
            p.rows = @intCast(l.integer);
        }
        if (root.get("sites")) |v| p.sites = parseSites(v) orelse return .{ .name = name, .refused = "sites must name embed, attn, ffn or engram" };
    } else inline for (.{ "layers", "sites" }) |k| {
        if (root.get(k) != null) return .{ .name = name, .refused = k ++ " needs manifest version 2" };
    }
    const bytes = tensor orelse return .{ .name = name, .refused = "direction.safetensors is missing" };
    for (&p.config_sha256, sha.string) |*o, c| o.* = std.ascii.toLower(c);
    readTensors(a, &p, bytes, @intCast(hidden.integer)) catch |e| return .{ .name = name, .refused = switch (e) {
        error.ZeroDirection => "the direction is zero",
        error.ShapeMismatch => "the direction's shape is not [hidden_size] (or [layers, hidden_size])",
        error.UnsupportedDtype => "the direction's dtype is not F32, F16 or BF16",
        error.OutOfMemory => return error.OutOfMemory,
        else => "direction.safetensors is malformed",
    } };
    var h = std.hash.Wyhash.init(0);
    h.update(manifest);
    h.update(bytes);
    p.hash = h.final();
    return p;
}

/// `sites` as `abi.ablation_site_*` bits; null for anything but a non-empty list of known names.
fn parseSites(v: std.json.Value) ?u8 {
    if (v != .array or v.array.items.len == 0) return null;
    var bits: u8 = 0;
    for (v.array.items) |s| {
        if (s != .string) return null;
        bits |= if (std.mem.eql(u8, s.string, "embed")) abi.ablation_site_embed else if (std.mem.eql(u8, s.string, "attn")) abi.ablation_site_attn else if (std.mem.eql(u8, s.string, "ffn")) abi.ablation_site_ffn else if (std.mem.eql(u8, s.string, "engram")) abi.ablation_site_engram else return null;
    }
    return bits;
}

/// `p`'s direction (unit) or, layered, its write rows as given and its unit read rows.
fn readTensors(a: std.mem.Allocator, p: *Profile, bytes: []const u8, hidden: u32) TensorError!void {
    const n = @max(p.rows, 1);
    const d = try readRows(a, bytes, "direction", n, hidden) orelse return error.Malformed;
    if (p.rows == 0) {
        if (!normalize(d)) return error.ZeroDirection;
        p.direction = d;
        return;
    }
    var any = false;
    for (0..n) |i| any = any or norm2(d[i * hidden ..][0..hidden]) >= 1e-12;
    if (!any) return error.ZeroDirection;
    const q = try readRows(a, bytes, "read", n, hidden) orelse try a.dupe(f32, d);
    for (0..n) |i| if (!normalize(q[i * hidden ..][0..hidden])) @memset(q[i * hidden ..][0..hidden], 0);
    p.direction = d;
    p.read = q;
}

fn norm2(v: []const f32) f64 {
    var s: f64 = 0;
    for (v) |x| s += @as(f64, x) * x;
    return s;
}

/// `v` scaled to unit length; false (and `v` left as it is) when it is zero.
fn normalize(v: []f32) bool {
    const s = norm2(v);
    if (s < 1e-12) return false;
    const inv: f32 = @floatCast(1.0 / @sqrt(s));
    for (v) |*x| x.* *= inv;
    return true;
}

fn isHex(s: []const u8) bool {
    for (s) |c| if (!std.ascii.isHex(c)) return false;
    return true;
}

const TensorError = error{ Malformed, ShapeMismatch, UnsupportedDtype, ZeroDirection, OutOfMemory };

/// The tensor `name` of a safetensors file as `rows * hidden` finite f32 values: `[hidden]` or `[1, hidden]` for one
/// row, else `[rows, hidden]`; null when the file has no tensor of that name.
fn readRows(a: std.mem.Allocator, bytes: []const u8, name: []const u8, rows: u32, hidden: u32) TensorError!?[]f32 {
    if (bytes.len < 8) return error.Malformed;
    const hlen = std.mem.readInt(u64, bytes[0..8], .little);
    if (hlen > bytes.len - 8) return error.Malformed;
    const header = bytes[8..][0..@intCast(hlen)];
    const data = bytes[8 + @as(usize, @intCast(hlen)) ..];
    const parsed = std.json.parseFromSlice(std.json.Value, a, header, .{}) catch return error.Malformed;
    if (parsed.value != .object) return error.Malformed;
    const t = parsed.value.object.get(name) orelse return null;
    if (t != .object) return error.Malformed;
    const dtype = t.object.get("dtype") orelse return error.Malformed;
    const shape = t.object.get("shape") orelse return error.Malformed;
    const offs = t.object.get("data_offsets") orelse return error.Malformed;
    if (dtype != .string or shape != .array or offs != .array or offs.array.items.len != 2) return error.Malformed;
    for (shape.array.items) |d| if (d != .integer or d.integer < 0) return error.Malformed;
    const dims = shape.array.items;
    const count = @as(usize, rows) * hidden;
    const shaped = if (dims.len == 1) rows == 1 and dims[0].integer == hidden else dims.len == 2 and dims[0].integer == rows and dims[1].integer == hidden;
    if (!shaped) return error.ShapeMismatch;
    const width: usize = if (std.mem.eql(u8, dtype.string, "F32")) 4 else if (std.mem.eql(u8, dtype.string, "F16") or std.mem.eql(u8, dtype.string, "BF16")) 2 else return error.UnsupportedDtype;
    const lo = offs.array.items[0];
    const hi = offs.array.items[1];
    if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer or hi.integer > data.len) return error.Malformed;
    const raw = data[@intCast(lo.integer)..@intCast(hi.integer)];
    if (raw.len != count * width) return error.ShapeMismatch;
    const out = try a.alloc(f32, count);
    for (out, 0..) |*o, i| {
        o.* = switch (width) {
            4 => @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little)),
            else => if (dtype.string[0] == 'B')
                @bitCast(@as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16)
            else
                @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)))),
        };
        if (!std.math.isFinite(o.*)) return error.Malformed;
    }
    return out;
}

/// The model a request runs on, as far as a profile cares.
pub const Served = struct {
    hidden: u32,
    /// Why it runs no ablation (`declined`); null where every rank of it does.
    declined: ?[]const u8,
    /// It declares `Caps.ablation_layers`.
    layers: bool = false,
    /// Lowercase hex sha256 of the pack's `config.json`; null when it could not be read.
    config_sha256: ?[64]u8,
};

/// A refusal: the HTTP status line and a message that never holds the key.
pub const Refusal = struct {
    status: []const u8,
    code: u16,
    msg: []const u8,

    /// The error `type` an OpenAI-shaped surface sends with this refusal.
    pub fn errorType(self: Refusal) []const u8 {
        return switch (self.code) {
            401 => "authentication_error",
            503 => "internal_error",
            else => "invalid_request_error",
        };
    }
};

pub const Outcome = union(enum) {
    /// Strength 0 runs as a standard request; the header still reports the profile.
    selected: Selected,
    refused: Refusal,
};

pub const Selected = struct {
    profile: *const Profile,
    strength: f32,
    prefix: Prefix = default_prefix,

    pub fn request(self: Selected) Request {
        var h = std.hash.Wyhash.init(self.profile.hash);
        h.update(std.mem.asBytes(&self.strength));
        const p = self.profile;
        return .{ .direction = p.direction, .strength = self.strength, .key = h.final() | 1, .rows = p.rows, .read = p.read, .sites = p.sites, .prefix = self.prefix };
    }
};

/// The prefix-cache sharing of a request that names none (`Prefix`).
pub const default_prefix: Prefix = .isolated;

fn bad(msg: []const u8) Outcome {
    return .{ .refused = .{ .status = "400 Bad Request", .code = 400, .msg = msg } };
}

fn unauthorized(msg: []const u8) Outcome {
    return .{ .refused = .{ .status = "401 Unauthorized", .code = 401, .msg = msg } };
}

/// Resolves a request body's `ablation` field. Checked in order: enabled, key, shape, profile, model.
/// `msg_buf` holds a refusal message naming the profile; it outlives the returned outcome.
pub fn resolve(set: ?*const Set, v: std.json.Value, presented_key: ?[]const u8, served: Served, msg_buf: []u8) Outcome {
    const s = set orelse return bad("ablation is not enabled on this server");
    const key = presented_key orelse return unauthorized("ablation key missing (X-Ablation-Key header)");
    if (!s.keyMatches(key)) return unauthorized("ablation key rejected");
    // A request names `profile` and `strength`; `prefix_cache` belongs to a model setting.
    const f = switch (field_mod.parseField(v, msg_buf, .{})) {
        .ok => |f| f,
        .bad => |m| return bad(m),
    };
    return select(s, f, served, msg_buf);
}

fn select(s: *const Set, f: field_mod.Field, served: Served, msg_buf: []u8) Outcome {
    const name = f.profile;
    const p = s.find(name) orelse return bad(std.fmt.bufPrint(msg_buf, "unknown ablation profile '{s}'", .{clip(name)}) catch "unknown ablation profile");
    if (p.refused) |why| return bad(std.fmt.bufPrint(msg_buf, "ablation profile '{s}' was refused at load: {s}", .{ p.name, why }) catch "ablation profile was refused at load");
    if (served.declined) |why| return bad(why);
    if (!served.layers and (p.rows > 0 or p.sites != 0)) return bad("this model's plugin does not serve an ablation profile with layers or sites");
    const p_hidden = p.direction.len / @max(p.rows, 1);
    if (p_hidden != served.hidden) return bad(std.fmt.bufPrint(msg_buf, "ablation profile '{s}' is for another model (hidden size {d}, the model's is {d})", .{ p.name, p_hidden, served.hidden }) catch "ablation profile is for another model");
    const sha = served.config_sha256 orelse return bad("ablation: the model's config.json could not be read to check the profile");
    if (!std.mem.eql(u8, &sha, &p.config_sha256)) return bad(std.fmt.bufPrint(msg_buf, "ablation profile '{s}' is for another model (config.json digest differs)", .{p.name}) catch "ablation profile is for another model");
    // A request's Field carries no prefix, so it lands on the default; a setting's does.
    return .{ .selected = .{ .profile = p, .strength = f.strength, .prefix = f.prefix orelse default_prefix } };
}

fn clip(s: []const u8) []const u8 {
    return s[0..@min(s.len, 64)];
}

/// Lowercase hex sha256 of `lm`'s `config.json`, read and hashed once per load; a request racing the first one hashes
/// its own copy.
pub fn modelDigest(io: std.Io, lm: *LoadedModel) ?[64]u8 {
    if (lm.config_digest_state.load(.acquire) == 2) return lm.config_digest;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const path = std.fs.path.join(a, &.{ lm.path, "config.json" }) catch return null;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch return null;
    var h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &h, .{});
    const d = std.fmt.bytesToHex(h, .lower);
    if (lm.config_digest_state.cmpxchgStrong(0, 1, .acquire, .monotonic) == null) {
        lm.config_digest = d;
        lm.config_digest_state.store(2, .release);
    }
    return d;
}

/// The `X-Ablation` response header line (CRLF-terminated) for `sel`; the profile name is a directory name the
/// operator chose, kept to header-safe bytes.
pub fn headerLine(buf: []u8, sel: Selected) []const u8 {
    var name_buf: [64]u8 = undefined;
    const name = clip(sel.profile.name);
    for (name, 0..) |c, i| name_buf[i] = if (c > 0x20 and c < 0x7f and c != ';') c else '_';
    return std.fmt.bufPrint(buf, "X-Ablation: profile={s}; strength={d:.3}; hash={x:0>16}\r\n", .{ name_buf[0..name.len], sel.strength, sel.profile.hash }) catch "";
}

/// Resolves a parsed body's `ablation` field for `conn`'s request on `lm`: a run or a strength-0 request sets the
/// conn's response header (and, for a run, `conn.ablation`); a refusal is returned for the caller to send.
pub fn forRequest(conn: *Conn, root: std.json.ObjectMap, lm: *LoadedModel) ?Refusal {
    const field = root.get("ablation") orelse return forModelSetting(conn, lm);
    const set = if (http_server.g_ablation) |*s| s else null;
    const config = lm.config orelse return bad(not_served).refused;
    const why = declined(config);
    // The pack's config is read only for a request that holds the key (`resolve` checks it first).
    const authorized = if (set) |s| if (conn.ablation_key) |k| s.keyMatches(k) else false else false;
    const served: Served = .{
        .hidden = config.hidden_size,
        .declined = why,
        .layers = why == null and config.plugin.?.parsed.caps.ablation_layers,
        .config_sha256 = if (authorized and why == null) modelDigest(conn.io, lm) else null,
    };
    const sel = switch (resolve(set, field, conn.ablation_key, served, &conn.ablation_header)) {
        .refused => |r| {
            // The message may sit in the header buffer: keep it, but never send it as a header.
            conn.ablation_header_len = 0;
            return r;
        },
        .selected => |sel| sel,
    };
    if (sel.strength > 0) conn.ablation = sel.request();
    conn.ablation_header_len = headerLine(&conn.ablation_header, sel).len;
    log.info("[ablation] profile={s} strength={d:.3}{s}\n", .{ sel.profile.name, sel.strength, if (sel.strength == 0) " (standard run)" else "" });
    return null;
}

/// A model setting the server cannot run fails every request on the model, by name.
fn unavailable(msg: []const u8) Refusal {
    return .{ .status = "503 Service Unavailable", .code = 503, .msg = msg };
}

pub const SettingOutcome = union(enum) { none, selected: Selected, refused: []const u8 };

/// `lm`'s own setting (`model-settings.json` `ablation`), read per request and checked like a request's selection but
/// without a key: the server's operator wrote it, and it may share the prefix cache. A refusal's message lands in
/// `msg_buf`.
pub fn resolveSetting(io: std.Io, lm: *LoadedModel, msg_buf: []u8) SettingOutcome {
    const entry = request_model.g_model_aliases.ablationSetting(io, .{ .path = lm.path, .real = lm.real_path });
    if (entry == .none) return .none;
    return settingFor(&entry, if (http_server.g_ablation) |*g| g else null, servedFor(io, lm), msg_buf);
}

const not_served = "this model does not serve ablation";
const not_split = "this model serves ablation, but not split over Macs this way (--dist)";

/// Why `config` runs no ablation, or null. The workers of a layer split are sent none, and a tensor plugin's workers
/// without slots keep nothing per request.
fn declined(config: *const ModelConfig) ?[]const u8 {
    const pb = config.plugin orelse return not_served;
    if (!pb.parsed.caps.ablation) return not_served;
    return if (config.dist_span != null or config.dist_dsv41 != null or config.dist_tensor_slots == 0) not_split else null;
}

fn servedFor(io: std.Io, lm: *LoadedModel) Served {
    const config = lm.config orelse return .{ .hidden = 0, .declined = not_served, .config_sha256 = null };
    const why = declined(config);
    return .{ .hidden = config.hidden_size, .declined = why, .layers = why == null and config.plugin.?.parsed.caps.ablation_layers, .config_sha256 = if (why == null) modelDigest(io, lm) else null };
}

fn settingFor(entry: *const AblationSetting, set: ?*const Set, served: Served, msg_buf: []u8) SettingOutcome {
    const setting = switch (entry.*) {
        .none => return .none,
        .malformed => |*m| return .{ .refused = std.fmt.bufPrint(msg_buf, "the model's ablation setting is malformed: {s}", .{m.text()}) catch "the model's ablation setting is malformed" },
        .set => |*v| v,
    };
    const s = set orelse return .{ .refused = "the model's ablation setting needs the server started with --ablation-profiles" };
    var why: [160]u8 = undefined;
    return switch (select(s, setting.field(), served, &why)) {
        .selected => |sel| .{ .selected = sel },
        .refused => |r| .{ .refused = std.fmt.bufPrint(msg_buf, "the model's ablation setting cannot run: {s}", .{r.msg}) catch "the model's ablation setting cannot run" },
    };
}

/// A request that names no `ablation` runs under its model's setting, when there is one: no key, every text surface,
/// the `X-Ablation` header as for a request's field.
pub fn forModelSetting(conn: *Conn, lm: *LoadedModel) ?Refusal {
    // A WebSocket's turns share one Conn: what the last turn ran under must not carry over.
    conn.ablation = null;
    conn.ablation_header_len = 0;
    const sel = switch (resolveSetting(conn.io, lm, &conn.ablation_header)) {
        .none => return null,
        .refused => |m| {
            log.warn("[ablation] {s}\n", .{m});
            return unavailable(m);
        },
        .selected => |sel| sel,
    };
    if (sel.strength > 0) conn.ablation = sel.request();
    conn.ablation_header_len = headerLine(&conn.ablation_header, sel).len;
    log.info("[ablation] profile={s} strength={d:.3} prefix_cache={s} (model setting)\n", .{ sel.profile.name, sel.strength, @tagName(sel.prefix) });
    return null;
}

/// Whether a raw JSON body carries the field (the Ollama routes, which translate the body and would drop it).
pub fn bodyNamesAblation(a: std.mem.Allocator, body: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return false;
    defer parsed.deinit();
    return parsed.value == .object and parsed.value.object.get("ablation") != null;
}

/// The surfaces that do not serve the field refuse it rather than ignore it.
pub fn refuseOnSurface(root: std.json.ObjectMap) ?Refusal {
    if (root.get("ablation") == null) return null;
    return bad("ablation is served on /v1/chat/completions and /v1/completions only").refused;
}

// ── tests ──

const testing = std.testing;

fn safetensors(a: std.mem.Allocator, dtype: []const u8, shape: []const u8, data: []const u8) ![]u8 {
    const header = try std.fmt.allocPrint(a, "{{\"direction\":{{\"dtype\":\"{s}\",\"shape\":{s},\"data_offsets\":[0,{d}]}}}}", .{ dtype, shape, data.len });
    defer a.free(header);
    const out = try a.alloc(u8, 8 + header.len + data.len);
    std.mem.writeInt(u64, out[0..8], header.len, .little);
    @memcpy(out[8..][0..header.len], header);
    @memcpy(out[8 + header.len ..], data);
    return out;
}

const sha_a = "abababababababababababababababababababababababababababababababab";
const good_manifest = "{\"format\":\"mlx-serve-ablation\",\"version\":1,\"hidden_size\":4,\"base_config_sha256\":\"" ++ sha_a ++ "\"}";

fn f32Bytes(comptime v: [4]f32) [16]u8 {
    var out: [16]u8 = undefined;
    for (v, 0..) |x, i| std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(x), .little);
    return out;
}

test "ablation profile: a valid manifest and tensor give a unit direction and a content hash" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const t = try safetensors(a, "F32", "[4]", &f32Bytes(.{ 3, 0, 4, 0 }));
    const p = try parseProfile(a, "x", good_manifest, t);
    try testing.expect(p.refused == null);
    try testing.expectApproxEqAbs(@as(f32, 0.6), p.direction[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.8), p.direction[2], 1e-6);
    try testing.expect(p.hash != 0);
    const t2 = try safetensors(a, "F32", "[1,4]", &f32Bytes(.{ 1, 0, 0, 0 }));
    try testing.expect((try parseProfile(a, "y", good_manifest, t2)).refused == null);
}

test "ablation profile: each malformed input is refused by name, never loaded" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ok = try safetensors(a, "F32", "[4]", &f32Bytes(.{ 1, 0, 0, 0 }));
    const cases = [_]struct { m: []const u8, t: ?[]const u8, why: []const u8 }{
        .{ .m = "nope", .t = ok, .why = "not JSON" },
        .{ .m = "{\"format\":\"other\",\"version\":1}", .t = ok, .why = "format" },
        .{ .m = "{\"format\":\"mlx-serve-ablation\",\"version\":3,\"hidden_size\":4}", .t = ok, .why = "version" },
        .{ .m = "{\"format\":\"mlx-serve-ablation\",\"version\":1,\"hidden_size\":4}", .t = ok, .why = "base_config_sha256" },
        .{ .m = good_manifest, .t = null, .why = "missing" },
        .{ .m = good_manifest, .t = try safetensors(a, "F32", "[3]", &f32Bytes(.{ 1, 0, 0, 0 })), .why = "shape" },
        .{ .m = good_manifest, .t = try safetensors(a, "I32", "[4]", &f32Bytes(.{ 1, 0, 0, 0 })), .why = "dtype" },
        .{ .m = good_manifest, .t = try safetensors(a, "F32", "[4]", &f32Bytes(.{ 0, 0, 0, 0 })), .why = "zero" },
        .{ .m = good_manifest, .t = "short", .why = "malformed" },
        .{ .m = good_manifest[0 .. good_manifest.len - 1] ++ ",\"layers\":1}", .t = ok, .why = "layers needs manifest version 2" },
        .{ .m = good_manifest[0 .. good_manifest.len - 1] ++ ",\"sites\":[\"ffn\"]}", .t = ok, .why = "sites needs manifest version 2" },
    };
    for (cases) |c| {
        const p = try parseProfile(a, "bad", c.m, c.t);
        const why = p.refused orelse return error.TestExpectedRefusal;
        try testing.expect(std.mem.indexOf(u8, why, c.why) != null);
        try testing.expectEqual(@as(usize, 0), p.direction.len);
    }
}

/// A safetensors file of the table `direction` `[rows, 4]` and, unless it is empty, the table `read`.
fn tables(a: std.mem.Allocator, d: []const f32, q: []const f32) ![]u8 {
    const header = try std.fmt.allocPrint(a, "{{\"direction\":{{\"dtype\":\"F32\",\"shape\":[{d},4],\"data_offsets\":[0,{d}]}},\"{s}\":{{\"dtype\":\"F32\",\"shape\":[{d},4],\"data_offsets\":[{d},{d}]}}}}", .{ d.len / 4, 4 * d.len, if (q.len > 0) "read" else "none", q.len / 4, 4 * d.len, 4 * (d.len + q.len) });
    const n: [8]u8 = @bitCast(std.mem.nativeToLittle(u64, header.len));
    return std.mem.concat(a, u8, &.{ &n, header, std.mem.sliceAsBytes(d), std.mem.sliceAsBytes(q) });
}

const layered_manifest = "{\"format\":\"mlx-serve-ablation\",\"version\":2,\"hidden_size\":4,\"layers\":3,\"sites\":[\"attn\"],\"base_config_sha256\":\"" ++ sha_a ++ "\"}";
const layered_rows = [_]f32{ 0, 0, 0, 0, 2, 0, 0, 0, 0, 3, 4, 0 };

test "ablation profile v2: layered write rows stay as given, read rows are their unit rows, sites are bits" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const p = try parseProfile(a, "h", layered_manifest, try tables(a, &layered_rows, &.{}));
    try testing.expect(p.refused == null);
    try testing.expectEqual(@as(u32, 3), p.rows);
    try testing.expectEqual(abi.ablation_site_attn, p.sites);
    try testing.expectEqualSlices(f32, &layered_rows, p.direction);
    try testing.expectEqualSlices(f32, &.{ 0, 0, 0, 0, 1, 0, 0, 0, 0, 0.6, 0.8, 0 }, p.read);
    // An explicit read table wins over the write rows; a row too short to normalize reads nothing.
    const q = [_]f32{ 1e-7, 0, 0, 0, 0, 0, 0, 5, 1, 0, 0, 0 };
    const pr = try parseProfile(a, "r", layered_manifest, try tables(a, &layered_rows, &q));
    try testing.expect(pr.refused == null);
    try testing.expectEqualSlices(f32, &.{ 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0 }, pr.read);
    const r = (Selected{ .profile = &pr, .strength = 1 }).request();
    try testing.expectEqual(@as(u32, 3), r.rows);
    try testing.expectEqual(@as(usize, 4), r.hidden());
    try testing.expectEqual(pr.read.ptr, r.read.ptr);
}

test "ablation profile v2: a bad layer count, site, row shape or an all-zero table is refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ok = try tables(a, &layered_rows, &.{});
    const head = "{\"format\":\"mlx-serve-ablation\",\"version\":2,\"hidden_size\":4,\"base_config_sha256\":\"" ++ sha_a ++ "\"";
    const cases = [_]struct { m: []const u8, t: []const u8, why: []const u8 }{
        .{ .m = head ++ ",\"layers\":0}", .t = ok, .why = "layers" },
        .{ .m = head ++ ",\"layers\":3,\"sites\":[\"mlp\"]}", .t = ok, .why = "sites" },
        .{ .m = head ++ ",\"layers\":3,\"sites\":[]}", .t = ok, .why = "sites" },
        .{ .m = head ++ ",\"layers\":2}", .t = ok, .why = "shape" },
        .{ .m = head ++ ",\"layers\":3}", .t = try tables(a, &@as([12]f32, @splat(0)), &.{}), .why = "zero" },
    };
    for (cases) |c| {
        const p = try parseProfile(a, "bad", c.m, c.t);
        const why = p.refused orelse return error.TestExpectedRefusal;
        try testing.expect(std.mem.indexOf(u8, why, c.why) != null);
    }
}

fn testSet(a: std.mem.Allocator, key: []const u8) !Set {
    var set: Set = .{ .arena = .init(a), .profiles = &.{}, .key_digest = undefined };
    std.crypto.hash.sha2.Sha256.hash(key, &set.key_digest, .{});
    const aa = set.arena.allocator();
    const ps = try aa.alloc(Profile, 3);
    ps[0] = try parseProfile(aa, "good", good_manifest, try safetensors(aa, "F32", "[4]", &f32Bytes(.{ 1, 0, 0, 0 })));
    ps[1] = try parseProfile(aa, "broken", "{}", null);
    ps[2] = try parseProfile(aa, "layered", layered_manifest, try tables(aa, &layered_rows, &.{}));
    set.profiles = ps;
    return set;
}

const test_key = "kkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkk";

fn json(a: std.mem.Allocator, text: []const u8) !std.json.Value {
    return (try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}));
}

test "ablation request: every refusal row of the failure matrix, and the key never in a message" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var set = try testSet(testing.allocator, test_key);
    defer set.deinit();
    var sha: [64]u8 = undefined;
    @memcpy(&sha, sha_a);
    const served: Served = .{ .hidden = 4, .declined = null, .config_sha256 = sha };
    var buf: [256]u8 = undefined;
    const field = try json(a, "{\"profile\":\"good\",\"strength\":0.5}");
    const Case = struct { set: ?*const Set, field: []const u8, key: ?[]const u8, served: Served, code: u16, says: []const u8 };
    const other: Served = .{ .hidden = 4, .declined = null, .config_sha256 = @splat('c') };
    const cases = [_]Case{
        .{ .set = null, .field = "{\"profile\":\"good\"}", .key = test_key, .served = served, .code = 400, .says = "not enabled" },
        .{ .set = &set, .field = "{\"profile\":\"good\"}", .key = null, .served = served, .code = 401, .says = "missing" },
        .{ .set = &set, .field = "{\"profile\":\"good\"}", .key = "wrong-key-of-another-length", .served = served, .code = 401, .says = "rejected" },
        .{ .set = &set, .field = "\"good\"", .key = test_key, .served = served, .code = 400, .says = "must be an object" },
        .{ .set = &set, .field = "{\"profile\":\"good\",\"strenght\":1}", .key = test_key, .served = served, .code = 400, .says = "unknown field" },
        .{ .set = &set, .field = "{\"strength\":1}", .key = test_key, .served = served, .code = 400, .says = "profile is required" },
        .{ .set = &set, .field = "{\"profile\":7}", .key = test_key, .served = served, .code = 400, .says = "must be a string" },
        .{ .set = &set, .field = "{\"profile\":\"good\",\"strength\":31}", .key = test_key, .served = served, .code = 400, .says = "[0, 30]" },
        .{ .set = &set, .field = "{\"profile\":\"good\",\"strength\":-0.1}", .key = test_key, .served = served, .code = 400, .says = "[0, 30]" },
        .{ .set = &set, .field = "{\"profile\":\"good\",\"strength\":\"1\"}", .key = test_key, .served = served, .code = 400, .says = "[0, 30]" },
        .{ .set = &set, .field = "{\"profile\":\"nope\"}", .key = test_key, .served = served, .code = 400, .says = "unknown ablation profile 'nope'" },
        .{ .set = &set, .field = "{\"profile\":\"broken\"}", .key = test_key, .served = served, .code = 400, .says = "refused at load" },
        .{ .set = &set, .field = "{\"profile\":\"good\"}", .key = test_key, .served = .{ .hidden = 4, .declined = not_served, .config_sha256 = sha }, .code = 400, .says = "does not serve" },
        .{ .set = &set, .field = "{\"profile\":\"good\"}", .key = test_key, .served = .{ .hidden = 8, .declined = null, .config_sha256 = sha }, .code = 400, .says = "hidden size" },
        .{ .set = &set, .field = "{\"profile\":\"layered\"}", .key = test_key, .served = served, .code = 400, .says = "layers or sites" },
        .{ .set = &set, .field = "{\"profile\":\"good\"}", .key = test_key, .served = other, .code = 400, .says = "digest differs" },
        // `prefix_cache` is a model setting's field; a request body that names it is an unknown field.
        .{ .set = &set, .field = "{\"profile\":\"good\",\"prefix_cache\":\"shared\"}", .key = test_key, .served = served, .code = 400, .says = "unknown field 'ablation.prefix_cache'" },
    };
    for (cases) |c| {
        const o = resolve(c.set, try json(a, c.field), c.key, c.served, &buf);
        const r = switch (o) {
            .refused => |r| r,
            else => return error.TestExpectedRefusal,
        };
        try testing.expectEqual(c.code, r.code);
        try testing.expect(std.mem.indexOf(u8, r.msg, c.says) != null);
        try testing.expect(std.mem.indexOf(u8, r.msg, test_key) == null);
        if (c.key) |k| try testing.expect(std.mem.indexOf(u8, r.msg, k) == null);
    }
    const layers: Served = .{ .hidden = 4, .declined = null, .layers = true, .config_sha256 = sha };
    try testing.expect(resolve(&set, try json(a, "{\"profile\":\"layered\"}"), test_key, layers, &buf) == .selected);
    const run = resolve(&set, field, test_key ++ "\n", served, &buf);
    try testing.expect(run == .selected and run.selected.strength == 0.5);
    const zero = resolve(&set, try json(a, "{\"profile\":\"good\",\"strength\":0}"), test_key, served, &buf);
    try testing.expect(zero == .selected and zero.selected.strength == 0);
    const dflt = resolve(&set, try json(a, "{\"profile\":\"good\"}"), test_key, served, &buf);
    try testing.expect(dflt == .selected and dflt.selected.strength == 1.0 and dflt.selected.request().prefix == default_prefix);
    // A request that names no cache mode runs isolated, the default (the mode is the model's setting).
    try testing.expect(run.selected.request().prefix == default_prefix);
}

fn settingOf(a: std.mem.Allocator, text: []const u8) !AblationSetting {
    return AblationSetting.fromJson(try json(a, text));
}

test "ablation model setting: it runs without a key and may share the cache; one that cannot run says why" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var set = try testSet(testing.allocator, test_key);
    defer set.deinit();
    var sha: [64]u8 = undefined;
    @memcpy(&sha, sha_a);
    const served: Served = .{ .hidden = 4, .declined = null, .config_sha256 = sha };
    var buf: [256]u8 = undefined;
    const none: AblationSetting = .none;
    try testing.expect(settingFor(&none, &set, served, &buf) == .none);
    const shared = settingFor(&try settingOf(a, "{\"profile\":\"good\",\"strength\":0.5,\"prefix_cache\":\"shared\"}"), &set, served, &buf);
    try testing.expect(shared.selected.strength == 0.5 and shared.selected.request().prefix == .shared);
    const plain = settingFor(&try settingOf(a, "{\"profile\":\"good\"}"), &set, served, &buf);
    try testing.expect(plain.selected.strength == 1 and plain.selected.request().prefix == default_prefix);
    const cases = [_]struct { entry: []const u8, set: ?*const Set, served: Served, says: []const u8 }{
        .{ .entry = "{\"strength\":1}", .set = &set, .served = served, .says = "malformed: ablation.profile is required" },
        .{ .entry = "{\"profile\":\"good\"}", .set = null, .served = served, .says = "--ablation-profiles" },
        .{ .entry = "{\"profile\":\"nope\"}", .set = &set, .served = served, .says = "cannot run: unknown ablation profile 'nope'" },
        .{ .entry = "{\"profile\":\"good\"}", .set = &set, .served = .{ .hidden = 4, .declined = not_served, .config_sha256 = sha }, .says = "cannot run: this model does not serve ablation" },
    };
    for (cases) |c| {
        const got = settingFor(&try settingOf(a, c.entry), c.set, c.served, &buf);
        try testing.expect(std.mem.indexOf(u8, got.refused, c.says) != null);
    }
}

test "ablation refusal: a bad field is the client's error, a bad key an authentication error, a setting that cannot run the server's" {
    try testing.expectEqualStrings("invalid_request_error", bad("x").refused.errorType());
    try testing.expectEqualStrings("authentication_error", unauthorized("x").refused.errorType());
    try testing.expectEqualStrings("internal_error", unavailable("x").errorType());
}

test "ablation request: the key folds the strength in, never 0" {
    var set = try testSet(testing.allocator, test_key);
    defer set.deinit();
    const p = set.find("good").?;
    const a: Selected = .{ .profile = p, .strength = 1.0 };
    const b: Selected = .{ .profile = p, .strength = 0.5 };
    try testing.expect(a.request().key != b.request().key);
    try testing.expect(a.request().key != 0);
}

test "ablation launch: one flag alone is refused, neither is off" {
    try testing.expect((try launch(testing.allocator, testing.io, null, null)) == null);
    try testing.expectError(error.AblationFlagsIncomplete, launch(testing.allocator, testing.io, "/nonexistent", null));
    try testing.expectError(error.AblationFlagsIncomplete, launch(testing.allocator, testing.io, null, "/nonexistent"));
}

test "ablation key file: mode, length and trim rules" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(testing.io, &root_buf)];
    const a = testing.allocator;
    const path = try std.fs.path.join(a, &.{ root, "key" });
    defer a.free(path);
    const path_z = try a.dupeSentinel(u8, path, 0);
    defer a.free(path_z);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "key", .data = test_key ++ "\n" });
    _ = std.c.chmod(path_z, 0o644);
    try testing.expectError(error.GroupOrOtherAccess, readKey(a, path));
    _ = std.c.chmod(path_z, 0o600);
    var want: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(test_key, &want, .{});
    try testing.expectEqualSlices(u8, &want, &(try readKey(a, path)));
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "key", .data = "short\n" });
    try testing.expectError(error.TooShort, readKey(a, path));
    try testing.expectError(error.NotRegular, readKey(a, root));
    const link = try std.fs.path.join(a, &.{ root, "link" });
    defer a.free(link);
    const link_z = try a.dupeSentinel(u8, link, 0);
    defer a.free(link_z);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "key", .data = test_key });
    try testing.expect(std.c.symlink(path_z, link_z) == 0);
    try testing.expectError(error.NotRegular, readKey(a, link));
    try testing.expectError(error.Unreadable, readKey(a, "/nonexistent/key"));
}

test "ablation declined: a group whose workers would run a request plain, by another name than a model without ablation" {
    var binding: @import("../../engines/mlx/plugin/config.zig").Binding = .{ .table = undefined };
    var config: ModelConfig = .{ .plugin = &binding };
    try testing.expectEqualDeep(@as(?[]const u8, not_served), declined(&config));
    binding.parsed.caps.ablation = true;
    for ([_]?u32{ null, 1, 0 }, [_]?[]const u8{ null, null, not_split }) |slots, want| {
        config.dist_tensor_slots = slots;
        try testing.expectEqualDeep(want, declined(&config));
    }
    // Split by layers, as a `ModelTable.dist` plugin and as DeepSeek-V4.1.
    config = .{ .plugin = &binding, .dist_span = .{ .start = 0, .end = 1, .total = 2 } };
    try testing.expectEqualDeep(@as(?[]const u8, not_split), declined(&config));
    config = .{ .plugin = &binding };
    config.pairDsv41(.{ .lo = 1, .hi = 2, .worker = false });
    try testing.expectEqualDeep(@as(?[]const u8, not_split), declined(&config));
}

test "ablation model digest: hashed once per load, the cached value served after" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = "{\"a\":1}" });
    var lm: LoadedModel = undefined;
    lm.path = root;
    lm.config_digest_state = .init(0);
    const first = modelDigest(testing.io, &lm).?;
    // The file changes on disk; the load's digest does not.
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = "{\"a\":2}" });
    try testing.expectEqualSlices(u8, &first, &modelDigest(testing.io, &lm).?);
}

test "ablation header: names the profile and strength, header-safe" {
    var set = try testSet(testing.allocator, test_key);
    defer set.deinit();
    var buf: [256]u8 = undefined;
    const line = headerLine(&buf, .{ .profile = set.find("good").?, .strength = 0.5 });
    try testing.expect(std.mem.startsWith(u8, line, "X-Ablation: profile=good; strength=0.500; hash="));
    try testing.expect(std.mem.endsWith(u8, line, "\r\n"));
}
