//! A GLP (GGUF Layer Projection) control vector and the launch state a plugin's load reads. The vector is a few
//! hundred KB of per-layer unit directions that change a model's behaviour at inference without touching its weights:
//! `direction.N` takes `alpha` times its component out of the post-layer residual stream of layer N, so
//! `h <- h - alpha (h . d) d` (Arditi et al. 2024). The container is llama.cpp's control-vector file, GGUF v3 with
//! `glp.*` metadata; the reader gates below are the spec's (msuiche/weightless, `docs/spec/GLP.md`): an operation or a
//! site this reader does not implement is refused by name, never applied another way.

const std = @import("std");
const gguf = @import("../quant/gguf/gguf.zig");
const log = @import("../util/log.zig");
const dirMatches = @import("lora.zig").dirMatches;
const os_mutex = @import("../util/os_mutex.zig");
const Shared = @import("../util/shared.zig").Shared;

/// The sites a vector can be calibrated for. A direction is one site's: applied at another it degrades silently.
pub const Hook = enum {
    residual_stream_post_layer,
    ffn_out_pre_residual,
    attn_out_pre_residual,
    hc_fold_pre_engram,

    pub fn name(self: Hook) []const u8 {
        return @tagName(self);
    }
};

/// A rank-1 projective vector, read and checked.
pub const Vector = struct {
    hook: Hook,
    spec_version: u32,
    /// `n_embd` of every direction: the width of the stream at the hook.
    width: usize,
    /// Ascending; `directions[i * width ..]` is the unit direction of `layers[i]`.
    layers: []const u32,
    directions: []const f32,
    /// The file's `glp.alpha_default`: 1.0 removes the component exactly.
    alpha_default: f32,
    /// `general.name`, else the file's name.
    name: []const u8,
    /// `general.base_model.0.name`, else `glp.base_model`; empty when the file names none.
    base_model: []const u8,

    pub fn deinit(self: *Vector, a: std.mem.Allocator) void {
        a.free(self.layers);
        a.free(self.directions);
        a.free(self.name);
        a.free(self.base_model);
    }

    /// Layer `n`'s unit direction, null when the vector does not steer it.
    pub fn row(self: *const Vector, n: u32) ?[]const f32 {
        const by = struct {
            fn order(want: u32, have: u32) std.math.Order {
                return std.math.order(want, have);
            }
        }.order;
        const i = std.sort.binarySearch(u32, self.layers, n, by) orelse return null;
        return self.directions[i * self.width ..][0..self.width];
    }
};

/// `why` holds the refusal's text (NUL-terminated; `std.mem.sliceTo`).
pub const ReadError = error{ GlpRefused, OutOfMemory };

const max_bytes = 256 << 20;
/// `|‖d‖ - 1|` a unit direction may miss by: the writer's fp32 rounding is 1e-7, a corrupted or scaled file far more.
const unit_tol = 1e-3;

/// The file at `path` for a reader that applies at `served`.
pub fn read(a: std.mem.Allocator, io: std.Io, path: []const u8, served: Hook, why: []u8) ReadError!Vector {
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(max_bytes)) catch |e| return refuse(why, "{s}: unreadable ({s})", .{ std.fs.path.basename(path), @errorName(e) });
    defer a.free(bytes);
    return parse(a, bytes, std.fs.path.basename(path), served, why);
}

/// `bytes` (a GGUF v3 file) for a reader that applies at `served`; `label` names it in a refusal.
pub fn parse(a: std.mem.Allocator, bytes: []const u8, label: []const u8, served: Hook, why: []u8) ReadError!Vector {
    @memset(why, 0);
    var f = gguf.File.parse(a, bytes) catch |e| return refuse(why, "{s}: {s}", .{ label, switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.BadMagic => "not a GGUF file",
        error.UnsupportedVersion => "GGUF v3 only",
        error.Truncated => "truncated",
        error.BadValueType => "not a GGUF v3 file (a bad metadata value)",
        error.BadTensor => "not a GGUF v3 file (a bad tensor directory)",
        error.DuplicateKey => "a metadata key or a tensor name appears twice",
    } });
    defer f.deinit();
    if (f.version != 3) return refuse(why, "{s}: GGUF v3 only, this file is v{d}", .{ label, f.version });

    const mode = f.getString("glp.mode") orelse return refuse(why, "{s}: glp.mode is missing or not a string (an additive control vector and a projective one are different operations)", .{label});
    if (!std.mem.eql(u8, mode, "project")) return refuse(why, "{s}: glp.mode '{s}': this server applies projective vectors only", .{ label, clip(mode) });
    const hook_name = f.getString("glp.hook_point") orelse return refuse(why, "{s}: glp.hook_point is missing or not a string", .{label});
    const hook = std.meta.stringToEnum(Hook, hook_name) orelse return refuse(why, "{s}: glp.hook_point '{s}' names no site this server knows", .{ label, clip(hook_name) });
    if (hook != served) return refuse(why, "{s}: glp.hook_point '{s}': this server applies GLP vectors at {s} only", .{ label, hook.name(), served.name() });
    const spec_version = wholeMeta(&f, "glp.spec_version", 1) orelse return refuse(why, "{s}: glp.spec_version is not a whole number", .{label});
    if (spec_version < 1 or spec_version > 2) return refuse(why, "{s}: glp.spec_version {d} is not implemented by this reader (1 and 2 are)", .{ label, spec_version });
    const rank = wholeMeta(&f, "glp.rank", 1) orelse return refuse(why, "{s}: glp.rank is not a whole number", .{label});
    if (rank != 1) return refuse(why, "{s}: glp.rank {d}: this server applies rank-1 vectors only", .{ label, rank });
    for ([_][2][]const u8{
        .{ "glp.dir_scales", "per-direction alpha" },
        .{ "glp.layer_scales", "per-layer alpha" },
    }) |k| if (f.kv.contains(k[0])) return refuse(why, "{s}: {s} ({s}) is not served: one alpha for every steered layer", .{ label, k[0], k[1] });
    const alpha_default: f32 = @floatCast(realMeta(&f, "glp.alpha_default", 1.0) orelse return refuse(why, "{s}: glp.alpha_default is not a finite number", .{label}));
    if (!std.math.isFinite(alpha_default)) return refuse(why, "{s}: glp.alpha_default is not a finite number", .{label});
    if (f.getString("glp.derived_at")) |derived| {
        if (!std.mem.eql(u8, derived, hook_name)) log.warn("[glp] {s}: a transferred vector (derived at {s}, applied at {s})\n", .{ label, derived, hook_name });
    }

    const Row = struct { layer: u32, t: gguf.Tensor };
    var rows: std.ArrayList(Row) = .empty;
    defer rows.deinit(a);
    var width: ?usize = null;
    var it = f.tensors.iterator();
    while (it.next()) |e| {
        const name = e.key_ptr.*;
        if (!std.mem.startsWith(u8, name, "direction.")) continue;
        if (std.mem.indexOfScalarPos(u8, name, "direction.".len, '.') != null) return refuse(why, "{s}: tensor '{s}': a rank-k basis is not served, this server applies rank 1 only", .{ label, clip(name) });
        const layer = std.fmt.parseInt(u32, name["direction.".len..], 10) catch return refuse(why, "{s}: malformed tensor name '{s}' (direction.<N>)", .{ label, clip(name) });
        const t = e.value_ptr.*;
        if (t.n_dims != 1) return refuse(why, "{s}: {s} is not 1-D", .{ label, name });
        if (t.ty != .f32) return refuse(why, "{s}: {s} is not F32", .{ label, name });
        const w: usize = @intCast(t.dims[0]);
        if (width) |first| {
            if (first != w) return refuse(why, "{s}: the directions' widths differ ({d} and {d})", .{ label, first, w });
        } else width = w;
        try rows.append(a, .{ .layer = layer, .t = t });
    }
    const n_width = width orelse return refuse(why, "{s}: no direction.<N> tensors", .{label});
    std.mem.sortUnstable(Row, rows.items, {}, struct {
        fn lt(_: void, x: Row, y: Row) bool {
            return x.layer < y.layer;
        }
    }.lt);
    for (rows.items[1..], rows.items[0 .. rows.items.len - 1]) |x, y| if (x.layer == y.layer) return refuse(why, "{s}: direction.{d} appears twice", .{ label, x.layer });
    if (f.kv.get("glp.layer_ids_zero_based")) |v| {
        if (v != .string) return refuse(why, "{s}: glp.layer_ids_zero_based is not a comma list of layer ids", .{label});
        var listed = std.mem.splitScalar(u8, v.string, ',');
        var n: usize = 0;
        while (listed.next()) |tok| {
            const id = std.mem.trim(u8, tok, " \t\r\n");
            if (id.len == 0) continue;
            const want = std.fmt.parseInt(u32, id, 10) catch return refuse(why, "{s}: glp.layer_ids_zero_based is not a comma list of layer ids", .{label});
            if (n == rows.items.len or rows.items[n].layer != want) return refuse(why, "{s}: glp.layer_ids_zero_based disagrees with the direction tensors; re-export it", .{label});
            n += 1;
        }
        if (n != rows.items.len) return refuse(why, "{s}: glp.layer_ids_zero_based disagrees with the direction tensors; re-export it", .{label});
    }

    // Real directions never alias, so the rows cannot claim more than the data the file holds past its directory.
    var data_from = bytes.len;
    for (rows.items) |r| data_from = @min(data_from, @intFromPtr(r.t.data.ptr) - @intFromPtr(bytes.ptr));
    const claimed = std.math.mul(usize, rows.items.len, n_width) catch return refuse(why, "{s}: the directions claim more bytes than any file could hold", .{label});
    if (claimed * 4 > bytes.len - data_from)
        return refuse(why, "{s}: the directions claim {d} bytes and the file holds {d} past its directory", .{ label, claimed * 4, bytes.len - data_from });
    const directions = try a.alloc(f32, claimed);
    errdefer a.free(directions);
    for (rows.items, 0..) |r, i| {
        const dst = directions[i * n_width ..][0..n_width];
        var norm: f64 = 0;
        var nonzero = false;
        for (dst, 0..) |*o, j| {
            o.* = @bitCast(std.mem.readInt(u32, r.t.data[j * 4 ..][0..4], .little));
            if (!std.math.isFinite(o.*)) return refuse(why, "{s}: direction.{d} is not finite", .{ label, r.layer });
            if (o.* != 0) nonzero = true;
            norm += @as(f64, o.*) * o.*;
        }
        if (!nonzero) return refuse(why, "{s}: direction.{d} is zero", .{ label, r.layer });
        if (@abs(@sqrt(norm) - 1) > unit_tol) return refuse(why, "{s}: direction.{d} is not a unit vector (norm {d:.6}); alpha is never folded into a direction", .{ label, r.layer, @sqrt(norm) });
    }
    if (f.kv.get("glp.content_sha256")) |v| {
        var digest: [32]u8 = undefined;
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        for (rows.items) |r| h.update(r.t.data);
        h.final(&digest);
        if (v != .string or !std.mem.eql(u8, v.string, &std.fmt.bytesToHex(digest, .lower))) return refuse(why, "{s}: glp.content_sha256 does not match the direction tensors", .{label});
    }

    const layers = try a.alloc(u32, rows.items.len);
    errdefer a.free(layers);
    for (layers, rows.items) |*l, r| l.* = r.layer;
    const name = try a.dupe(u8, f.getString("general.name") orelse label);
    errdefer a.free(name);
    const base_model = try a.dupe(u8, f.getString("general.base_model.0.name") orelse f.getString("glp.base_model") orelse "");
    return .{
        .hook = hook,
        .spec_version = spec_version,
        .width = n_width,
        .layers = layers,
        .directions = directions,
        .alpha_default = alpha_default,
        .name = name,
        .base_model = base_model,
    };
}

fn refuse(why: []u8, comptime fmt: []const u8, args: anytype) error{ GlpRefused, OutOfMemory } {
    const n = if (std.fmt.bufPrint(why[0 .. why.len - 1], fmt, args)) |msg| msg.len else |_| why.len - 2;
    why[n] = 0;
    return error.GlpRefused;
}

fn clip(s: []const u8) []const u8 {
    return s[0..@min(s.len, 64)];
}

/// The key's whole-number value (an int, an integral float, a numeric string): `absent` when the file has no such
/// key, null when it has one that is none of those.
fn wholeMeta(f: *const gguf.File, key: []const u8, absent: u32) ?u32 {
    const x = realMeta(f, key, @floatFromInt(absent)) orelse return null;
    if (x < 0 or x > std.math.maxInt(u32) or @trunc(x) != x) return null;
    return @intFromFloat(x);
}

/// `wholeMeta` for any number.
fn realMeta(f: *const gguf.File, key: []const u8, absent: f64) ?f64 {
    const v = f.kv.get(key) orelse return absent;
    return switch (v) {
        .uint => |x| @floatFromInt(x),
        .int => |x| @floatFromInt(x),
        .float => |x| x,
        .string => |s| std.fmt.parseFloat(f64, s) catch null,
        else => null,
    };
}

/// What arms a model: the vector and the alpha it applies at (`--glp-alpha` or the list's entry, else the file's own).
pub const Armed = struct { vector: *const Vector, alpha: f32 };

/// Where a model's arm came from.
pub const ArmOrigin = enum { launch, settings };

const ArmEntry = struct { model_dir: []const u8, armed: Armed, origin: ArmOrigin };

/// Models armed at once: the launch arms one, a model's own list each loaded model it is written for.
pub const max_armed = 8;

const LaunchState = struct {
    mutex: os_mutex.Mutex = .{},
    n: u8 = 0,
    entries: [max_armed]ArmEntry = undefined,
};

pub const launch_shared = Shared(LaunchState, "glp_launch", .{}, @This());

/// Startup (`main.zig`): what the launch armed for `model_dir`; none clears every arm. Nothing here is freed
/// (process-lifetime).
pub fn setLaunch(model_dir: []const u8, armed: ?Armed) void {
    const st = launch_shared.get();
    st.mutex.lock();
    defer st.mutex.unlock();
    if (armed == null) {
        st.n = 0;
        return;
    }
    // Its list's arm, if one was written first, leaves: one arm stands for a model.
    remove(st, model_dir, .settings);
    put(st, .{ .model_dir = model_dir, .armed = armed.?, .origin = .launch });
}

/// What the model's own list arms `model_dir` with, in place of what the list armed before; none disarms it.
/// False when the launch arms that model (its arm stands) or no slot is left.
pub fn setSettings(model_dir: []const u8, armed: ?Armed) bool {
    const st = launch_shared.get();
    st.mutex.lock();
    defer st.mutex.unlock();
    remove(st, model_dir, .settings);
    const a = armed orelse return true;
    for (st.entries[0..st.n]) |e| if (e.origin == .launch and dirMatches(e.model_dir, model_dir)) return false;
    put(st, .{ .model_dir = model_dir, .armed = a, .origin = .settings });
    return true;
}

/// What arms a load of `model_dir`, the launch's or its list's: null when neither does.
pub fn launchFor(model_dir: []const u8) ?Armed {
    const st = launch_shared.get();
    st.mutex.lock();
    defer st.mutex.unlock();
    for (st.entries[0..st.n]) |e| if (dirMatches(e.model_dir, model_dir)) return e.armed;
    return null;
}

/// Where the arm of `model_dir` came from; null when nothing arms it.
pub fn armedOrigin(model_dir: []const u8) ?ArmOrigin {
    const st = launch_shared.get();
    st.mutex.lock();
    defer st.mutex.unlock();
    for (st.entries[0..st.n]) |e| if (dirMatches(e.model_dir, model_dir)) return e.origin;
    return null;
}

fn put(st: *LaunchState, e: ArmEntry) void {
    remove(st, e.model_dir, e.origin);
    if (st.n == max_armed) return;
    st.entries[st.n] = e;
    st.n += 1;
}

fn remove(st: *LaunchState, model_dir: []const u8, origin: ArmOrigin) void {
    var i: u8 = 0;
    while (i < st.n) {
        if (st.entries[i].origin == origin and dirMatches(st.entries[i].model_dir, model_dir)) {
            st.n -= 1;
            st.entries[i] = st.entries[st.n];
        } else i += 1;
    }
}

/// A layout-namespace suffix for the launch's vector on `model_dir` (hex, stable per vector and alpha), null when the
/// launch arms none for it: stored K/V computed under a vector mean nothing without it, so the SSD tier keeps them
/// apart.
pub fn launchNamespace(buf: []u8, model_dir: []const u8) ?[]const u8 {
    const armed = launchFor(model_dir) orelse return null;
    var h = std.hash.Wyhash.init(0x676c_705f_6e73);
    h.update(&std.mem.toBytes(armed.alpha));
    h.update(std.mem.sliceAsBytes(armed.vector.layers));
    h.update(std.mem.sliceAsBytes(armed.vector.directions));
    return std.fmt.bufPrint(buf, "glp-{x:0>16}", .{h.final()}) catch null;
}

/// What a request asks a forward to steer with: all zero = the model as it was loaded.
pub const Steer = @import("../../abi/plugin.zig").Glp;

/// A vector the server holds loaded for requests to name: the launch's (`--glp`), or one of a model's list. An
/// entry is never moved or freed, so a request may hold it for as long as it runs.
pub const Loaded = struct {
    /// A hash of the directions: one file is one entry, whatever it is called or where it sits.
    id: u64,
    /// The file it was read from, as a model's list names it; empty for one handed over already read.
    path: []const u8,
    vector: *const Vector,
    /// The alpha a request that names none gets: the list's or the launch's, else the file's.
    alpha_default: f32,
};

/// What the API reads of a loaded vector; the strings are the entry's and live as long as it does.
pub const Info = struct {
    id: u64,
    name: []const u8,
    /// The file it was read from; empty for one handed over already read.
    path: []const u8,
    layers: usize,
    first_layer: u32,
    last_layer: u32,
    width: usize,
    alpha_default: f32,
    base_model: []const u8,
    hook: Hook,
};

pub const max_loaded = 8;

const Registry = struct {
    /// A pthread mutex: a request's thread and the inference thread both reach the set, neither carrying an `Io`.
    mutex: os_mutex.Mutex = .{},
    n: u8 = 0,
    entries: [max_loaded]?*Loaded = @splat(null),
};

pub const registry_shared = Shared(Registry, "glp_registry", .{}, @This());

pub const RegisterError = error{ GlpRefused, GlpLoadedSetFull, OutOfMemory };

/// The launch's vector, among the ones a request may name.
pub fn installLaunch(armed: Armed) RegisterError!void {
    _ = try add(armed.vector, armed.alpha, null);
}

/// A vector the caller read, loaded for requests to name: one already loaded keeps its alpha; a ninth is refused.
/// The vector is kept, not copied.
pub fn load(v: *const Vector) RegisterError!*const Loaded {
    return add(v, null, null);
}

/// The vector at `path`, loaded for requests to name; `alpha` is the strength a request naming it without one
/// gets (null: the file's own).
pub fn register(gpa: std.mem.Allocator, io: std.Io, path: []const u8, alpha: ?f32, why: []u8) RegisterError!*const Loaded {
    const v = try gpa.create(Vector);
    errdefer gpa.destroy(v);
    v.* = try read(gpa, io, path, .residual_stream_post_layer, why);
    const loaded = add(v, alpha, path) catch |e| {
        v.deinit(gpa);
        return e;
    };
    if (loaded.vector != v) {
        v.deinit(gpa);
        gpa.destroy(v);
    }
    return loaded;
}

/// Drops a loaded vector from the set a request may name. Its memory stays: a request may hold it while it runs.
pub fn forget(id: u64) void {
    const reg = registry_shared.get();
    reg.mutex.lock();
    defer reg.mutex.unlock();
    var i: u8 = 0;
    while (i < reg.n) {
        if (reg.entries[i].?.id == id) {
            reg.n -= 1;
            reg.entries[i] = reg.entries[reg.n];
        } else i += 1;
    }
}

fn add(v: *const Vector, alpha_default: ?f32, from: ?[]const u8) RegisterError!*const Loaded {
    const reg = registry_shared.get();
    reg.mutex.lock();
    defer reg.mutex.unlock();
    const id = idOf(v);
    const path = if (from) |p| std.heap.c_allocator.dupe(u8, p) catch return error.OutOfMemory else "";
    for (reg.entries[0..reg.n]) |e| if (e.?.id == id) {
        if (alpha_default) |alpha| e.?.alpha_default = alpha;
        if (e.?.path.len == 0) e.?.path = path;
        return e.?;
    };
    if (reg.n == max_loaded) return error.GlpLoadedSetFull;
    const entry = try std.heap.c_allocator.create(Loaded);
    entry.* = .{ .id = id, .path = path, .vector = v, .alpha_default = alpha_default orelse v.alpha_default };
    reg.entries[reg.n] = entry;
    reg.n += 1;
    return entry;
}

/// A vector's id: its directions, hashed; never 0.
pub fn idOf(v: *const Vector) u64 {
    var h = std.hash.Wyhash.init(0x676c_705f_6964);
    h.update(std.mem.sliceAsBytes(v.layers));
    h.update(std.mem.sliceAsBytes(v.directions));
    return h.final() | 1;
}

/// The loaded vector itself, for the plugin that builds a forward's steering from it; it lives as long as the
/// server does.
pub fn vectorOf(id: u64) ?*const Vector {
    const reg = registry_shared.get();
    reg.mutex.lock();
    defer reg.mutex.unlock();
    for (reg.entries[0..reg.n]) |e| if (e.?.id == id) return e.?.vector;
    return null;
}

/// The loaded vector with that id.
pub fn find(id: u64) ?Info {
    const reg = registry_shared.get();
    reg.mutex.lock();
    defer reg.mutex.unlock();
    for (reg.entries[0..reg.n]) |e| if (e.?.id == id) return info(e.?);
    return null;
}

/// The loaded vector read from `path`: what a model's list names its entry by.
pub fn findByPath(path: []const u8) ?Info {
    const reg = registry_shared.get();
    reg.mutex.lock();
    defer reg.mutex.unlock();
    for (reg.entries[0..reg.n]) |e| if (std.mem.eql(u8, e.?.path, path)) return info(e.?);
    return null;
}

fn info(e: *const Loaded) Info {
    const v = e.vector;
    return .{
        .id = e.id,
        .path = e.path,
        .name = v.name,
        .layers = v.layers.len,
        .first_layer = v.layers[0],
        .last_layer = v.layers[v.layers.len - 1],
        .width = v.width,
        .alpha_default = e.alpha_default,
        .base_model = v.base_model,
        .hook = v.hook,
    };
}

/// An id as the API spells it: 16 lowercase hex digits.
pub fn idText(buf: *[16]u8, id: u64) []const u8 {
    return std.fmt.bufPrint(buf, "{x:0>16}", .{id}) catch unreachable;
}

/// The id `idText` spelled; null for anything else.
pub fn parseId(s: []const u8) ?u64 {
    if (s.len != 16) return null;
    for (s) |c| if (!std.ascii.isHex(c)) return null;
    return std.fmt.parseInt(u64, s, 16) catch null;
}

// ── tests ──
const testing = std.testing;

// The files these tests read come from the shared writer (`sdk/testing/glp_file.zig`).
const glp_file = @import("../testing/glp_file.zig");
const Value = glp_file.Value;
const Kv = glp_file.Kv;
const Dir = glp_file.Dir;
const ggufBytes = glp_file.bytes;
const contentHash = glp_file.contentHash;

const d1 = [_]f32{ 1, 0, 0, 0 };
const d2 = [_]f32{ 0, 1, 0, 0 };
const d3 = [_]f32{ 0, 0, 0.6, 0.8 };
const good_dirs = [_]Dir{ .{ .name = "direction.1", .data = &d1 }, .{ .name = "direction.2", .data = &d2 }, .{ .name = "direction.3", .data = &d3 } };

fn goodKvs(a: std.mem.Allocator, content: []const u8) ![]Kv {
    var out: std.ArrayList(Kv) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, &.{
        .{ .key = "general.architecture", .value = .{ .str = "controlvector" } },
        .{ .key = "general.name", .value = .{ .str = "glp-test" } },
        .{ .key = "general.base_model.count", .value = .{ .uint = 1 } },
        .{ .key = "general.base_model.0.name", .value = .{ .str = "org/base" } },
        .{ .key = "glp.spec_version", .value = .{ .uint = 1 } },
        .{ .key = "glp.mode", .value = .{ .str = "project" } },
        .{ .key = "glp.alpha_default", .value = .{ .float = 4.0 } },
        .{ .key = "glp.rank", .value = .{ .uint = 1 } },
        .{ .key = "glp.orthonormal", .value = .{ .boolean = true } },
        .{ .key = "glp.hook_point", .value = .{ .str = "residual_stream_post_layer" } },
        .{ .key = "glp.derived_at", .value = .{ .str = "residual_stream_post_layer" } },
        .{ .key = "glp.layer_ids_zero_based", .value = .{ .str = "1,2,3" } },
        .{ .key = "glp.content_sha256", .value = .{ .str = content } },
    });
    return out.toOwnedSlice(a);
}

/// `base` with `key` replaced (or added).
fn with(a: std.mem.Allocator, base: []const Kv, key: []const u8, value: Value) ![]Kv {
    var out: std.ArrayList(Kv) = .empty;
    var replaced = false;
    for (base) |kv| {
        if (std.mem.eql(u8, kv.key, key)) {
            try out.append(a, .{ .key = key, .value = value });
            replaced = true;
        } else try out.append(a, kv);
    }
    if (!replaced) try out.append(a, .{ .key = key, .value = value });
    return out.items;
}

fn without(a: std.mem.Allocator, base: []const Kv, key: []const u8) ![]Kv {
    var out: std.ArrayList(Kv) = .empty;
    for (base) |kv| if (!std.mem.eql(u8, kv.key, key)) try out.append(a, kv);
    return out.items;
}

const post_layer = Hook.residual_stream_post_layer;
var why_buf: [512]u8 = undefined;

fn whyText() []const u8 {
    return std.mem.sliceTo(&why_buf, 0);
}
fn hashFill(comptime c: u8) [64]u8 {
    return @splat(c);
}

test "glp reader: a rank-1 projective vector at the served hook reads as its layers, rows, alpha and provenance" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // Tensor order in the file is not layer order.
    const shuffled = [_]Dir{ good_dirs[1], good_dirs[2], good_dirs[0] };
    var v = try parse(a, try ggufBytes(a, try goodKvs(a, &try contentHash(&good_dirs)), &shuffled, 3), "v.gguf", post_layer, &why_buf);
    defer v.deinit(a);
    try testing.expectEqual(post_layer, v.hook);
    try testing.expectEqual(@as(u32, 1), v.spec_version);
    try testing.expectEqual(@as(usize, 4), v.width);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, v.layers);
    try testing.expectEqualSlices(f32, &d1, v.row(1).?);
    try testing.expectEqualSlices(f32, &d2, v.row(2).?);
    try testing.expectEqualSlices(f32, &d3, v.row(3).?);
    try testing.expect(v.row(0) == null and v.row(4) == null);
    try testing.expectEqual(@as(f32, 4.0), v.alpha_default);
    try testing.expectEqualStrings("glp-test", v.name);
    try testing.expectEqualStrings("org/base", v.base_model);
    // Blank entries in the layer list list nothing, as in the reference reader.
    const spaced = try with(a, try goodKvs(a, &try contentHash(&good_dirs)), "glp.layer_ids_zero_based", .{ .str = " 1, 2, 3, ," });
    var spaced_v = try parse(a, try ggufBytes(a, spaced, &good_dirs, 3), "v.gguf", post_layer, &why_buf);
    defer spaced_v.deinit(a);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, spaced_v.layers);
}

test "glp reader: direction.0 steers layer 0 at the post-layer site, and a bare file is spec 1, rank 1, alpha 1" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dirs = [_]Dir{.{ .name = "direction.0", .data = &d1 }};
    const bare = [_]Kv{
        .{ .key = "glp.mode", .value = .{ .str = "project" } },
        .{ .key = "glp.hook_point", .value = .{ .str = "residual_stream_post_layer" } },
    };
    var v = try parse(a, try ggufBytes(a, &bare, &dirs, 3), "v.gguf", post_layer, &why_buf);
    defer v.deinit(a);
    try testing.expectEqualSlices(u32, &.{0}, v.layers);
    try testing.expectEqualSlices(f32, &d1, v.row(0).?);
    try testing.expectEqual(@as(u32, 1), v.spec_version);
    try testing.expectEqual(@as(f32, 1.0), v.alpha_default);
    try testing.expectEqualStrings("v.gguf", v.name);
    try testing.expectEqualStrings("", v.base_model);
    // A version-2 file that carries neither a rank nor alpha multipliers is the rank-1 semantics.
    const v2 = try with(a, &bare, "glp.spec_version", .{ .uint = 2 });
    var w = try parse(a, try ggufBytes(a, v2, &dirs, 3), "v.gguf", post_layer, &why_buf);
    defer w.deinit(a);
    try testing.expectEqual(@as(u32, 2), w.spec_version);
}

test "glp reader: each off-spec file is refused by name and nothing of it is kept" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const good = try goodKvs(a, &try contentHash(&good_dirs));
    const plain = try without(a, try without(a, good, "glp.layer_ids_zero_based"), "glp.content_sha256");
    const non_unit = [_]Dir{.{ .name = "direction.1", .data = &.{ 2, 0, 0, 0 } }};
    const Case = struct {
        says: []const u8,
        kvs: []const Kv = &.{},
        dirs: []const Dir = &good_dirs,
        version: u32 = 3,
        raw: ?[]const u8 = null,
    };
    const cases = [_]Case{
        .{ .says = "not a GGUF file", .raw = "GGUB" },
        .{ .says = "truncated", .raw = (try ggufBytes(a, good, &good_dirs, 3))[0..20] },
        .{ .says = "GGUF v3", .version = 2 },
        .{ .says = "glp.mode", .kvs = try without(a, good, "glp.mode") },
        .{ .says = "glp.mode", .kvs = try with(a, good, "glp.mode", .{ .str = "add" }) },
        .{ .says = "glp.mode", .kvs = try with(a, good, "glp.mode", .{ .str = "rotate" }) },
        .{ .says = "glp.hook_point", .kvs = try without(a, good, "glp.hook_point") },
        .{ .says = "glp.hook_point", .kvs = try with(a, good, "glp.hook_point", .{ .str = "ffn_out_pre_residual" }) },
        .{ .says = "glp.hook_point", .kvs = try with(a, good, "glp.hook_point", .{ .str = "the_ffn_write" }) },
        .{ .says = "glp.spec_version", .kvs = try with(a, good, "glp.spec_version", .{ .uint = 0 }) },
        .{ .says = "glp.spec_version", .kvs = try with(a, good, "glp.spec_version", .{ .uint = 3 }) },
        .{ .says = "glp.spec_version", .kvs = try with(a, good, "glp.spec_version", .{ .str = "7" }) },
        .{ .says = "glp.rank", .kvs = try with(a, good, "glp.rank", .{ .uint = 2 }) },
        .{ .says = "glp.dir_scales", .kvs = try with(a, good, "glp.dir_scales", .{ .str = "1" }) },
        .{ .says = "glp.layer_scales", .kvs = try with(a, good, "glp.layer_scales", .{ .str = "1:0.5" }) },
        .{ .says = "rank-k", .dirs = &.{ good_dirs[0], .{ .name = "direction.1.1", .data = &d2 } } },
        .{ .says = "malformed", .dirs = &.{ good_dirs[0], .{ .name = "direction.x", .data = &d2 } } },
        .{ .says = "no direction", .dirs = &.{.{ .name = "token_embd", .data = &d1 }} },
        .{ .says = "twice", .dirs = &.{ good_dirs[0], .{ .name = "direction.01", .data = &d2 } } },
        .{ .says = "claim", .kvs = plain, .dirs = &.{ good_dirs[0], .{ .name = "direction.2", .data = &d2, .at = 0 }, .{ .name = "direction.3", .data = &d3, .at = 0 } } },
        .{ .says = "1-D", .dirs = &.{ good_dirs[0], .{ .name = "direction.2", .data = &d2, .dims = &.{ 1, 4 } } } },
        .{ .says = "F32", .dirs = &.{ good_dirs[0], .{ .name = "direction.2", .data = &d2, .ty = 1 } } },
        .{ .says = "width", .dirs = &.{ good_dirs[0], .{ .name = "direction.2", .data = &.{ 1, 0, 0 } } } },
        .{ .says = "zero", .dirs = &.{ good_dirs[0], .{ .name = "direction.2", .data = &.{ 0, 0, 0, 0 } } } },
        .{ .says = "finite", .dirs = &.{ good_dirs[0], .{ .name = "direction.2", .data = &.{ std.math.nan(f32), 0, 0, 0 } } } },
        .{ .says = "unit", .dirs = &non_unit },
        .{ .says = "glp.layer_ids_zero_based", .kvs = try with(a, good, "glp.layer_ids_zero_based", .{ .str = "1,2" }) },
        .{ .says = "glp.layer_ids_zero_based", .kvs = try with(a, good, "glp.layer_ids_zero_based", .{ .str = "1,two,3" }) },
        .{ .says = "glp.content_sha256", .kvs = try with(a, good, "glp.content_sha256", .{ .str = &hashFill('0') }) },
        .{ .says = "glp.content_sha256", .kvs = try with(a, good, "glp.content_sha256", .{ .str = &hashFill('z') }) },
        .{ .says = "glp.alpha_default", .kvs = try with(a, good, "glp.alpha_default", .{ .float = std.math.nan(f32) }) },
        .{ .says = "glp.alpha_default", .kvs = try with(a, good, "glp.alpha_default", .{ .str = "strong" }) },
    };
    for (cases) |c| {
        // Other tensors go with neither the layer list nor the hash of the good ones.
        const meta = if (c.kvs.len > 0) c.kvs else if (c.dirs.len == good_dirs.len) good else plain;
        const bytes = c.raw orelse try ggufBytes(a, meta, c.dirs, c.version);
        try testing.expectError(error.GlpRefused, parse(a, bytes, "v.gguf", post_layer, &why_buf));
        const msg = whyText();
        if (std.mem.indexOf(u8, msg, c.says) == null) {
            std.debug.print("wanted '{s}' in: {s}\n", .{ c.says, msg });
            return error.TestUnexpectedResult;
        }
    }
    // A vector for a site this reader does not apply at is refused there and served by its own.
    const ffn = try with(a, good, "glp.hook_point", .{ .str = "ffn_out_pre_residual" });
    const bytes = try ggufBytes(a, ffn, &good_dirs, 3);
    try testing.expectError(error.GlpRefused, parse(a, bytes, "v.gguf", post_layer, &why_buf));
    try testing.expect(std.mem.indexOf(u8, whyText(), "residual_stream_post_layer") != null);
    var other = try parse(a, bytes, "v.gguf", .ffn_out_pre_residual, &why_buf);
    defer other.deinit(a);
    try testing.expectEqual(Hook.ffn_out_pre_residual, other.hook);
}

test "glp launch: the vector steers its model only, alpha overrides the file, and the namespace follows both" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    defer setLaunch("", null);
    const bytes = try ggufBytes(arena.allocator(), try goodKvs(arena.allocator(), &try contentHash(&good_dirs)), &good_dirs, 3);
    var v = try parse(a, bytes, "v.gguf", post_layer, &why_buf);
    defer v.deinit(a);
    var ns_buf: [64]u8 = undefined;
    try testing.expect(launchFor("/models/base") == null);
    try testing.expect(launchNamespace(&ns_buf, "/models/base") == null);
    setLaunch("/models/base", .{ .vector = &v, .alpha = 1.5 });
    try testing.expect(launchFor("/models/other") == null);
    try testing.expect(launchNamespace(&ns_buf, "/models/other") == null);
    const armed = launchFor("/models/base").?;
    try testing.expect(armed.vector == &v and armed.alpha == 1.5);
    var first_buf: [64]u8 = undefined;
    const first = try a.dupe(u8, launchNamespace(&first_buf, "/models/base").?);
    defer a.free(first);
    try testing.expectEqualStrings(first, launchNamespace(&ns_buf, "/models/base").?);
    setLaunch("/models/base", .{ .vector = &v, .alpha = 2.0 });
    const rescaled = try a.dupe(u8, launchNamespace(&ns_buf, "/models/base").?);
    defer a.free(rescaled);
    try testing.expect(!std.mem.eql(u8, first, rescaled));
    // The same alpha, another direction: another namespace.
    setLaunch("/models/base", .{ .vector = &v, .alpha = 1.5 });
    @constCast(v.directions)[0] = 0;
    try testing.expect(!std.mem.eql(u8, first, launchNamespace(&ns_buf, "/models/base").?));
    @constCast(v.directions)[0] = 1;
    setLaunch("", null);
    try testing.expect(launchFor("/models/base") == null);
}

test "glp arms: a model's own list arms it as the launch would, each model its own, and the launch's arm stands" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    defer setLaunch("", null);
    const bytes = try ggufBytes(arena.allocator(), try goodKvs(arena.allocator(), &try contentHash(&good_dirs)), &good_dirs, 3);
    var v = try parse(a, bytes, "v.gguf", post_layer, &why_buf);
    defer v.deinit(a);
    setLaunch("/models/base", .{ .vector = &v, .alpha = 1 });
    // The list cannot arm a model the launch arms.
    try testing.expect(!setSettings("/models/base", .{ .vector = &v, .alpha = 2 }));
    try testing.expect(launchFor("/models/base").?.alpha == 1);
    // Another model, armed by its list: both stand, each for its own dir, and the namespace follows.
    try testing.expect(setSettings("/models/other", .{ .vector = &v, .alpha = 2 }));
    try testing.expect(launchFor("/models/other").?.alpha == 2);
    try testing.expect(launchFor("/models/third") == null);
    var ns_buf: [64]u8 = undefined;
    try testing.expect(launchNamespace(&ns_buf, "/models/other") != null);
    // Armed again by its list the new arm replaces the old; cleared, nothing arms it, and the launch's stays.
    try testing.expect(setSettings("/models/other", .{ .vector = &v, .alpha = 3 }));
    try testing.expect(launchFor("/models/other").?.alpha == 3);
    try testing.expect(setSettings("/models/other", null));
    try testing.expect(launchFor("/models/other") == null);
    try testing.expect(launchFor("/models/base").?.alpha == 1);
    // A model its list armed first keeps the launch's arm alone.
    try testing.expect(setSettings("/models/late", .{ .vector = &v, .alpha = 2 }));
    setLaunch("/models/late", .{ .vector = &v, .alpha = 1 });
    try testing.expect(launchFor("/models/late").?.alpha == 1 and armedOrigin("/models/late") == .launch);
}

test "glp loaded set: a file loads once under its content id, the launch's is one of them, and a full set refuses the next" {
    const a = std.heap.c_allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    defer registry_shared.get().* = .{};
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var root: [std.fs.max_path_bytes]u8 = undefined;
    const dir = root[0..try tmp.dir.realPath(testing.io, &root)];
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const d4 = [_]f32{ -1, 0, 0, 0 };
    const sets = [_][]const Dir{
        &.{good_dirs[0]}, &.{ good_dirs[0], good_dirs[1] }, &.{good_dirs[1]}, &.{good_dirs[2]},
        &.{ good_dirs[0], good_dirs[2] }, &.{ good_dirs[1], good_dirs[2] }, &.{ good_dirs[0], good_dirs[1], good_dirs[2] },
        &.{.{ .name = "direction.4", .data = &d4 }}, &.{ good_dirs[2], .{ .name = "direction.4", .data = &d4 } },
    };
    // Each set's own metadata, with no layer list to disagree with its tensors.
    const setKvs = struct {
        fn kvs(al: std.mem.Allocator, dirs: []const Dir) ![]Kv {
            return without(al, try goodKvs(al, &try contentHash(dirs)), "glp.layer_ids_zero_based");
        }
    }.kvs;
    var paths: [sets.len][]const u8 = undefined;
    for (sets, 0..) |dirs, i| {
        try tmp.dir.writeFile(testing.io, .{ .sub_path = try std.fmt.allocPrint(aa, "v{d}.gguf", .{i}), .data = try ggufBytes(aa, try setKvs(aa, dirs), dirs, 3) });
        paths[i] = try std.fmt.allocPrint(aa, "{s}/v{d}.gguf", .{ dir, i });
    }
    // The same directions under another name, and a file the reader refuses.
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "again.gguf", .data = try ggufBytes(aa, try setKvs(aa, sets[0]), sets[0], 3) });
    const again_path = try std.fmt.allocPrint(aa, "{s}/again.gguf", .{dir});
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "bad.gguf", .data = try ggufBytes(aa, try without(aa, try setKvs(aa, sets[0]), "glp.mode"), sets[0], 3) });
    const bad_path = try std.fmt.allocPrint(aa, "{s}/bad.gguf", .{dir});
    var why: [512]u8 = undefined;

    const first = try register(a, io, paths[0], null, &why);
    try testing.expect(first.alpha_default == 4.0 and first.vector.layers.len == 1);
    try testing.expect(try register(a, io, again_path, null, &why) == first);
    // The same file named with its own alpha: still one entry, at that alpha.
    try testing.expect(try register(a, io, again_path, 0.5, &why) == first and first.alpha_default == 0.5);
    const second = try register(a, io, paths[1], null, &why);
    try testing.expect(second != first and second.id != first.id and second.vector.layers.len == 2);
    try testing.expectEqual(first.id, find(first.id).?.id);
    try testing.expectEqual(@as(usize, 2), find(second.id).?.layers);
    try testing.expect(find(0) == null and find(0xdead) == null);
    try testing.expectError(error.GlpRefused, register(a, io, bad_path, null, &why));
    try testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&why, 0), "glp.mode") != null);
    // No file at all: refused by name too.
    const no_file = try std.fmt.allocPrint(aa, "{s}/no-such.gguf", .{dir});
    try testing.expectError(error.GlpRefused, register(a, io, no_file, null, &why));
    try testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&why, 0), "no-such.gguf: unreadable") != null);

    // The launch's vector is one of the set: the same directions are the same entry, at the launch's alpha.
    const v = try a.create(Vector);
    defer a.destroy(v);
    v.* = try parse(a, try ggufBytes(aa, try setKvs(aa, sets[0]), sets[0], 3), "v0.gguf", post_layer, &why);
    try installLaunch(.{ .vector = v, .alpha = 0.25 });
    try testing.expect(find(idOf(v)).?.alpha_default == 0.25);

    // A dropped entry frees its slot for the next vector.
    forget(second.id);
    try testing.expect(find(second.id) == null);
    for (paths[2 .. sets.len - 1]) |p| _ = try register(a, io, p, null, &why);
    _ = try register(a, io, paths[sets.len - 1], null, &why);
    try testing.expectEqual(@as(u8, max_loaded), registry_shared.get().n);
    try testing.expectError(error.GlpLoadedSetFull, register(a, io, paths[1], null, &why));
}

test "glp steer: the default state keys nothing; off, and every vector and alpha, key their own state" {
    try testing.expect((Steer{}).isDefault() and (Steer{}).key() == 0);
    const off = Steer{ .off = true };
    const on = Steer{ .vector = 7, .alpha = 1 };
    try testing.expect(!off.isDefault() and !on.isDefault());
    try testing.expect(off.key() != 0 and on.key() != 0 and off.key() != on.key());
    try testing.expect(on.key() != (Steer{ .vector = 7, .alpha = 0.5 }).key());
    try testing.expect(on.key() != (Steer{ .vector = 8, .alpha = 1 }).key());
    // The id as the API spells it: 16 hex digits, read back whole; anything else is no id.
    var buf: [16]u8 = undefined;
    try testing.expectEqualStrings("0000000000001234", idText(&buf, 0x1234));
    try testing.expectEqual(@as(u64, 0x1234), parseId("0000000000001234").?);
    try testing.expect(parseId("123") == null and parseId("nothex0000000000") == null and parseId("") == null);
}
