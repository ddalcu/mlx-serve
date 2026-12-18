//! A GLP (GGUF Layer Projection) control vector and the arm state a plugin's load reads. The vector is a few hundred KB
//! of per-layer unit directions that change a model's behaviour at inference without touching its weights:
//! `direction.N` takes `alpha` times its component out of the post-layer residual stream of layer N, so
//! `h <- h - alpha (h . d) d` (Arditi et al. 2024). The container is llama.cpp's control-vector file, GGUF v3 with
//! `glp.*` metadata; the reader gates below are the spec's (msuiche/weightless, `docs/spec/GLP.md`): an operation or a
//! site this reader does not implement is refused by name, never applied another way.

const std = @import("std");
const gguf = @import("../quant/gguf/gguf.zig");
const dirMatches = @import("lora.zig").dirMatches;
const os_mutex = @import("../util/os_mutex.zig");
const Shared = @import("../util/shared.zig").Shared;

/// The hook sites this server applies a vector at: a direction belongs to one site, applied at another it degrades silently.
pub const hook = "residual_stream_post_layer";
pub const hook_hc_fold = "hc_fold_pre_engram";

pub const Hook = enum {
    residual_stream_post_layer,
    hc_fold_pre_engram,

    pub fn name(self: Hook) []const u8 {
        return switch (self) {
            .residual_stream_post_layer => hook,
            .hc_fold_pre_engram => hook_hc_fold,
        };
    }

    pub fn parse(s: []const u8) ?Hook {
        if (std.mem.eql(u8, s, hook)) return .residual_stream_post_layer;
        if (std.mem.eql(u8, s, hook_hc_fold)) return .hc_fold_pre_engram;
        return null;
    }
};

/// A rank-1 projective vector, read and checked.
pub const Vector = struct {
    /// `n_embd` of every direction: the width of the stream at the hook.
    width: usize,
    /// Ascending; `directions[i * width ..]` is the unit direction of `layers[i]`.
    layers: []const u32,
    directions: []const f32,
    /// The file's `glp.alpha_default`: 1.0 removes the component exactly.
    alpha_default: f32,
    /// `general.name`, else the file's name.
    name: []const u8,
    /// The hook site declared by `glp.hook_point`.
    hook: Hook = .residual_stream_post_layer,
    allocator: ?std.mem.Allocator = null,
    refs: std.atomic.Value(usize) = .init(1),

    pub fn deinit(self: *Vector, a: std.mem.Allocator) void {
        a.free(self.layers);
        a.free(self.directions);
        a.free(self.name);
    }
};

/// `why` holds the refusal's text (NUL-terminated; `std.mem.sliceTo`).
pub const ReadError = error{ GlpRefused, OutOfMemory };

const max_bytes = 256 << 20;
/// `|‖d‖ - 1|` a unit direction may miss by: the writer's fp32 rounding is 1e-7, a corrupted or scaled file far more.
const unit_tol = 1e-3;

/// The file at `path`.
pub fn read(a: std.mem.Allocator, io: std.Io, path: []const u8, why: []u8) ReadError!Vector {
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(max_bytes)) catch |e| return refuse(why, "unreadable ({s})", .{@errorName(e)});
    defer a.free(bytes);
    return parse(a, bytes, std.fs.path.basename(path), why);
}

/// `bytes` (a GGUF v3 file); `label` names it in a refusal.
pub fn parse(a: std.mem.Allocator, bytes: []const u8, label: []const u8, why: []u8) ReadError!Vector {
    @memset(why, 0);
    var f = gguf.File.parse(a, bytes) catch |e| return refuse(why, "{s}: {s}", .{ label, switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.BadMagic => "not a GGUF file",
        error.UnsupportedVersion => "GGUF v3 only",
        error.Truncated => "truncated",
        error.BadValueType => "not a GGUF v3 file (a bad metadata value)",
        error.BadTensor => "not a GGUF v3 file (a bad tensor directory)",
        error.DuplicateKey => "a metadata key appears twice",
    } });
    defer f.deinit();
    if (f.version != 3) return refuse(why, "{s}: GGUF v3 only, this file is v{d}", .{ label, f.version });

    const mode = f.getString("glp.mode") orelse return refuse(why, "{s}: glp.mode is missing or not a string (an additive control vector and a projective one are different operations)", .{label});
    if (!std.mem.eql(u8, mode, "project")) return refuse(why, "{s}: glp.mode '{s}': this server applies projective vectors only", .{ label, clip(mode) });
    const hook_point = f.getString("glp.hook_point") orelse return refuse(why, "{s}: glp.hook_point is missing or not a string", .{label});
    const parsed_hook = Hook.parse(hook_point) orelse return refuse(why, "{s}: glp.hook_point '{s}': this server applies GLP vectors at " ++ hook ++ " or " ++ hook_hc_fold ++ " only", .{ label, clip(hook_point) });
    const spec_version = wholeMeta(&f, "glp.spec_version", 1) orelse return refuse(why, "{s}: glp.spec_version is not a whole number", .{label});
    if (spec_version < 1 or spec_version > 3) return refuse(why, "{s}: glp.spec_version {d} is not implemented by this reader (1, 2 and 3 are)", .{ label, spec_version });
    if (parsed_hook == .hc_fold_pre_engram and spec_version < 3) return refuse(why, "{s}: glp.spec_version {d}: " ++ hook_hc_fold ++ " requires glp.spec_version 3", .{ label, spec_version });
    const rank = wholeMeta(&f, "glp.rank", 1) orelse return refuse(why, "{s}: glp.rank is not a whole number", .{label});
    if (rank != 1) return refuse(why, "{s}: glp.rank {d}: this server applies rank-1 vectors only", .{ label, rank });
    for ([_][2][]const u8{
        .{ "glp.dir_scales", "per-direction alpha" },
        .{ "glp.layer_scales", "per-layer alpha" },
    }) |k| if (f.kv.contains(k[0])) return refuse(why, "{s}: {s} ({s}) is not served: one alpha for every steered layer", .{ label, k[0], k[1] });
    const alpha_default: f32 = @floatCast(realMeta(&f, "glp.alpha_default", 1.0) orelse return refuse(why, "{s}: glp.alpha_default is not a finite number", .{label}));
    if (!std.math.isFinite(alpha_default)) return refuse(why, "{s}: glp.alpha_default is not a finite number", .{label});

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
    if (parsed_hook == .hc_fold_pre_engram and rows.items[0].layer == 0) return refuse(why, "{s}: direction.0 is invalid at " ++ hook_hc_fold, .{label});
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

    const directions = try a.alloc(f32, rows.items.len * n_width);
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
    return .{
        .width = n_width,
        .layers = layers,
        .directions = directions,
        .alpha_default = alpha_default,
        .name = try a.dupe(u8, f.getString("general.name") orelse label),
        .hook = parsed_hook,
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

/// What a steered request folds into its prefix-cache variant: its entries never meet a plain request's. A different
/// vector needs a new load, which starts a new cache and SSD root (`launchNamespace`), so one constant suffices.
pub const cache_variant: u64 = 0x676c_7076_6563_746f;

/// What arms a model: the vector and the alpha it applies at (`--glp-alpha` or the model's saved alpha, else the file's own).
pub const Armed = struct { vector: *const Vector, alpha: f32 };

fn retainVector(vector: *const Vector) void {
    _ = @constCast(vector).refs.fetchAdd(1, .monotonic);
}

/// Drop a reference returned by `launchFor`, or the global arm state's own.
pub fn releaseVector(vector: *const Vector) void {
    const mutable = @constCast(vector);
    if (mutable.refs.fetchSub(1, .acq_rel) != 1) return;
    if (mutable.allocator) |a| {
        mutable.deinit(a);
        a.destroy(mutable);
    }
}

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

/// Startup (`main.zig`): what the launch armed for `model_dir`; none clears every arm.
pub fn setLaunch(model_dir: []const u8, armed: ?Armed) void {
    const st = launch_shared.get();
    st.mutex.lock();
    defer st.mutex.unlock();
    if (armed == null) {
        for (st.entries[0..st.n]) |e| releaseVector(e.armed.vector);
        st.n = 0;
        return;
    }
    // Its list's arm, if one was written first, leaves: one arm stands for a model.
    const previous = remove(st, model_dir, .settings);
    defer if (previous) |old| releaseVector(old.vector);
    _ = put(st, .{ .model_dir = model_dir, .armed = armed.?, .origin = .launch });
}

/// What the model's own list arms `model_dir` with, in place of what the list armed before; none disarms it.
/// False when the launch arms that model (its arm stands) or no slot is left.
pub fn setSettings(model_dir: []const u8, armed: ?Armed) bool {
    const st = launch_shared.get();
    st.mutex.lock();
    defer st.mutex.unlock();
    if (armed == null) {
        const previous = remove(st, model_dir, .settings);
        if (previous) |old| releaseVector(old.vector);
        return true;
    }
    for (st.entries[0..st.n]) |e| if (e.origin == .launch and dirMatches(e.model_dir, model_dir)) {
        const previous = remove(st, model_dir, .settings);
        if (previous) |old| releaseVector(old.vector);
        return false;
    };
    return put(st, .{ .model_dir = model_dir, .armed = armed.?, .origin = .settings });
}

/// What arms a load of `model_dir`, the launch's or its list's: null when neither does.
/// The caller releases the vector after its synchronous use.
pub fn launchFor(model_dir: []const u8) ?Armed {
    const st = launch_shared.get();
    st.mutex.lock();
    defer st.mutex.unlock();
    for (st.entries[0..st.n]) |e| if (dirMatches(e.model_dir, model_dir)) {
        retainVector(e.armed.vector);
        return e.armed;
    };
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

fn put(st: *LaunchState, e: ArmEntry) bool {
    const previous = remove(st, e.model_dir, e.origin);
    if (st.n == max_armed) {
        if (previous) |old| if (old.vector != e.armed.vector) releaseVector(old.vector);
        releaseVector(e.armed.vector);
        return false;
    }
    // Re-arming the same vector transfers the old entry's reference to the
    // new one; replacing it releases the old entry after the swap is known.
    if (previous) |old| if (old.vector != e.armed.vector) releaseVector(old.vector);
    st.entries[st.n] = e;
    st.n += 1;
    return true;
}

fn remove(st: *LaunchState, model_dir: []const u8, origin: ArmOrigin) ?Armed {
    var previous: ?Armed = null;
    var i: u8 = 0;
    while (i < st.n) {
        if (st.entries[i].origin == origin and dirMatches(st.entries[i].model_dir, model_dir)) {
            if (previous) |old| releaseVector(old.vector);
            previous = st.entries[i].armed;
            st.n -= 1;
            st.entries[i] = st.entries[st.n];
        } else i += 1;
    }
    return previous;
}

/// A layout-namespace suffix for the launch's vector on `model_dir` (hex, stable per vector and alpha), null when the
/// launch arms none for it: stored K/V computed under a vector mean nothing without it, so the SSD tier keeps them
/// apart.
pub fn launchNamespace(buf: []u8, model_dir: []const u8) ?[]const u8 {
    const armed = launchFor(model_dir) orelse return null;
    defer releaseVector(armed.vector);
    var h = std.hash.Wyhash.init(0x676c_705f_6e73);
    h.update(&.{@intFromEnum(armed.vector.hook)});
    h.update(&std.mem.toBytes(armed.alpha));
    h.update(std.mem.sliceAsBytes(armed.vector.layers));
    h.update(std.mem.sliceAsBytes(armed.vector.directions));
    return std.fmt.bufPrint(buf, "glp-{x:0>16}", .{h.final()}) catch null;
}

// ── tests ──
const testing = std.testing;
const glp_file = @import("../testing/glp_file.zig");
const Kv = glp_file.Kv;
const Value = glp_file.Value;
const Dir = glp_file.Dir;

const d1 = [_]f32{ 1, 0, 0, 0 };
const d2 = [_]f32{ 0, 1, 0, 0 };
const d3 = [_]f32{ 0, 0, 0.6, 0.8 };
const good_dirs = [_]Dir{ .{ .name = "direction.1", .data = &d1 }, .{ .name = "direction.2", .data = &d2 }, .{ .name = "direction.3", .data = &d3 } };

fn goodKvs(a: std.mem.Allocator) ![]Kv {
    return a.dupe(Kv, &.{
        .{ .key = "general.architecture", .value = .{ .str = "controlvector" } },
        .{ .key = "general.name", .value = .{ .str = "glp-test" } },
        .{ .key = "glp.spec_version", .value = .{ .uint = 1 } },
        .{ .key = "glp.mode", .value = .{ .str = "project" } },
        .{ .key = "glp.alpha_default", .value = .{ .float = 4.0 } },
        .{ .key = "glp.rank", .value = .{ .uint = 1 } },
        .{ .key = "glp.hook_point", .value = .{ .str = hook } },
        .{ .key = "glp.layer_ids_zero_based", .value = .{ .str = "1,2,3" } },
        .{ .key = "glp.content_sha256", .value = .{ .str = try a.dupe(u8, &try glp_file.contentHash(&good_dirs)) } },
    });
}

/// `base` with `key` replaced (or added).
fn with(a: std.mem.Allocator, base: []const Kv, key: []const u8, value: Value) ![]Kv {
    var out: std.ArrayList(Kv) = .empty;
    for (base) |kv| if (!std.mem.eql(u8, kv.key, key)) try out.append(a, kv);
    try out.append(a, .{ .key = key, .value = value });
    return out.items;
}

fn without(a: std.mem.Allocator, base: []const Kv, key: []const u8) ![]Kv {
    var out: std.ArrayList(Kv) = .empty;
    for (base) |kv| if (!std.mem.eql(u8, kv.key, key)) try out.append(a, kv);
    return out.items;
}

var why_buf: [512]u8 = undefined;

fn goodVector(a: std.mem.Allocator) !Vector {
    return parse(a, try glp_file.bytes(a, try goodKvs(a), &good_dirs, 3), "v.gguf", &why_buf);
}

test "glp reader: a rank-1 projective vector reads as its layers, directions, alpha and name, in any tensor order" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const shuffled = [_]Dir{ good_dirs[1], good_dirs[2], good_dirs[0] };
    const v = try parse(a, try glp_file.bytes(a, try goodKvs(a), &shuffled, 3), "v.gguf", &why_buf);
    try testing.expectEqual(@as(usize, 4), v.width);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, v.layers);
    try testing.expectEqualSlices(f32, &(d1 ++ d2 ++ d3), v.directions);
    try testing.expectEqual(@as(f32, 4.0), v.alpha_default);
    try testing.expectEqualStrings("glp-test", v.name);
    // Blank entries in the layer list list nothing, as in the reference reader.
    const spaced = try with(a, try goodKvs(a), "glp.layer_ids_zero_based", .{ .str = " 1, 2, 3, ," });
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, (try parse(a, try glp_file.bytes(a, spaced, &good_dirs, 3), "v.gguf", &why_buf)).layers);
    // A bare file is spec 1, rank 1, alpha 1, named by its file; spec 2 without rank-k keys reads the same.
    const bare = [_]Kv{ .{ .key = "glp.mode", .value = .{ .str = "project" } }, .{ .key = "glp.hook_point", .value = .{ .str = hook } } };
    const zero = [_]Dir{.{ .name = "direction.0", .data = &d1 }};
    const b = try parse(a, try glp_file.bytes(a, &bare, &zero, 3), "v.gguf", &why_buf);
    try testing.expectEqualSlices(u32, &.{0}, b.layers);
    try testing.expectEqual(@as(f32, 1.0), b.alpha_default);
    try testing.expectEqualStrings("v.gguf", b.name);
    _ = try parse(a, try glp_file.bytes(a, try with(a, &bare, "glp.spec_version", .{ .uint = 2 }), &zero, 3), "v.gguf", &why_buf);
    // Spec 3 hc_fold_pre_engram parses with its hook tag intact.
    const fold_kvs = try with(a, try with(a, try goodKvs(a), "glp.spec_version", .{ .uint = 3 }), "glp.hook_point", .{ .str = hook_hc_fold });
    const fv = try parse(a, try glp_file.bytes(a, fold_kvs, &good_dirs, 3), "fold.gguf", &why_buf);
    try testing.expectEqual(Hook.hc_fold_pre_engram, fv.hook);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, fv.layers);
}

test "glp reader: each off-spec file is refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const good = try goodKvs(a);
    const plain = try without(a, try without(a, good, "glp.layer_ids_zero_based"), "glp.content_sha256");
    const non_unit = [_]Dir{.{ .name = "direction.1", .data = &.{ 2, 0, 0, 0 } }};
    const zeros: [64]u8 = @splat('0');
    const zs: [64]u8 = @splat('z');
    const Case = struct {
        says: []const u8,
        kvs: []const Kv = &.{},
        dirs: []const Dir = &good_dirs,
        version: u32 = 3,
        raw: ?[]const u8 = null,
    };
    const cases = [_]Case{
        .{ .says = "not a GGUF file", .raw = "GGUB" },
        .{ .says = "truncated", .raw = (try glp_file.bytes(a, good, &good_dirs, 3))[0..20] },
        .{ .says = "GGUF v3", .version = 2 },
        .{ .says = "glp.mode", .kvs = try without(a, good, "glp.mode") },
        .{ .says = "glp.mode", .kvs = try with(a, good, "glp.mode", .{ .str = "add" }) },
        .{ .says = "glp.hook_point", .kvs = try without(a, good, "glp.hook_point") },
        .{ .says = "glp.hook_point", .kvs = try with(a, good, "glp.hook_point", .{ .str = "ffn_out_pre_residual" }) },
        .{ .says = "glp.spec_version", .kvs = try with(a, good, "glp.spec_version", .{ .uint = 0 }) },
        .{ .says = "glp.spec_version", .kvs = try with(a, good, "glp.spec_version", .{ .uint = 4 }) },
        .{ .says = "glp.spec_version", .kvs = try with(a, good, "glp.spec_version", .{ .str = "7" }) },
        .{ .says = "glp.spec_version", .kvs = try with(a, try with(a, good, "glp.hook_point", .{ .str = hook_hc_fold }), "glp.spec_version", .{ .uint = 2 }) },
        .{ .says = "glp.spec_version", .kvs = try without(a, try with(a, good, "glp.hook_point", .{ .str = hook_hc_fold }), "glp.spec_version") },
        .{ .says = "direction.0", .kvs = try with(a, try with(a, plain, "glp.hook_point", .{ .str = hook_hc_fold }), "glp.spec_version", .{ .uint = 3 }), .dirs = &.{ .{ .name = "direction.0", .data = &d1 }, good_dirs[0] } },
        .{ .says = "glp.rank", .kvs = try with(a, good, "glp.rank", .{ .uint = 2 }) },
        .{ .says = "glp.dir_scales", .kvs = try with(a, good, "glp.dir_scales", .{ .str = "1" }) },
        .{ .says = "glp.layer_scales", .kvs = try with(a, good, "glp.layer_scales", .{ .str = "1:0.5" }) },
        .{ .says = "rank-k", .dirs = &.{ good_dirs[0], .{ .name = "direction.1.1", .data = &d2 } } },
        .{ .says = "malformed", .dirs = &.{ good_dirs[0], .{ .name = "direction.x", .data = &d2 } } },
        .{ .says = "no direction", .dirs = &.{.{ .name = "token_embd", .data = &d1 }} },
        .{ .says = "twice", .dirs = &.{ good_dirs[0], .{ .name = "direction.01", .data = &d2 } } },
        .{ .says = "1-D", .dirs = &.{ good_dirs[0], .{ .name = "direction.2", .data = &d2, .dims = &.{ 1, 4 } } } },
        .{ .says = "F32", .dirs = &.{ good_dirs[0], .{ .name = "direction.2", .data = &d2, .ty = 1 } } },
        .{ .says = "width", .dirs = &.{ good_dirs[0], .{ .name = "direction.2", .data = &.{ 1, 0, 0 } } } },
        .{ .says = "zero", .dirs = &.{ good_dirs[0], .{ .name = "direction.2", .data = &.{ 0, 0, 0, 0 } } } },
        .{ .says = "finite", .dirs = &.{ good_dirs[0], .{ .name = "direction.2", .data = &.{ std.math.nan(f32), 0, 0, 0 } } } },
        .{ .says = "unit", .dirs = &non_unit },
        .{ .says = "glp.layer_ids_zero_based", .kvs = try with(a, good, "glp.layer_ids_zero_based", .{ .str = "1,2" }) },
        .{ .says = "glp.layer_ids_zero_based", .kvs = try with(a, good, "glp.layer_ids_zero_based", .{ .str = "1,two,3" }) },
        .{ .says = "glp.content_sha256", .kvs = try with(a, good, "glp.content_sha256", .{ .str = &zeros }) },
        .{ .says = "glp.content_sha256", .kvs = try with(a, good, "glp.content_sha256", .{ .str = &zs }) },
        .{ .says = "glp.alpha_default", .kvs = try with(a, good, "glp.alpha_default", .{ .float = std.math.nan(f32) }) },
        .{ .says = "glp.alpha_default", .kvs = try with(a, good, "glp.alpha_default", .{ .str = "strong" }) },
    };
    for (cases) |c| {
        // Other tensors go with neither the layer list nor the hash of the good ones.
        const meta = if (c.kvs.len > 0) c.kvs else if (c.dirs.len == good_dirs.len) good else plain;
        const bytes = c.raw orelse try glp_file.bytes(a, meta, c.dirs, c.version);
        try testing.expectError(error.GlpRefused, parse(a, bytes, "v.gguf", &why_buf));
        const msg = std.mem.sliceTo(&why_buf, 0);
        if (std.mem.indexOf(u8, msg, c.says) == null) {
            std.debug.print("wanted '{s}' in: {s}\n", .{ c.says, msg });
            return error.TestUnexpectedResult;
        }
    }
}

test "glp launch: the vector steers its model only, alpha overrides the file, and the namespace follows both" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    defer setLaunch("", null);
    const v = try goodVector(arena.allocator());
    var ns_buf: [64]u8 = undefined;
    try testing.expect(launchFor("/models/base") == null);
    try testing.expect(launchNamespace(&ns_buf, "/models/base") == null);
    setLaunch("/models/base", .{ .vector = &v, .alpha = 1.5 });
    try testing.expect(launchFor("/models/other") == null);
    try testing.expect(launchNamespace(&ns_buf, "/models/other") == null);
    const armed = launchFor("/models/base").?;
    try testing.expect(armed.vector == &v and armed.alpha == 1.5);
    var first_buf: [64]u8 = undefined;
    const first = try arena.allocator().dupe(u8, launchNamespace(&first_buf, "/models/base").?);
    try testing.expectEqualStrings(first, launchNamespace(&ns_buf, "/models/base").?);
    setLaunch("/models/base", .{ .vector = &v, .alpha = 2.0 });
    try testing.expect(!std.mem.eql(u8, first, launchNamespace(&ns_buf, "/models/base").?));
    // The same alpha, another direction: another namespace.
    setLaunch("/models/base", .{ .vector = &v, .alpha = 1.5 });
    @constCast(v.directions)[0] = 0;
    try testing.expect(!std.mem.eql(u8, first, launchNamespace(&ns_buf, "/models/base").?));
    setLaunch("", null);
    try testing.expect(launchFor("/models/base") == null);
}

test "glp arms: a saved vector arms its model, and the launch's arm stands alone for that model" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    defer setLaunch("", null);
    const v = try goodVector(arena.allocator());
    setLaunch("/models/base", .{ .vector = &v, .alpha = 1 });
    try testing.expect(!setSettings("/models/base", .{ .vector = &v, .alpha = 2 }));
    try testing.expect(launchFor("/models/base").?.alpha == 1);
    try testing.expect(setSettings("/models/other", .{ .vector = &v, .alpha = 2 }));
    try testing.expect(launchFor("/models/other").?.alpha == 2);
    try testing.expect(armedOrigin("/models/other") == .settings);
    try testing.expect(launchFor("/models/third") == null);
    var ns_buf: [64]u8 = undefined;
    try testing.expect(launchNamespace(&ns_buf, "/models/other") != null);
    try testing.expect(setSettings("/models/other", .{ .vector = &v, .alpha = 3 }));
    try testing.expect(launchFor("/models/other").?.alpha == 3);
    try testing.expect(setSettings("/models/other", null));
    try testing.expect(launchFor("/models/other") == null);
    try testing.expect(launchFor("/models/base").?.alpha == 1);
    // A model its settings armed first keeps the launch's arm alone.
    try testing.expect(setSettings("/models/late", .{ .vector = &v, .alpha = 2 }));
    setLaunch("/models/late", .{ .vector = &v, .alpha = 1 });
    try testing.expect(launchFor("/models/late").?.alpha == 1 and armedOrigin("/models/late") == .launch);
    setLaunch("", null);
    for (0..max_armed) |i| {
        const path = try std.fmt.allocPrint(arena.allocator(), "/models/m{d}", .{i});
        try testing.expect(setSettings(path, .{ .vector = &v, .alpha = 1 }));
    }
    try testing.expect(!setSettings("/models/overflow", .{ .vector = &v, .alpha = 1 }));
    try testing.expect(launchFor("/models/overflow") == null);
}
