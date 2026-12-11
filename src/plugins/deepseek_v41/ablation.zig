//! Directional ablation (Arditi et al. 2024) in the built-in DeepSeek-V4.1 module: a request's direction read from
//! `abi.Forward.ablation` and armed on its slot's state (`stateArm`), the ops that take it out of every write to the
//! residual stream (`deepseek_v41.zig` calls them at each write, under the ablation of the state its pass runs), and the
//! calibration tap that records the stream entering each layer of a prompt forward (`StreamTap`, `dumpTap`).
//!
//! The ablation lives on the state, not on the call: the engine runs a slot's DSpark rounds on the module between its
//! forwards, and they ablate too. A state's `variant` names the ablation its rows were computed under, so no forward
//! continues rows that another ablation (or none) wrote; a `shared` ablation's rows count as plain (`variantOf`).

const std = @import("std");
const builtin = @import("builtin");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const dsv41 = @import("deepseek_v41.zig");
const request = @import("../../sdk/request/ablation.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const Scope = dsv41.Scope;
pub const probe = @import("probe.zig");

pub const Refusal = error{ AblationStrength, AblationSlots };

/// The strongest a slot may ask for: the request's own ceiling.
pub const max_strength = request.max_strength;

/// Whether this tree's ABI has `Forward.ablation`; without it the module serves none.
pub const supported = @hasField(abi.Forward, "ablation");

/// One slot's ablation as the forward hands it: the directions table (`[slots, hidden]` f32, or `[slots, R, hidden]`
/// beside its `reads` when `deep`), the slot's row of it, its strength and the host's key (equal keys ablate
/// identically; 0 = none given); a deep slot's `rows` (0 = its row 0 for every write), its `sites` (0 = all), and
/// `shared`: it shares the unablated requests' cache, so its rows count as plain (`variantOf`).
pub const Spec = struct {
    directions: abi.Array,
    row: usize = 0,
    strength: f32,
    key: u64 = 0,
    deep: bool = false,
    rows: u32 = 0,
    reads: abi.Array = .{},
    sites: u8 = 0,
    shared: bool = false,
};

/// Where a write lands: its site and, past the embedding, its layer (a DSpark stage's index runs past the trunk's).
pub const At = struct {
    site: Site,
    layer: usize = 0,

    pub const embed: At = .{ .site = .embed };
    pub fn attn(li: usize) At {
        return .{ .site = .attn, .layer = li };
    }
    pub fn ffn(li: usize) At {
        return .{ .site = .ffn, .layer = li };
    }
    pub fn engram(li: usize) At {
        return .{ .site = .engram, .layer = li };
    }
};

pub const Site = enum(u8) {
    embed = abi.ablation_site_embed,
    attn = abi.ablation_site_attn,
    ffn = abi.ablation_site_ffn,
    engram = abi.ablation_site_engram,
};

/// Slot `k`'s ablation, or null: a host whose `Forward` ends before `ablation`, a forward without one, or a strength of
/// 0 (that slot runs plain). A table without one strength per slot, or with a strength outside [0, `max_strength`], refuses whichever
/// slot asks, so a batch refuses whole.
pub fn ofSlot(f: *const abi.Forward, k: usize) Refusal!?Spec {
    if (comptime !supported) return null else {
        if (f.size < @offsetOf(abi.Forward, "ablation") + @sizeOf(?*const abi.Ablation)) return null;
        const a = f.ablation orelse return null;
        const strengths = a.strengths.slice();
        if (strengths.len == 0 or strengths.len != f.slots.len or k >= strengths.len) return error.AblationSlots;
        for (strengths) |v| if (!(v >= 0 and v <= request.max_strength)) return error.AblationStrength;
        const strength = strengths[k];
        if (strength == 0) return null;
        const keyed = a.size >= @offsetOf(abi.Ablation, "keys") + @sizeOf(abi.Span(u64)) and a.keys.len == strengths.len;
        var spec: Spec = .{ .directions = a.directions, .row = k, .strength = strength, .key = if (keyed) a.keys.slice()[k] else 0 };
        if (a.size >= @offsetOf(abi.Ablation, "sites") + @sizeOf(abi.Span(u8))) {
            if (a.rows.len > 0) {
                if (a.rows.len != strengths.len) return error.AblationSlots;
                spec.deep = true;
                spec.rows = a.rows.slice()[k];
                spec.reads = a.reads;
            }
            if (a.sites.len > 0) {
                if (a.sites.len != strengths.len) return error.AblationSlots;
                spec.sites = a.sites.slice()[k];
            }
        }
        if (a.size >= @offsetOf(abi.Ablation, "shared") + @sizeOf(abi.Span(u8)) and a.shared.len > 0) {
            if (a.shared.len != strengths.len) return error.AblationSlots;
            spec.shared = a.shared.slice()[k] != 0;
        }
        return spec;
    }
}

/// `ofSlot` of a forward's one slot.
pub fn of(f: *const abi.Forward) Refusal!?Spec {
    return ofSlot(f, 0);
}

/// Whether `a`'s table is `[slots, dim]` f32 (deep: `[slots, R, dim]` with `reads` alike and `rows` <= R, at most a
/// profile's `max_rows`, as a tensor rank receives it) and holds the slot's row.
pub fn shapeOk(a: Spec, slots: usize, dim: usize) bool {
    const d: A = .{ .ctx = a.directions.ctx };
    if (d.ctx == null or a.row >= slots or mlx.mlx_array_dtype(d) != .float32) return false;
    const sh = mlx.getShape(d);
    if (!a.deep) return sh.len == 2 and sh[0] == slots and sh[1] == dim;
    const q: A = .{ .ctx = a.reads.ctx };
    if (q.ctx == null or mlx.mlx_array_dtype(q) != .float32 or !std.mem.eql(c_int, mlx.getShape(q), sh)) return false;
    return sh.len == 3 and sh[0] == slots and sh[2] == dim and a.rows <= sh[1] and a.rows <= request.max_rows;
}

/// An armed ablation: the unit direction `r` `[dim]`, the same as a column `col` `[dim, 1]` and the strength `s`, all
/// f32, with the key of the table it came from. Layered (`rows` > 0): `r` is the write rows `[rows, dim]` and `col`
/// the unit read rows `[rows, dim]`, row 0 the embedding's and row `l + 1` layer `l`'s; `sites` 0 = every write.
pub const Ablation = struct {
    r: A,
    col: A,
    s: A,
    key: u64 = 0,
    rows: u32 = 0,
    sites: u8 = 0,
    /// `s` as a number, what the tensor ranks are sent (`toWire`).
    strength: f32,

    pub fn deinit(self: Ablation) void {
        for ([_]A{ self.r, self.col, self.s }) |x| _ = mlx.mlx_array_free(x);
    }
};

/// `a` armed: its row of the table as `r` and as `col` (layered: its rows of the write and read tables), and its
/// strength, new arrays the caller owns. Nothing is left allocated when it fails.
pub fn armed(a: Spec, dim: usize, s: S) !Ablation {
    const d: A = .{ .ctx = a.directions.ctx };
    if (d.ctx == null or mlx.mlx_array_dtype(d) != .float32) return error.AblationShape;
    const sh = mlx.getShape(d);
    if (sh.len != @as(usize, if (a.deep) 3 else 2) or a.row >= sh[0] or sh[sh.len - 1] != dim) return error.AblationShape;
    if (a.deep and a.rows > 0) {
        if (a.rows > sh[1]) return error.AblationShape;
        const r = try tableRows(d, a.row, a.rows, dim, s);
        errdefer _ = mlx.mlx_array_free(r);
        const q = try tableRows(.{ .ctx = a.reads.ctx }, a.row, a.rows, dim, s);
        return .{ .r = r, .col = q, .s = mlx.mlx_array_new_float(a.strength), .key = a.key, .rows = a.rows, .sites = a.sites, .strength = a.strength };
    }
    const row = try tableRows(d, a.row, 1, dim, s);
    defer _ = mlx.mlx_array_free(row);
    var r = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(r);
    try mlx.check(mlx.mlx_reshape(&r, row, &[_]c_int{@intCast(dim)}, 1, s));
    var col = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(col);
    try mlx.check(mlx.mlx_reshape(&col, row, &[_]c_int{ @intCast(dim), 1 }, 2, s));
    return .{ .r = r, .col = col, .s = mlx.mlx_array_new_float(a.strength), .key = a.key, .sites = a.sites, .strength = a.strength };
}

/// Slot `k`'s first `n` rows of a `[slots, dim]` or `[slots, R, dim]` table as `[n, dim]`, a new array.
fn tableRows(t: A, k: usize, n: usize, dim: usize, s: S) !A {
    const sh = mlx.getShape(t);
    const deep = sh.len == 3;
    var part = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(part);
    const lo = [_]c_int{ @intCast(k), 0, 0 };
    const hi = [_]c_int{ @intCast(k + 1), if (deep) @intCast(n) else @intCast(dim), @intCast(dim) };
    const step = [_]c_int{ 1, 1, 1 };
    const nd: usize = sh.len;
    try mlx.check(mlx.mlx_slice(&part, t, &lo, nd, &hi, nd, &step, nd, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, part, &[_]c_int{ @intCast(n), @intCast(dim) }, 2, s));
    return out;
}

/// New handles on `a`'s arrays: a snapshot's own, or the ablation of a state restored from one.
pub fn retain(a: ?Ablation) ?Ablation {
    var x = a orelse return null;
    x.r = ref(x.r);
    x.col = ref(x.col);
    x.s = ref(x.s);
    return x;
}

/// The resident bytes of an ablation's arrays: `r` `[dim]`, `col` `[dim, 1]` and `s` `[1]`, all f32. What a state or
/// a snapshot retains, and therefore what it bills.
pub fn retainedBytes(a: ?Ablation) u64 {
    const x = a orelse return 0;
    var n: u64 = 0;
    for ([_]A{ x.r, x.col, x.s }) |v| {
        if (v.ctx != null) n += @as(u64, mlx.mlx_array_size(v)) * @as(u64, mlx.mlx_array_itemsize(v));
    }
    return n;
}

fn ref(x: A) A {
    var o = mlx.mlx_array_new();
    _ = mlx.mlx_array_set(&o, x);
    return o;
}

/// Whether passes under `a` and under `b` ablate alike: both plain, or one key the host gave both (an unkeyed ablation
/// matches nothing, itself included).
pub fn same(a: ?Ablation, b: ?Ablation) bool {
    const x = a orelse return b == null;
    const y = b orelse return false;
    return x.key != 0 and x.key == y.key;
}

/// The ablation a state's rows were computed under. A union, not a sentinel value: every nonzero u64 is a key a host
/// may hand out (`abi.Ablation.keys` reserves only 0), so any magic value would sit inside the input domain.
pub const Variant = union(enum) { none, unkeyed, keyed: u64 };

/// The variant a forward under `a` computes its state's rows in (`State.variant`): a shared ablation's are plain, as the
/// host keys its cache entries.
pub fn variantOf(a: ?Spec) Variant {
    const x = a orelse return .none;
    if (x.shared) return .none;
    return if (x.key != 0) .{ .keyed = x.key } else .unkeyed;
}

/// Whether a forward under `spec` may run on a state of `n` rows computed under `variant`: a fresh state takes any,
/// a state read back from the disk tier (null) takes the host's word (it keys those entries by variant), any other only
/// its own.
pub fn fits(n: usize, variant: ?Variant, spec: ?Spec) bool {
    if (n == 0) return true;
    const want = variantOf(spec);
    // An unkeyed ablation names no direction in the host's cache key, so two of them are indistinguishable: never
    // continue rows under one (the same rule `same` applies to a batch).
    switch (want) {
        .unkeyed => return false,
        .none => {
            const v = variant orelse return true;
            return switch (v) {
                .none => true,
                .keyed, .unkeyed => false,
            };
        },
        .keyed => |k| {
            const v = variant orelse return true;
            return switch (v) {
                .keyed => |held| held == k,
                .none, .unkeyed => false,
            };
        },
    }
}

/// Whether `f` is part of a prompt forward, the only forwards the calibration tap records: the host's `prefill` when
/// its `Forward` carries it (the split prefill's final-token span is one row and so arrives as `Mode.decode`), else
/// what an older host's mode and position say: a prompt chunk, or a prompt starting at position 0.
pub fn prefillPhase(f: *const abi.Forward) bool {
    if (f.size >= @offsetOf(abi.Forward, "prefill") + @sizeOf(bool)) return f.prefill;
    return f.mode == .prefill or (f.mode == .decode and f.positions.len > 0 and f.positions.slice()[0] == 0);
}

/// Arms slot ablation `a` (null: none) on `st` for every pass over it until the next `stateArm` or `stateDisarm`, the
/// DSpark rounds the engine runs between forwards included; `State.deinit` frees it. A state already under the same
/// keyed ablation keeps its arrays; a fresh state, or one read back from the disk tier, takes the forward's variant
/// (the caller checks `fits` first). Nothing changes when arming fails.
pub fn stateArm(st: *dsv41.State, a: ?Spec, dim: usize, s: S) !void {
    if (a) |spec| {
        const keep = if (st.ablation) |cur| cur.key != 0 and cur.key == spec.key else false;
        if (!keep) {
            const fresh = try armed(spec, dim, s);
            stateDisarm(st);
            st.ablation = fresh;
        }
    } else stateDisarm(st);
    if (st.n == 0 or st.variant == null) st.variant = variantOf(a);
}

/// Drops `st`'s ablation; graphs built under it keep their own references.
pub fn stateDisarm(st: *dsv41.State) void {
    const ab = st.ablation orelse return;
    ab.deinit();
    st.ablation = null;
}

/// `y - s (y . q) r` over the last axis, in f32, back in `y`'s dtype, under the ablation of the pass being built
/// (`Dsv41Model.ablation`) at the write `at`; `y` itself under none, or where the ablation leaves `at` alone.
pub fn ablate(sc: *Scope, m: *const dsv41.Dsv41Model, at: At, y: A) !A {
    return if (m.ablation) |ab| ablateWith(sc, ab, at, y) else y;
}

pub fn ablateWith(sc: *Scope, ab: Ablation, at: At, y: A) !A {
    const d = try pick(sc, ab, at) orelse return y;
    const yf = try sc.astype(y, .float32);
    const proj = try sc.mul(try sc.matmul(yf, d.col), ab.s);
    return sc.astype(try sc.sub(yf, try sc.mul(proj, d.r)), mlx.mlx_array_dtype(y));
}

/// Whether `ab` ablates the write at `at` by its one unit row `r`, read and written (what `engramGateAbl` fuses): no
/// layered table, and `at`'s site among its sites.
pub fn oneRowAt(ab: Ablation, at: At) bool {
    return ab.rows == 0 and (ab.sites == 0 or ab.sites & @intFromEnum(at.site) != 0);
}

/// The write `r` `[dim]` and read column `[dim, 1]` `ab` applies at `at`; null where it leaves the write alone.
fn pick(sc: *Scope, ab: Ablation, at: At) !?struct { r: A, col: A } {
    if (ab.sites != 0 and ab.sites & @intFromEnum(at.site) == 0) return null;
    if (ab.rows == 0) return .{ .r = ab.r, .col = ab.col };
    const row: usize = if (at.site == .embed) 0 else at.layer + 1;
    if (row >= ab.rows) return null;
    const dim = mlx.getShape(ab.r)[1];
    return .{
        .r = try sc.reshape(try sc.slice(ab.r, 0, row, row + 1), &.{dim}),
        .col = try sc.reshape(try sc.slice(ab.col, 0, row, row + 1), &.{ dim, 1 }),
    };
}

/// `ablate` of an FFN output an expand already wrote into the stream (`x2 = post y + comb^T x1`, `[L, hc, dim]`, its
/// mix `comb` `[L, hc, hc]`): copy k's component of the output along `q` is `x2_k . q - sum_j comb[j, k] (x1_j . q)`,
/// so the stream ends as the expand of the ablated output would.
pub fn ablateExpanded(sc: *Scope, m: *const dsv41.Dsv41Model, at: At, x1: A, x2: A, comb: A) !A {
    return if (m.ablation) |ab| ablateExpandedWith(sc, ab, at, x1, x2, comb) else x2;
}

pub fn ablateExpandedWith(sc: *Scope, ab: Ablation, at: At, x1: A, x2: A, comb: A) !A {
    const d = try pick(sc, ab, at) orelse return x2;
    const x2f = try sc.astype(x2, .float32);
    const d1 = try sc.matmul(try sc.astype(try sc.reshape(x1, mlx.getShape(x2)), .float32), d.col); // [L, hc, 1]
    const mixed = try sc.matmul(try sc.transpose(try sc.astype(comb, .float32), &.{ 0, 2, 1 }), d1);
    const share = try sc.mul(try sc.sub(try sc.matmul(x2f, d.col), mixed), ab.s);
    return sc.astype(try sc.sub(x2f, try sc.mul(share, d.r)), mlx.mlx_array_dtype(x2));
}

/// `ablate` of the value slice of the Engram `wkv` rows `[L, (hc + 1) * dim]` of layer `li`: the per-copy keys only
/// feed the gate.
pub fn ablateValue(sc: *Scope, m: *const dsv41.Dsv41Model, li: usize, kv: A) !A {
    return if (m.ablation) |ab| ablateValueWith(sc, ab, li, kv, @as(usize, m.cfg.dsv4_hc_mult) * m.cfg.hidden_size) else kv;
}

/// `ablateWith` of the columns of `kv` past `split` (the value), the rest as they are.
pub fn ablateValueWith(sc: *Scope, ab: Ablation, li: usize, kv: A, split: usize) !A {
    if (try pick(sc, ab, At.engram(li)) == null) return kv;
    const sh = mlx.getShape(kv);
    const n: usize = @intCast(sh[sh.len - 1]);
    const value = try ablateWith(sc, ab, At.engram(li), try sc.slice(kv, -1, split, n));
    return sc.concat(&.{ try sc.slice(kv, -1, 0, split), value }, -1);
}

/// Which forwards the calibration tap records (`MLX_SERVE_DIAG=dsv41-tap-mode=prompt|decode|all`).
pub const TapMode = enum {
    prompt,
    decode,
    all,

    pub fn captures(self: TapMode, is_prefill: bool) bool {
        return switch (self) {
            .prompt => is_prefill,
            .decode => !is_prefill,
            .all => true,
        };
    }

    pub fn capturesDecode(self: TapMode) bool {
        return self == .decode or self == .all;
    }
};

/// Phase recorded in a tap record's `.json` sidecar.
pub const TapPhase = enum {
    prompt,
    decode,
};

/// Parses the value of `DSV41_TAP_MODE` (`MLX_SERVE_DIAG=dsv41-tap-mode=prompt|decode|all`).
/// Unset defaults to `.prompt`; bare tokens (`"1"`), empty values, and unknown modes fail closed.
pub fn parseTapMode(val: ?[]const u8) !TapMode {
    const s = val orelse return .prompt;
    if (std.mem.eql(u8, s, "prompt")) return .prompt;
    if (std.mem.eql(u8, s, "decode")) return .decode;
    if (std.mem.eql(u8, s, "all")) return .all;
    return error.InvalidTapMode;
}

/// Parses the value of `DSV41_TAP_LAYERS` (`MLX_SERVE_DIAG=dsv41-tap-layers=30:32:34`).
/// Returns null when unset or `"all"`; rejects empty segments, bare tokens, and non-integers.
pub fn parseTapLayers(gpa: std.mem.Allocator, val: ?[]const u8) !?[]usize {
    const s = val orelse return null;
    if (s.len == 0 or std.mem.eql(u8, s, "all")) return null;
    var out: std.ArrayList(usize) = .empty;
    errdefer out.deinit(gpa);
    var it = std.mem.splitScalar(u8, s, ':');
    while (it.next()) |part| {
        if (part.len == 0) return error.InvalidTapLayers;
        const v = std.fmt.parseInt(usize, part, 10) catch return error.InvalidTapLayers;
        try out.append(gpa, v);
    }
    if (out.items.len == 0) return error.InvalidTapLayers;
    return try out.toOwnedSlice(gpa);
}

/// Parses the value of `DSV41_PROBE` (`MLX_SERVE_DIAG=dsv41-probe=<path>`).
/// Returns null when unset, empty, `"0"`, or bare `"1"`.
pub fn parseProbePath(val: ?[]const u8) ?[]const u8 {
    const s = val orelse return null;
    if (s.len == 0 or std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "1")) return null;
    return s;
}

/// What crosses to the other tensor ranks for a state's ablation (`ClusterHooksState.tp_arm`): the write and read
/// tables as `[max(rows, 1), dim]` f32 and the scalars beside them.
pub const Wire = struct { rows: u32, sites: u8, key: u64, strength: f32, r: A, q: A };

/// `ab` as it crosses: new arrays the caller frees.
pub fn toWire(ab: Ablation, s: S) !Wire {
    const dim: c_int = mlx.getShape(ab.r)[mlx.getShape(ab.r).len - 1];
    const shape = [_]c_int{ @intCast(@max(ab.rows, 1)), dim };
    var r = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(r);
    try mlx.check(mlx.mlx_reshape(&r, ab.r, &shape, 2, s));
    var q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(q);
    try mlx.check(mlx.mlx_reshape(&q, ab.col, &shape, 2, s));
    return .{ .rows = ab.rows, .sites = ab.sites, .key = ab.key, .strength = ab.strength, .r = r, .q = q };
}

/// The ablation a received `w` arms: new arrays the caller owns (`deinit`).
pub fn fromWire(w: Wire, s: S) !Ablation {
    if (w.rows > 0) return .{ .r = ref(w.r), .col = ref(w.q), .s = mlx.mlx_array_new_float(w.strength), .key = w.key, .rows = w.rows, .sites = w.sites, .strength = w.strength };
    const dim: c_int = mlx.getShape(w.r)[1];
    var r = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(r);
    try mlx.check(mlx.mlx_reshape(&r, w.r, &[_]c_int{dim}, 1, s));
    var col = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(col);
    try mlx.check(mlx.mlx_reshape(&col, w.q, &[_]c_int{ dim, 1 }, 2, s));
    return .{ .r = r, .col = col, .s = mlx.mlx_array_new_float(w.strength), .key = w.key, .sites = w.sites, .strength = w.strength };
}

/// Calibration: per layer, the mean of the hyper-connection copies of the stream entering it (and, last, leaving the
/// final layer), for a pass's last `keep` rows, f32 `[rows, dim]` apiece. The owner clears and frees it.
pub const StreamTap = struct {
    gpa: std.mem.Allocator,
    keep: usize,
    /// `layers + 1` lists, one entry per pass that ran the layer.
    sites: []std.ArrayList(A),
    /// Optional per-site filter (`null` = all sites enabled).
    site_mask: ?[]bool = null,
    /// Optional per-site filter for `dumpTap` when extra sites are recorded for probe scoring.
    dump_mask: ?[]bool = null,
    /// Passes record only while on.
    on: bool = false,

    pub fn init(gpa: std.mem.Allocator, layers: usize, keep: usize, layer_subset: ?[]const usize) !StreamTap {
        const sites = try gpa.alloc(std.ArrayList(A), layers + 1);
        errdefer gpa.free(sites);
        for (sites) |*s| s.* = .empty;
        var mask: ?[]bool = null;
        if (layer_subset) |subset| {
            const m = try gpa.alloc(bool, sites.len);
            errdefer gpa.free(m);
            @memset(m, false);
            for (subset) |idx| {
                if (idx >= m.len) return error.TapLayerOutOfRange;
                m[idx] = true;
            }
            mask = m;
        }
        return .{ .gpa = gpa, .keep = keep, .sites = sites, .site_mask = mask };
    }

    /// Records `site` from a pass's streams `xs` (its spans in row order, `[rows, hc, dim]` each): the last `keep`
    /// rows, handed to the GPU here, so the record holds its own rows rather than the pass's whole streams.
    pub fn record(self: *StreamTap, s: S, site: usize, xs: []const A) !void {
        if (!self.on or xs.len == 0) return;
        if (self.site_mask) |mask| if (site >= mask.len or !mask[site]) return;
        for (xs) |part| if (part.ctx == null) return;
        var sc = Scope.init(self.gpa, s);
        defer sc.deinit();
        // The last spans that hold the last `keep` rows.
        var first = xs.len;
        var rows: usize = 0;
        while (first > 0 and rows < self.keep) {
            first -= 1;
            rows += @as(usize, @intCast(mlx.getShape(xs[first])[0]));
        }
        const x = try sc.concat(xs[first..], 0);
        const L: usize = @intCast(mlx.getShape(x)[0]);
        const last = try sc.slice(x, 0, L - @min(L, self.keep), L);
        const mean = sc.out(try sc.mean(try sc.astype(last, .float32), 1, false));
        self.sites[site].append(self.gpa, mean) catch |e| {
            _ = mlx.mlx_array_free(mean);
            return e;
        };
        const v = mlx.mlx_vector_array_new_data(&[_]A{mean}, 1);
        defer _ = mlx.mlx_vector_array_free(v);
        // Evaluated here, not async: a record's rows can alias a scratch region whose next writer binds only that
        // region's own last reader (`Region.released`), which does not know this read exists, so a deferred record
        // could execute after the writer overwrites it. The tap runs only during calibration passes, and one sync per
        // layer is the price of a record that reads what it recorded.
        try mlx.check(mlx.mlx_eval(v));
    }

    pub fn clear(self: *StreamTap) void {
        for (self.sites) |*s| {
            for (s.items) |a| _ = mlx.mlx_array_free(a);
            s.clearRetainingCapacity();
        }
    }

    pub fn deinit(self: *StreamTap) void {
        self.clear();
        for (self.sites) |*s| s.deinit(self.gpa);
        self.gpa.free(self.sites);
        if (self.site_mask) |mask| self.gpa.free(mask);
        if (self.dump_mask) |mask| self.gpa.free(mask);
    }
};

extern "kernel32" fn GetCurrentProcessId() callconv(.winapi) u32;

fn WindowsPid() u64 {
    return GetCurrentProcessId();
}

/// The per-process half of a tap record's name: two writes in one microsecond (or a clock stepped back) still take
/// distinct names.
var tap_tie: std.atomic.Value(u64) = .init(0);

/// One record in a tap directory, filesystem only (no MLX): the tensor as `<dir>/tap-<stamp>.npy` and its sidecar
/// `<dir>/tap-<stamp>.json`, which names that file and the forward's `position`, `prompt_tokens`, `rows`,
/// `site_ranges` and `tail_ids`. The stamp is the real clock in microseconds, the pid and a per-process counter, so a
/// restart, or two writers sharing a directory, never take an earlier record's name; there is no index, sequence
/// number or lock, and the offline tool globs the sidecars. The sidecar is written last, so a torn tensor has none and
/// is ignored. The dir is the owner's only (0700), its files 0600.
pub fn writeTapRecord(gpa: std.mem.Allocator, dir: []const u8, file_bytes: []const u8, pos: usize, ids: []const u32, rows: usize, runs: []const [2]usize, phase: TapPhase) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    var d = try std.Io.Dir.cwd().createDirPathOpen(io, dir, .{});
    defer d.close(io);
    // Prompt activations and ids: the owner's only.
    const dir_z = try gpa.dupeSentinel(u8, dir, 0);
    defer gpa.free(dir_z);
    if (builtin.os.tag != .windows) _ = std.c.chmod(dir_z, 0o700);
    const stamp = std.Io.Timestamp.now(io, .real).toMicroseconds();
    const flags: std.Io.Dir.CreateFileOptions = if (builtin.os.tag == .windows)
        .{ .exclusive = true }
    else
        .{ .exclusive = true, .permissions = .fromMode(0o600) };
    var name_buf: [80]u8 = undefined;
    var stem_buf: [64]u8 = undefined;
    // `std.c.pid_t` is a HANDLE on Windows but the CRT's getpid returns an int, so the Windows pid comes from
    // kernel32; elsewhere the CRT pid is an int and formats as one.
    const pid: u64 = switch (builtin.os.tag) {
        .windows => WindowsPid(),
        else => @intCast(std.c.getpid()),
    };
    // The stamp and the counter separate this process's writes, but the pid is per namespace (two containers sharing the
    // directory, or a shared mount, both read pid 1): the exclusive create answers a taken name, the counter moves on,
    // and no record is ever written over another.
    const stem = claim: for (0..1000) |_| {
        const s = try std.fmt.bufPrint(&stem_buf, "tap-{d}-{d}-{d}", .{ stamp, pid, tap_tie.fetchAdd(1, .monotonic) });
        d.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&name_buf, "{s}.npy", .{s}), .data = file_bytes, .flags = flags }) catch |e| switch (e) {
            error.PathAlreadyExists => continue,
            else => return e,
        };
        break :claim s;
    } else return error.TapNameTaken;

    var side: std.Io.Writer.Allocating = .init(gpa);
    defer side.deinit();
    try side.writer.print("{{\"file\":\"{s}.npy\",\"phase\":\"{s}\",\"position\":{d},\"prompt_tokens\":{d},\"rows\":{d},\"site_ranges\":[", .{ stem, @tagName(phase), pos, pos + ids.len, rows });
    for (runs, 0..) |r, i| try side.writer.print("{s}[{d},{d}]", .{ if (i == 0) "" else ",", r[0], r[1] });
    try side.writer.writeAll("],\"tail_ids\":[");
    const tail = ids[ids.len - @min(ids.len, 8) ..];
    for (tail, 0..) |t, i| try side.writer.print("{s}{d}", .{ if (i == 0) "" else ",", t });
    try side.writer.writeAll("]}\n");
    // Last, and never in place: the sidecar is written under a name no glob matches and renamed, so a crash leaves
    // either a whole record or a temporary the offline tool ignores, never half a JSON.
    var tmp_buf: [96]u8 = undefined;
    const tmp = try std.fmt.bufPrint(&tmp_buf, "{s}.json.tmp", .{stem});
    try d.writeFile(io, .{ .sub_path = tmp, .data = side.written(), .flags = flags });
    var final_buf: [80]u8 = undefined;
    const final = try std.fmt.bufPrint(&final_buf, "{s}.json", .{stem});
    try d.rename(tmp, d, final, io);
    std.log.info("deepseek_v41: the calibration tap wrote {s}.npy", .{stem});
}

/// The tap's rows for one prompt forward as `<dir>/tap-<stamp>.npy` (f32 `[recorded sites, rows, dim]`: per recorded
/// site the last `keep` rows its passes recorded, in prompt order, the last one the prompt's last token) and its
/// `<dir>/tap-<stamp>.json` sidecar (`position` the forward's first position, `prompt_tokens` its tokens,
/// `site_ranges` the layers the recorded sites stand for). The dir is the owner's only (0700), its files 0600. Returns
/// whether a record was written, false when no site recorded anything. Clears the tap. A Thunderbolt pair's leader
/// records the layers it runs, in runs ([0, p.lo) and [p.hi, n)), and the sidecar names them. The pair's worker runs
/// the module directly (`cluster/distributed.zig` `serveDsv41`) and records nothing: its dump needs the step's ids,
/// which its protocol does not carry. The host's `Forward.prefill` says which forwards are prompt forwards, so the
/// split prefill's final-token span is captured too although it arrives as one row of `Mode.decode`; an older host
/// without the field masks its prompt chunks by mode and cannot tell that span apart (see `prefillPhase`).
pub fn dumpTap(gpa: std.mem.Allocator, tap: *StreamTap, dir: []const u8, pos: usize, ids: []const u32, s: S, phase: TapPhase) !bool {
    defer tap.clear();
    const sites = tap.sites.len;
    // The runs of consecutive sites a pass recorded, in order: [0, p.lo) and [p.hi, n) on a pair's leader, [p.lo, p.hi)
    // on its worker, one run for a model that runs every layer here.
    const runs = try gpa.alloc([2]usize, sites + 1);
    defer gpa.free(runs);
    var nruns: usize = 0;
    var open = false;
    for (tap.sites, 0..) |list, i| {
        const dump_ok = if (tap.dump_mask) |dm| i < dm.len and dm[i] else true;
        if (list.items.len == 0 or !dump_ok) {
            open = false;
            continue;
        }
        if (open) runs[nruns - 1][1] = i + 1 else {
            runs[nruns] = .{ i, i + 1 };
            nruns += 1;
        }
        open = true;
    }
    if (nruns == 0) return false;
    var sc = Scope.init(gpa, s);
    defer sc.deinit();
    // Sized by the sites, filled by the recorded ones: adjacent sites make one run but each still stacks.
    const per_site = try gpa.alloc(A, sites);
    defer gpa.free(per_site);
    // Every recorded site keeps the same last rows: the fewest any of them recorded, at most `keep`.
    var rows = tap.keep;
    var nrec: usize = 0;
    for (tap.sites, 0..) |list, i| {
        const dump_ok = if (tap.dump_mask) |dm| i < dm.len and dm[i] else true;
        if (list.items.len == 0 or !dump_ok) continue;
        const o = try sc.concat(list.items, 0); // [rows, dim]
        rows = @min(rows, @as(usize, @intCast(mlx.getShape(o)[0])));
        per_site[nrec] = o;
        nrec += 1;
    }
    const recorded = per_site[0..nrec];
    for (recorded) |*o| {
        const n: usize = @intCast(mlx.getShape(o.*)[0]);
        o.* = try sc.slice(o.*, 0, n - rows, n);
    }
    const all = try sc.stack(recorded, 0); // [recorded sites, rows, dim]
    try mlx.check(mlx.mlx_array_eval(all));
    const shape = mlx.getShape(all);
    const data = (mlx.mlx_array_data_float32(all) orelse return error.TapNotF32)[0..mlx.mlx_array_size(all)];

    var header_buf: [256]u8 = undefined;
    const npy = try npyHeader(&header_buf, @intCast(shape[0]), @intCast(shape[1]), @intCast(shape[2]));
    const body = std.mem.sliceAsBytes(data);
    const file_bytes = try gpa.alloc(u8, npy.len + body.len);
    defer gpa.free(file_bytes);
    @memcpy(file_bytes[0..npy.len], npy);
    @memcpy(file_bytes[npy.len..], body);
    try writeTapRecord(gpa, dir, file_bytes, pos, ids, @intCast(shape[1]), runs[0..nruns], phase);
    return true;
}

/// A version 1.0 `.npy` header for little-endian f32 `[a, b, c]`, padded to a multiple of 64 bytes.
pub fn npyHeader(buf: []u8, a: usize, b: usize, c: usize) ![]const u8 {
    const dict = try std.fmt.bufPrint(buf[10..], "{{'descr': '<f4', 'fortran_order': False, 'shape': ({d}, {d}, {d}), }}", .{ a, b, c });
    var total = 10 + dict.len + 1;
    const pad = (64 - total % 64) % 64;
    if (total + pad > buf.len) return error.NoSpaceLeft;
    @memset(buf[10 + dict.len ..][0..pad], ' ');
    total += pad;
    buf[total - 1] = '\n';
    @memcpy(buf[0..6], "\x93NUMPY");
    buf[6] = 1;
    buf[7] = 0;
    std.mem.writeInt(u16, buf[8..10], @intCast(total - 10), .little);
    return buf[0..total];
}
