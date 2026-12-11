//! sdk/blocks/linear/fused_rows.
//! Owns FusedQkv, fused_qkv_engaged, fused_qkv_override, fused_qkv_env, fusedQkvEnabled, FusedRows, and 7 more.

const std = @import("std");
const env = @import("../../../env.zig");
const mlx = @import("../../../mlx/ffi.zig");
const Weights = @import("../../weights/resident.zig").Weights;
const quant_abi = @import("../../../abi/quant.zig");
const testing = std.testing;
const transposeBf16Weight = @import("../../../mlx/array.zig").transposeBf16Weight;
const QuantParams = @import("../../quant/params.zig").QuantParams;
const testReadF32 = @import("../../testing/parity.zig").testReadF32;

/// Quantized projections that read the same input, joined along their
/// output rows so one matmul serves them all. `widths[i]` is part i's row
/// count. A null `w` means the group was not built.
pub const FusedRows = struct {
    w: mlx.mlx_array = .{ .ctx = null },
    s: mlx.mlx_array = .{ .ctx = null },
    b: mlx.mlx_array = .{ .ctx = null },
    widths: [4]c_int = @splat(0),
    count: u8 = 0,

    /// Rows [start, start+width) of the last axis of a matmul result.
    pub fn part(self: *const FusedRows, out: *mlx.mlx_array, y: mlx.mlx_array, i: usize, s: mlx.mlx_stream) !void {
        var start: c_int = 0;
        for (self.widths[0..i]) |w| start += w;
        try sliceQkvPart(out, y, start, self.widths[i], s);
    }
};

/// Default solo-path ceiling for a fused row group: at M == 1 every row is the
/// same per-row dot product whatever the output width, while from M == 2 solo
/// verify lanes (`vqmmLaneForTile`) and MLX's split-K pick kernels by N, so the
/// joined matrix would reduce K in another order (pinned by `fused row projections`).
/// Multi-slot NAX batched ticks (`forwardMoeBatchedRows`) opt in past M == 1 via
/// `Trunk.rowGroupServes` where solo verify bit-identity does not apply.
pub const FUSED_ROWS_MAX_M: c_int = 1;

/// Groups joined by the loader in flight (reported once per load).
pub var fused_row_groups: usize = 0;

/// Join up to four quantized `{w, s, b}` triples along axis 0 into one
/// evaluated buffer and rewrite each triple to a zero-copy row VIEW of it,
/// so no weight is resident twice. Null (nothing changed) unless every part
/// shares one packed geometry: same packed width and dtype, same scales
/// width and dtype, same bias presence — the single matmul must dequantize
/// them all the same way.
pub fn fuseRowGroup(parts: []const [3]*mlx.mlx_array, s: mlx.mlx_stream) !?FusedRows {
    if (parts.len < 2 or parts.len > 4) return null;
    const w0 = parts[0][0].*;
    const s0 = parts[0][1].*;
    if (w0.ctx == null or s0.ctx == null) return null;
    if (mlx.mlx_array_dtype(s0) == .bool_) return fuseGgufRows(parts, s);
    const have_b = parts[0][2].ctx != null;
    const wsh0 = mlx.getShape(w0);
    const ssh0 = mlx.getShape(s0);
    if (wsh0.len != 2 or ssh0.len != 2) return null;
    var widths: [4]c_int = @splat(0);
    for (parts, 0..) |p, i| {
        const w = p[0].*;
        const sc = p[1].*;
        if (w.ctx == null or sc.ctx == null) return null;
        if ((p[2].ctx != null) != have_b) return null;
        const wsh = mlx.getShape(w);
        const ssh = mlx.getShape(sc);
        if (wsh.len != 2 or ssh.len != 2) return null;
        if (wsh[1] != wsh0[1] or ssh[1] != ssh0[1] or wsh[0] != ssh[0]) return null;
        if (mlx.mlx_array_dtype(w) != mlx.mlx_array_dtype(w0) or mlx.mlx_array_dtype(sc) != mlx.mlx_array_dtype(s0)) return null;
        if (have_b) {
            const bsh = mlx.getShape(p[2].*);
            if (bsh.len != 2 or bsh[0] != ssh[0] or bsh[1] != ssh[1]) return null;
            if (mlx.mlx_array_dtype(p[2].*) != mlx.mlx_array_dtype(parts[0][2].*)) return null;
        }
        widths[i] = wsh[0];
    }
    const join = struct {
        fn run(ps: []const [3]*mlx.mlx_array, which: usize, str: mlx.mlx_stream) !mlx.mlx_array {
            var arrs: [4]mlx.mlx_array = undefined;
            for (ps, 0..) |p, i| arrs[i] = p[which].*;
            const vec = mlx.mlx_vector_array_new_data(&arrs, ps.len);
            defer _ = mlx.mlx_vector_array_free(vec);
            var joined = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(joined);
            try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 0, str));
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_contiguous(&out, joined, false, str));
            try mlx.check(mlx.mlx_array_eval(out));
            return out;
        }
    }.run;
    var fused = FusedRows{ .widths = widths, .count = @intCast(parts.len) };
    fused.w = try join(parts, 0, s);
    errdefer _ = mlx.mlx_array_free(fused.w);
    fused.s = try join(parts, 1, s);
    errdefer _ = mlx.mlx_array_free(fused.s);
    if (have_b) fused.b = try join(parts, 2, s);
    errdefer if (have_b) {
        _ = mlx.mlx_array_free(fused.b);
    };
    // Row views: the map's originals are released with the map, the views
    // keep the joined buffer alive.
    var start: c_int = 0;
    for (parts, 0..) |p, i| {
        const stop = start + widths[i];
        const srcs = [_]mlx.mlx_array{ fused.w, fused.s, fused.b };
        for (srcs, 0..) |src, which| {
            if (src.ctx == null) continue;
            const cols = mlx.getShape(src)[1];
            const lo = [_]c_int{ start, 0 };
            const hi = [_]c_int{ stop, cols };
            const st = [_]c_int{ 1, 1 };
            var view = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&view, src, &lo, 2, &hi, 2, &st, 2, s));
            p[which].* = view;
        }
        start = stop;
    }
    return fused;
}

/// A GGUF group (`sdk/quant/gguf`: raw ggml rows beside a bool sentinel naming their block type): parts of ONE type
/// join their rows into one weight beside one sentinel; each part keeps a row view and its own sentinel handle, so
/// the caller's release of the originals stays right.
fn fuseGgufRows(parts: []const [3]*mlx.mlx_array, s: mlx.mlx_stream) !?FusedRows {
    const sh0 = mlx.getShape(parts[0][1].*);
    const cols0 = mlx.getShape(parts[0][0].*)[mlx.getShape(parts[0][0].*).len - 1];
    // A tiled input (a 3-axis sentinel) never shares a row group.
    if (sh0.len != 1) return null;
    var widths: [4]c_int = @splat(0);
    var arrs: [4]mlx.mlx_array = undefined;
    for (parts, 0..) |p, i| {
        const w = p[0].*;
        const sc = p[1].*;
        if (w.ctx == null or sc.ctx == null or p[2].ctx != null) return null;
        if (mlx.mlx_array_dtype(sc) != .bool_ or mlx.mlx_array_dtype(w) != .uint8) return null;
        const sh = mlx.getShape(sc);
        const wsh = mlx.getShape(w);
        if (sh.len != 1 or sh[0] != sh0[0] or wsh.len != 2 or wsh[1] != cols0) return null;
        widths[i] = wsh[0];
        arrs[i] = w;
    }
    var fused = FusedRows{ .widths = widths, .count = @intCast(parts.len) };
    {
        const vec = mlx.mlx_vector_array_new_data(&arrs, parts.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        var joined = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(joined);
        try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 0, s));
        fused.w = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(fused.w);
        try mlx.check(mlx.mlx_contiguous(&fused.w, joined, false, s));
        try mlx.check(mlx.mlx_array_eval(fused.w));
    }
    errdefer _ = mlx.mlx_array_free(fused.w);
    fused.s = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(fused.s);
    try mlx.check(mlx.mlx_array_set(&fused.s, parts[0][1].*));
    var start: c_int = 0;
    for (parts, 0..) |p, i| {
        const stop = start + widths[i];
        var view = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&view, fused.w, &[_]c_int{ start, 0 }, 2, &[_]c_int{ stop, cols0 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        p[0].* = view;
        var own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&own, p[1].*));
        p[1].* = own;
        start = stop;
    }
    return fused;
}

/// `fuseRowGroup` plus ownership: the joined buffers go to `owned`; each
/// part's original is released — map parts (`names`, from index `name_from`)
/// have their entries swapped for the view, handle parts (Spark's split
/// copies, `parts[0..name_from]`) are dropped from `owned` and their views
/// parked there instead. Returns an empty group when nothing was fused.
pub fn fuseRowsInPlace(
    parts: [][3]*mlx.mlx_array,
    name_from: usize,
    names: []const []const u8,
    weights: *Weights,
    name_buf: *[256]u8,
    prefix: []const u8,
    li: u32,
    owned: *std.ArrayList(mlx.mlx_array),
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
) !FusedRows {
    var originals: [4][3]mlx.mlx_array = undefined;
    for (parts, 0..) |p, i| originals[i] = .{ p[0].*, p[1].*, p[2].* };
    const leaves = [_][]const u8{ "weight", "scales", "biases" };
    // Only map-owned handles are fused: a part the map does not hold under
    // its name (a materialized copy, another spelling) would stay resident
    // beside the joined buffer.
    for (parts[name_from..], name_from..) |p, i| {
        for (0..3) |which| {
            if (p[which].*.ctx == null) continue;
            const name = std.fmt.bufPrint(name_buf, "{s}.layers.{d}.{s}.{s}", .{ prefix, li, names[i - name_from], leaves[which] }) catch unreachable;
            const held = weights.get(name) orelse return .{};
            if (held.ctx != p[which].*.ctx) return .{};
        }
    }
    const fused = (try fuseRowGroup(parts, s)) orelse return .{};
    fused_row_groups += 1;
    try owned.append(allocator, fused.w);
    try owned.append(allocator, fused.s);
    if (fused.b.ctx != null) try owned.append(allocator, fused.b);
    for (parts, 0..) |p, i| {
        for (0..3) |which| {
            const view = p[which].*;
            if (view.ctx == null) continue;
            if (i < name_from) {
                try owned.append(allocator, view);
                for (owned.items, 0..) |a, j| {
                    if (a.ctx == originals[i][which].ctx) {
                        _ = mlx.mlx_array_free(a);
                        _ = owned.swapRemove(j);
                        break;
                    }
                }
            } else {
                const name = std.fmt.bufPrint(name_buf, "{s}.layers.{d}.{s}.{s}", .{ prefix, li, names[i - name_from], leaves[which] }) catch unreachable;
                weights.replace(name, view);
            }
        }
    }
    return fused;
}

// ── a join frees its sources ──
//
// One invariant, owned here: a joined source's buffer is freed at its join. The load's tensor map (the `abi.Source`
// the plugin reads) keeps only row views of the joined buffer under the source's names, shapes and dtypes, so a load
// holds its kept bytes plus one join at a time, never every joined source at once (`runtime/preflight.zig`
// `PackTransient.join` prices exactly that).

/// Which source tensor each projection leaf a load's reader handed out shares its buffer with, by the source's name
/// for it. A reader notes each projection it loads (`note`); a join (`joinAndRelease`) finds each part's tensor here
/// and swaps it for a row view of the joined buffer. The reader frees the table when it closes (`deinit`).
pub const Links = struct {
    names: std.AutoHashMapUnmanaged(usize, []u8) = .empty,

    /// Notes the leaves of the projection `base` (`<base>.weight`, `.scales`, `.biases`), each one whose source tensor
    /// has its shape and dtype. An allocation failure leaves a leaf unnoted: its buffer is then freed when the load
    /// ends, as before the join freed it.
    pub fn note(l: *Links, src: *const quant_abi.Source, base: []const u8, leaves: [3]mlx.mlx_array) void {
        for (leaves, [_][]const u8{ "weight", "scales", "biases" }) |leaf, suffix| {
            if (leaf.ctx == null) continue;
            var nb: [320]u8 = undefined;
            const full = std.fmt.bufPrint(&nb, "{s}.{s}", .{ base, suffix }) catch continue;
            if (!sameLayout(.{ .ctx = src.tensor(full).ctx }, leaf)) continue;
            const name = links_gpa.dupe(u8, full) catch continue;
            const gop = l.names.getOrPut(links_gpa, @intFromPtr(leaf.ctx.?)) catch {
                links_gpa.free(name);
                continue;
            };
            if (gop.found_existing) links_gpa.free(gop.value_ptr.*);
            gop.value_ptr.* = name;
        }
    }

    /// The source's own handle of the tensor `leaf` was noted against, when the two share one buffer (the same data
    /// pointer, both evaluated); the note is dropped either way. Empty when there is none.
    fn take(l: *Links, src: *const quant_abi.Source, leaf: mlx.mlx_array) mlx.mlx_array {
        const key = @intFromPtr(leaf.ctx orelse return .{ .ctx = null });
        const kv = l.names.fetchRemove(key) orelse return .{ .ctx = null };
        defer links_gpa.free(kv.value);
        const held: mlx.mlx_array = .{ .ctx = src.tensor(kv.value).ctx };
        return if (sameBuffer(held, leaf)) held else .{ .ctx = null };
    }

    pub fn deinit(l: *Links) void {
        var it = l.names.valueIterator();
        while (it.next()) |v| links_gpa.free(v.*);
        l.names.deinit(links_gpa);
        l.* = .{};
    }
};

const links_gpa = std.heap.c_allocator;

fn sameLayout(a: mlx.mlx_array, b: mlx.mlx_array) bool {
    if (a.ctx == null or b.ctx == null) return false;
    if (mlx.mlx_array_dtype(a) != mlx.mlx_array_dtype(b)) return false;
    return std.mem.eql(c_int, mlx.getShape(a), mlx.getShape(b));
}

/// `a` and `b` are one buffer: the same layout and data pointer, both evaluated (an unevaluated array has no data).
fn sameBuffer(a: mlx.mlx_array, b: mlx.mlx_array) bool {
    if (!sameLayout(a, b)) return false;
    var ready_a = false;
    var ready_b = false;
    if (mlx._mlx_array_is_available(&ready_a, a) != 0 or mlx._mlx_array_is_available(&ready_b, b) != 0) return false;
    if (!ready_a or !ready_b) return false;
    const pa = mlx.mlx_array_data_uint8(a) orelse return false;
    const pb = mlx.mlx_array_data_uint8(b) orelse return false;
    return pa == pb;
}

/// Rows [start, start + n) of `a` (every other axis whole), a view.
fn rowView(a: mlx.mlx_array, start: c_int, n: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(a);
    if (sh.len == 0 or sh.len > 4) return error.RowViewRank;
    var lo: [4]c_int = @splat(0);
    var hi: [4]c_int = undefined;
    const st: [4]c_int = @splat(1);
    for (sh, 0..) |d, i| hi[i] = d;
    lo[0] = start;
    hi[0] = start + n;
    const nd: usize = sh.len;
    var view = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_slice(&view, a, &lo, nd, &hi, nd, &st, nd, s));
    return view;
}

/// Hands the source a row view of `joined` in place of each of `held`: the source's own handles of the tensors joined
/// into it, in row order, `widths[i]` rows each from row `start`. Each held buffer is freed now (when nothing else
/// holds it), and `get` and the engine's reads after the load see the same name, shape and dtype. Returns each part's
/// new handle in the source, empty where the source took none (no handle, a view of another layout, an old host, a
/// source without `replace`); a later join of `joined` into a bigger buffer hands those on in turn.
pub fn releaseToRows(src: *const quant_abi.Source, held: []const mlx.mlx_array, widths: []const c_int, start: c_int, joined: mlx.mlx_array, s: mlx.mlx_stream) ![4]mlx.mlx_array {
    var out: [4]mlx.mlx_array = @splat(.{ .ctx = null });
    std.debug.assert(held.len == widths.len and held.len <= 4);
    var row = start;
    for (held, widths, 0..) |h, w, i| {
        defer row += w;
        if (h.ctx == null or joined.ctx == null) continue;
        // A tensor two parts share is swapped once.
        if (for (held[0..i]) |e| {
            if (e.ctx == h.ctx) break true;
        } else false) continue;
        const view = try rowView(joined, row, w, s);
        if (sameLayout(view, h) and src.replaceTensor(.{ .ctx = h.ctx }, .{ .ctx = view.ctx })) {
            out[i] = view;
        } else _ = mlx.mlx_array_free(view);
    }
    return out;
}

/// `releaseToRows` over each leaf a group joined (weight, scales, biases; a GGUF group joins its weights only):
/// `held[i]` the source's handles of part i's leaves, `widths[i]` its rows, part 0 from row `start`. Returns the
/// source's new handles, as `releaseToRows`.
fn releaseGroup(src: *const quant_abi.Source, held: []const [3]mlx.mlx_array, widths: []const c_int, start: c_int, joined: [3]mlx.mlx_array, s: mlx.mlx_stream) ![4][3]mlx.mlx_array {
    var out: [4][3]mlx.mlx_array = @splat(@splat(.{ .ctx = null }));
    const n = held.len;
    const gguf = joined[1].ctx != null and mlx.mlx_array_dtype(joined[1]) == .bool_;
    for (joined, 0..) |j, which| {
        if (j.ctx == null or (gguf and which > 0)) continue;
        var col: [4]mlx.mlx_array = undefined;
        for (held, 0..) |h, i| col[i] = h[which];
        const got = try releaseToRows(src, col[0..n], widths, start, j, s);
        for (0..n) |i| out[i][which] = got[i];
    }
    return out;
}

/// The release half of `joinAndRelease`, for a join built elsewhere: `joined`'s leaves hold `orig`'s parts in row
/// order from row `start`, `widths[i]` rows each (other rows are the join's own: a pad, other parts). Each part's
/// source tensor, found in `links`, becomes a row view of `joined`. Every part and `joined` must be evaluated.
pub fn releaseJoined(src: *const quant_abi.Source, links: *Links, orig: []const [3]mlx.mlx_array, widths: []const c_int, start: c_int, joined: [3]mlx.mlx_array, s: mlx.mlx_stream) !void {
    var held: [4][3]mlx.mlx_array = undefined;
    for (orig, 0..) |o, i| for (o, 0..) |a, which| {
        held[i][which] = links.take(src, a);
    };
    _ = try releaseGroup(src, held[0..orig.len], widths, start, joined, s);
}

/// `fuseRowGroup` that frees each part's buffer at the join: the source tensor each part's leaf shares (noted in
/// `links` by the reader) becomes a row view of the joined buffer. The parts' own handles (the values `parts` pointed
/// at before the call) stay the caller's to free, as with `fuseRowGroup`.
pub fn joinAndRelease(src: *const quant_abi.Source, links: *Links, parts: []const [3]*mlx.mlx_array, s: mlx.mlx_stream) !?FusedRows {
    var orig: [4][3]mlx.mlx_array = undefined;
    for (parts, 0..) |p, i| orig[i] = .{ p[0].*, p[1].*, p[2].* };
    const fused = (try fuseRowGroup(parts, s)) orelse return null;
    try releaseJoined(src, links, orig[0..parts.len], fused.widths[0..parts.len], 0, .{ fused.w, fused.s, fused.b }, s);
    return fused;
}

/// Slice `[B, S, total]` back into the three projections. At decode (B*S == 1)
/// every slice is contiguous memory; at prefill they are strided views whose
/// later reshape to [B,S,H,D] splits the stride-1 axis, which MLX expresses as
/// a view rather than a copy.
pub fn sliceQkvPart(out: *mlx.mlx_array, qkv: mlx.mlx_array, start: c_int, width: c_int, s: mlx.mlx_stream) !void {
    const sh = mlx.getShape(qkv);
    var lo: [3]c_int = .{ 0, 0, start };
    var hi: [3]c_int = .{ sh[0], sh[1], start + width };
    const st = [_]c_int{ 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(out, qkv, &lo, 3, &hi, 3, &st, 3, s));
}

/// A packed bank holds each expert's gate and up projections in one tensor
/// `experts.gate_up_proj` of shape [E, 2*M, X], gate rows first (HF chunks
/// the projected output in halves: gate = [..., :M], up = [..., M:]).
/// Slicing axis 1 maps the packed layout onto MoeMlpWeights' separate
/// switch_gate_*/switch_up_* fields with zero forward-pass changes; the same
/// split serves the packed-u32 weight, its scales, and its biases (all share
/// the [E, rows, X] expert-output layout — quant groups run along axis 2).
/// Caller owns both returned arrays.
/// Join N same-input-width projections into one by stacking their OUTPUT rows.
/// Quantization survives the join untouched: affine groups run along the INPUT
/// axis, so rows stay independent and the scales/biases concatenate on the same
/// axis as the packed codes. Returns an owned array (caller records it in
/// `owned_bf16`); a null-ctx member means "this triple is dense", which the
/// caller resolves before calling.
///
/// Used by KDA, whose checkpoint ships q/k/v as three separate projections and
/// three separate depthwise convs where the forward wants one of each — doing
/// it at load keeps the recurrence's hot path identical to GatedDeltaNet's.
/// Whether a set of same-role projections can be JOINED on the output-row
/// axis. `cols` is each one's trailing dim — the PACKED width for a quantized
/// weight, the input width for a dense one. They must all agree: mlx's
/// concatenate needs identical trailing dims (a mismatch is an MLX-level
/// error, which is uncatchable and takes the process with it), and a joined
/// weight resolves ONE (bits, group_size) from its packed geometry, so a trio
/// quantized at mixed widths would serve two thirds of its rows at the wrong
/// scale even if the concatenate somehow succeeded. Pure so the predicate is
/// testable without building arrays.
pub fn joinableCols(cols: []const c_int) bool {
    if (cols.len == 0) return false;
    for (cols[1..]) |c| {
        if (c != cols[0]) return false;
    }
    return true;
}

/// A projection triple (`scales`/`biases` null-ctx when dense). Borrowed handles.
pub const QW = struct {
    w: mlx.mlx_array = .{ .ctx = null },
    s: mlx.mlx_array = .{ .ctx = null },
    b: mlx.mlx_array = .{ .ctx = null },
};

// ── tests ──

const qmatmulBits = @import("qmatmul.zig").qmatmulBits;

test "fused row projections are bit-identical to the separate matmuls at decode widths" {
    // Bar: for M in 1..FUSED_ROWS_MAX_M the joined matmul's slices equal the
    // separate matmuls byte for byte, and each rewritten VIEW equals its
    // original at a prefill width too (the separate path must not move).
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const allocator = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xF05ED);
    const rnd = prng.random();
    const K: c_int = 2560;
    const Q = struct { w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array };
    const quant = struct {
        fn f(a: std.mem.Allocator, r: std.Random, st: mlx.mlx_stream, rows: c_int, cols: c_int) !Q {
            const buf = try a.alloc(f32, @intCast(rows * cols));
            defer a.free(buf);
            for (buf) |*v| v.* = (r.float(f32) - 0.5) * 0.2;
            const sh = [_]c_int{ rows, cols };
            const w32 = mlx.mlx_array_new_data(buf.ptr, &sh, 2, .float32);
            defer _ = mlx.mlx_array_free(w32);
            var wb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wb);
            try mlx.check(mlx.mlx_astype(&wb, w32, .bfloat16, st));
            var triple = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(triple);
            try mlx.check(mlx.mlx_quantize(&triple, wb, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, st));
            var q: Q = undefined;
            q.w = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&q.w, triple, 0));
            q.sc = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&q.sc, triple, 1));
            q.bi = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&q.bi, triple, 2));
            return q;
        }
    }.f;
    const groups = [_][]const c_int{ &.{ 4096, 1024, 1024, 16 }, &.{ 2048, 512, 512 }, &.{ 10240, 10240 }, &.{ 10240, 6144, 48, 48 } };
    for (groups) |widths| {
        var orig: [4]Q = undefined;
        var live: [4]Q = undefined;
        for (widths, 0..) |n, i| {
            orig[i] = try quant(allocator, rnd, s, n, K);
            live[i] = orig[i];
        }
        defer for (orig[0..widths.len]) |q| {
            _ = mlx.mlx_array_free(q.w);
            _ = mlx.mlx_array_free(q.sc);
            _ = mlx.mlx_array_free(q.bi);
        };
        var parts: [4][3]*mlx.mlx_array = undefined;
        for (0..widths.len) |i| parts[i] = .{ &live[i].w, &live[i].sc, &live[i].bi };
        const fused = (try fuseRowGroup(parts[0..widths.len], s)) orelse return error.FusedRowsDeclined;
        defer {
            _ = mlx.mlx_array_free(fused.w);
            _ = mlx.mlx_array_free(fused.s);
            _ = mlx.mlx_array_free(fused.b);
            for (live[0..widths.len]) |q| {
                _ = mlx.mlx_array_free(q.w);
                _ = mlx.mlx_array_free(q.sc);
                _ = mlx.mlx_array_free(q.bi);
            }
        }
        for ([_]c_int{ 1, 2, 3, 5, 8, 64 }) |m| {
            const xb = try allocator.alloc(f32, @intCast(m * K));
            defer allocator.free(xb);
            for (xb) |*v| v.* = (rnd.float(f32) - 0.5) * 2.0;
            const xsh = [_]c_int{ 1, m, K };
            const x32 = mlx.mlx_array_new_data(xb.ptr, &xsh, 3, .float32);
            defer _ = mlx.mlx_array_free(x32);
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_astype(&x, x32, .bfloat16, s));
            var y_all = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_all);
            if (m <= FUSED_ROWS_MAX_M) y_all = try qmatmulBits(x, fused.w, fused.s, fused.b, 4, 64, .affine, s);
            for (0..widths.len) |i| {
                const ref = try qmatmulBits(x, orig[i].w, orig[i].sc, orig[i].bi, 4, 64, .affine, s);
                defer _ = mlx.mlx_array_free(ref);
                const via_view = try qmatmulBits(x, live[i].w, live[i].sc, live[i].bi, 4, 64, .affine, s);
                defer _ = mlx.mlx_array_free(via_view);
                const cnt: usize = @intCast(m * widths[i]);
                const h1 = try allocator.alloc(f32, cnt);
                defer allocator.free(h1);
                const h2 = try allocator.alloc(f32, cnt);
                defer allocator.free(h2);
                try testReadF32(ref, h1, s);
                try testReadF32(via_view, h2, s);
                try testing.expectEqualSlices(f32, h1, h2);
                if (m <= FUSED_ROWS_MAX_M) {
                    var part = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(part);
                    try fused.part(&part, y_all, i, s);
                    try testReadF32(part, h2, s);
                    try testing.expectEqualSlices(f32, h1, h2);
                }
            }
        }
    }
}

test "joinableCols: a KDA q/k/v trio joins only when all three are quantized alike" {
    const t = std.testing;
    // Uniform 4-bit: all three pack to the same width.
    try t.expect(joinableCols(&[_]c_int{ 192, 192, 192 }));
    // Dense bf16: the trailing dim is the input width, still uniform.
    try t.expect(joinableCols(&[_]c_int{ 1536, 1536, 1536 }));
    // Bias-less quant: no scales at all, all zeros — uniform.
    try t.expect(joinableCols(&[_]c_int{ 0, 0, 0 }));
    // q at 8-bit beside k/v at 4-bit: mlx's concatenate rejects this at a
    // level we cannot catch, so the loader has to see it first.
    try t.expect(!joinableCols(&[_]c_int{ 384, 192, 192 }));
    try t.expect(!joinableCols(&[_]c_int{ 192, 192, 96 }));
    try t.expect(!joinableCols(&[_]c_int{}));
}

test "a GGUF group joins raw rows of one block type, each part a view beside its own sentinel; mixed types decline" {
    const s = mlx.gpuStream();
    const Sentinel = struct {
        fn of(ty_id: c_int, st: mlx.mlx_stream) !mlx.mlx_array {
            var out = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&out, &[_]c_int{ty_id}, 1, .bool_, st));
            return out;
        }
    };
    var bytes: [6 * 34]u8 = undefined;
    for (&bytes, 0..) |*b, i| b.* = @intCast(i % 251);
    var w = [_]mlx.mlx_array{ mlx.mlx_array_new_data(&bytes, &[_]c_int{ 2, 34 }, 2, .uint8), mlx.mlx_array_new_data(bytes[68..].ptr, &[_]c_int{ 4, 34 }, 2, .uint8) };
    var sc = [_]mlx.mlx_array{ try Sentinel.of(9, s), try Sentinel.of(9, s) };
    var bi = [_]mlx.mlx_array{ .{ .ctx = null }, .{ .ctx = null } };
    const parts = [_][3]*mlx.mlx_array{ .{ &w[0], &sc[0], &bi[0] }, .{ &w[1], &sc[1], &bi[1] } };
    const originals = [_]mlx.mlx_array{ w[0], w[1], sc[0], sc[1] };
    const fused = (try fuseRowGroup(&parts, s)).?;
    // The caller releases the originals (`ld.join`): every part still holds its own handles.
    for (originals) |a| _ = mlx.mlx_array_free(a);
    defer for ([_]mlx.mlx_array{ fused.w, fused.s, w[0], w[1], sc[0], sc[1] }) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try testing.expectEqualSlices(c_int, &.{ 6, 34 }, mlx.getShape(fused.w));
    try testing.expectEqualSlices(c_int, &.{ 2, 4 }, fused.widths[0..2]);
    try testing.expectEqualSlices(c_int, &.{9}, mlx.getShape(sc[1]));
    try mlx.check(mlx.mlx_array_eval(w[1]));
    try testing.expectEqualSlices(u8, bytes[68..][0 .. 4 * 34], (mlx.mlx_array_data_uint8(w[1]) orelse return error.NoData)[0 .. 4 * 34]);

    var w2 = [_]mlx.mlx_array{ mlx.mlx_array_new_data(&bytes, &[_]c_int{ 2, 34 }, 2, .uint8), mlx.mlx_array_new_data(&bytes, &[_]c_int{ 2, 34 }, 2, .uint8) };
    var sc2 = [_]mlx.mlx_array{ try Sentinel.of(9, s), try Sentinel.of(3, s) };
    defer for ([_]mlx.mlx_array{ w2[0], w2[1], sc2[0], sc2[1] }) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const mixed = [_][3]*mlx.mlx_array{ .{ &w2[0], &sc2[0], &bi[0] }, .{ &w2[1], &sc2[1], &bi[1] } };
    try testing.expect(try fuseRowGroup(&mixed, s) == null);
}
