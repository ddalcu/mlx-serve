//! Target tap helpers for the DSpine2 drafter.
//!
//! The QSA reader of every DSpine2 layer attends to a normalized view of the target's
//! sparse-attention cache (`spec/dspine2/spec §2.2`, reference `tail_and_commit.py:1025-1103`):
//! at committed length `L_c <= 2048` that is the dense prefix (positions `0..L_c-1`); past
//! the budget it is up to 1536 sparse target-selected positions followed by the trailing
//! 512-token window (`[L_c-512, L_c-1]`). The MLX-Serve target publishes QSA picks as
//! compressed block ids (`qwen4_exp/qsa/indexer.zig`, `block_topk = budget / ratio = 512`),
//! which expand to 4 token positions per block.
//!
//! This file is pure host code (no MLX): it turns the latest committed row's raw block picks
//! into the `[2048] i32` slot list the draft graph consumes (`Inputs.qsa_sel`). In v1 the
//! target KV pool is a dense logical-order view, so the slot index *is* the token position
//! (`req_to_token` is the identity).

const std = @import("std");
const mlx = @import("../../../../mlx/ffi.zig");
const dspine2_config = @import("config.zig");

const A = mlx.mlx_array;

/// Per-forward capture of the target QSA topk block picks (`ctx.qsa_blocks`
/// at layers `qsa_target_layers = [23,27,31,35,39]`). `blocks[slot]` is
/// `[1,S,kb]` i32 (sorted block ids, `INT_MAX` padded) or null when the target
/// took the dense/all-visible path; `kv_len` is the target KV length at the
/// capture (absolute positions).
pub const QsaRoundTap = struct {
    layers: [5]u32 = .{ 23, 27, 31, 35, 39 },
    blocks: [5]A = @splat(.{ .ctx = null }),
    kv_len: [5]c_int = @splat(0),
    complete_blocks: [5]c_int = @splat(0),

    pub fn slotFor(self: *const QsaRoundTap, layer: u32) ?usize {
        for (self.layers, 0..) |l, i| {
            if (l == layer) return i;
        }
        return null;
    }

    /// Drop the retained handles and reset to null (between rounds).
    pub fn clear(self: *QsaRoundTap) void {
        for (&self.blocks) |*b| {
            if (b.ctx != null) _ = mlx.mlx_array_free(b.*);
            b.* = .{ .ctx = null };
        }
    }

    pub fn deinit(self: *QsaRoundTap) void {
        self.clear();
    }
};

/// Per-forward capture of the target GDN boundary mixer input (`pre.mixed` at
/// layers `[34,38]`), shape `[1,S,H]` bf16, all rows of the forward.
pub const GdnRoundTap = struct {
    layers: [2]u32 = .{ 34, 38 },
    rows: [2]A = @splat(.{ .ctx = null }),
    seq_len: [2]c_int = @splat(0),

    pub fn slotFor(self: *const GdnRoundTap, layer: u32) ?usize {
        for (self.layers, 0..) |l, i| {
            if (l == layer) return i;
        }
        return null;
    }

    pub fn clear(self: *GdnRoundTap) void {
        for (&self.rows) |*r| {
            if (r.ctx != null) _ = mlx.mlx_array_free(r.*);
            r.* = .{ .ctx = null };
        }
    }

    pub fn deinit(self: *GdnRoundTap) void {
        self.clear();
    }
};

/// Number of KV slots the draft graph reads per QSA layer (`K_SEL`).
pub const MAX_SEL: usize = 2048;
/// Number of trailing contiguous tokens always attended to past the budget (`W_LOC`).
pub const TAIL_WIN: usize = 512;
/// Sparse candidates kept past the budget (`K_SEL - W_LOC`).
pub const SPARSE_CAP: usize = MAX_SEL - TAIL_WIN;
/// Compressed block width of QSA block picks (`COMPRESS_RATIO`).
pub const COMPRESS_RATIO: u32 = 4;
/// Number of raw block columns the target may publish (`K_SEL / COMPRESS_RATIO`, `K_RAW`).
pub const K_RAW_BLOCKS: usize = MAX_SEL / COMPRESS_RATIO;

/// Normalize the QSA slot list for committed length `committed_len`, filling `out_sel`
/// (`[2048] i32`, `-1` padded) and returning the count (`cnt`).
///
/// * `raw_picks == null`: the target did not publish a sparse block selection (it was in
///   the dense all-visible regime, `complete_blocks <= 512`); every complete block is
///   treated as selected (`raw[i] = i`).
/// * `raw_picks` is a slice of block ids (first `min(len, 512)` columns; `< 0` = padding,
///   `INT_MAX` = padding); block `b` expands to positions `b*4 .. b*4+3`.
///
/// The block path has no sink de-duplication in the reference kernel
/// (`dup_sink = false` when `IS_BLOCK_IDX`), hence none here.
///
/// `has_prefix_split` is reserved for a future split-KV dense view; v1 always passes `false`
/// (the dense logical-order view makes the slot index equal the token position).
pub fn normalizeQsaSlots(
    out_sel: *[MAX_SEL]i32,
    raw_picks: ?[]const i32,
    complete_blocks: usize,
    committed_len: usize,
    ratio: u32,
    has_prefix_split: bool,
) i32 {
    _ = has_prefix_split;
    const ratio_u: usize = if (ratio == 0) COMPRESS_RATIO else ratio;
    @memset(out_sel[0..], -1);

    const l_c = committed_len;
    if (l_c == 0) return 0;

    // Dense regime: slots are the identity map over the first `L_c` positions.
    if (l_c <= MAX_SEL) {
        for (0..l_c) |i| out_sel[i] = @intCast(i);
        return @intCast(l_c);
    }

    // Sparse regime: at most 1536 selected positions below `tail_start`, then the trailing
    // 512-token window in ascending order.
    const tail_start: i64 = @intCast(l_c - TAIL_WIN);
    const ratio_i: i64 = @intCast(ratio_u);
    const k_raw_sel: usize = MAX_SEL / ratio_u; // 512 block columns for ratio 4

    var n_sp: usize = 0;
    var o: usize = 0;
    while (o < MAX_SEL and n_sp < SPARSE_CAP) : (o += 1) {
        const blk_col = o / ratio_u;
        var blk: i64 = -1;
        if (raw_picks) |picks| {
            if (blk_col < picks.len and blk_col < k_raw_sel) blk = picks[blk_col];
        } else if (blk_col < complete_blocks and blk_col < k_raw_sel) {
            blk = @intCast(blk_col);
        }
        if (blk < 0) continue;
        const cand = blk * ratio_i + @as(i64, @intCast(o % ratio_u));
        if (cand >= tail_start) continue;
        out_sel[n_sp] = @intCast(cand);
        n_sp += 1;
    }

    for (0..TAIL_WIN) |w| out_sel[n_sp + w] = @intCast(tail_start + @as(i64, @intCast(w)));
    return @intCast(n_sp + TAIL_WIN);
}

// ── per-request rolling tap state ────────────────────────────────────────────────────────────

/// Per-request rolling tap state across target forwards (plan §2.3).
///
/// Every handle field is owned by this context and is kept evaluated: `commit` slices the
/// last committed row out of the round's captures, evaluates the new rolling handles (so
/// the caller may free the round captures right after `commit` returns), and then replaces
/// the old handles. `sel`/`cnt` are the host-side `normalizeQsaSlots` cache for each QSA
/// layer, refreshed by `refreshSel` at the end of every commit. `pick_host` is a host copy
/// of the retained picks row, so `refreshSel` stays pure host code.
pub const Dspine2TapCtx = struct {
    allocator: std.mem.Allocator,
    /// Copy of the draft config (fixed arrays, no borrowed slices; avoids a lifetime tie to
    /// `Dspine2Model`). QSA normalization uses the fixed `COMPRESS_RATIO` (the config has no
    /// separate target compress-ratio field).
    cfg: dspine2_config.Config,
    n_cap: u32,
    // rolling state (owned handles; null/ctx==null when unset)
    h_last: A = .{ .ctx = null }, // [1,1,H] bf16 (lm_head input at last committed row a-1)
    aux_last: [5]A = @splat(.{ .ctx = null }), // [1,1,H] bf16 (aux mixer inputs at layers 20,24,28,32,36)
    bnd_x: [2]A = @splat(.{ .ctx = null }), // [1,3,H] bf16 (GDN boundary rows for layers 34,38; oldest->newest, zero-padded front)
    bnd_valid: [2]u8 = .{ 0, 0 }, // 0..3 valid newest rows (right-aligned)
    qsa_picks: [5]A = @splat(.{ .ctx = null }), // retained [1,1,kb] i32 picks from the last committed row (row n_commit-1), or null
    qsa_pick_len: [5]usize = @splat(0), // kb (number of block id columns) of the retained picks
    kv_len: [5]c_int = @splat(0), // target KV length (absolute) at capture
    pick_host: [5][K_RAW_BLOCKS]i32 = undefined, // host copy of the picks row (filled in commit)
    sel: [5][MAX_SEL]i32 = undefined, // normalized slot list for the draft graph's qsa_sel
    cnt: [5]i32 = @splat(0), // normalized count for qsa_cnt
    committed_len: usize = 0, // anchor position + n_commit after the last commit

    pub fn init(allocator: std.mem.Allocator, cfg: dspine2_config.Config, n_cap: u32) Dspine2TapCtx {
        var self = Dspine2TapCtx{
            .allocator = allocator,
            .cfg = cfg,
            .n_cap = n_cap,
        };
        for (0..5) |l| {
            @memset(self.pick_host[l][0..], -1);
            @memset(self.sel[l][0..], -1);
        }
        return self;
    }

    /// Free every owned handle (including `h_last`/`aux_last`/`bnd_x`/`qsa_picks`).
    pub fn deinit(self: *Dspine2TapCtx) void {
        freeA(&self.h_last);
        for (&self.aux_last) |*x| freeA(x);
        for (&self.bnd_x) |*x| freeA(x);
        for (&self.qsa_picks) |*x| freeA(x);
        self.bnd_valid = .{ 0, 0 };
        self.qsa_pick_len = @splat(0);
        self.kv_len = @splat(0);
        self.cnt = @splat(0);
        self.committed_len = 0;
    }

    /// Fold one target forward's captures into the rolling state and refresh `sel`/`cnt`.
    ///
    /// * `caps[0..5]` are the aux taps `[1,S,H]` bf16 (layers 20,24,28,32,36), `caps[5]` is
    ///   the final hidden `[1,S,H]` (lm_head input). Row `n_commit-1` becomes
    ///   `aux_last[0..5]` / `h_last` as `[1,1,H]`.
    /// * `bnd_rows[g]` are the GDN boundary captures `[1,S,H]` for layers 34/38 (or null to
    ///   leave that pool's ring untouched). The last `k = min(n_commit,3)` rows of the
    ///   committed prefix are appended to the newest `keep = min(3-k, bnd_valid)` old valid
    ///   rows; remaining front rows are zero-padded so the ring is always `[1,3,H]` with
    ///   valid rows right-aligned.
    /// * `qsa_blocks[l]` are `[1,S,kb]` i32 block picks (or null for the dense/all-visible
    ///   path). Row `n_commit-1` is copied to host `pick_host[l][0..kb]` and its sliced
    ///   `[1,1,kb]` handle is retained; `qsa_kv_len[l]` becomes `kv_len[l]`.
    ///
    /// All new rolling handles are evaluated at the end of `commit`, before the caller frees
    /// the round captures.
    pub fn commit(
        self: *Dspine2TapCtx,
        caps: []const mlx.mlx_array,
        bnd_rows: [2]mlx.mlx_array,
        qsa_blocks: [5]mlx.mlx_array,
        qsa_kv_len: [5]c_int,
        anchor_pos: usize,
        n_commit: usize,
        s: mlx.mlx_stream,
    ) !void {
        if (caps.len < 6) return error.Dspine2TapShape;
        if (n_commit == 0) return error.Dspine2TapShape;

        // Validate every capture shape before mutating any state.
        var h_dim: c_int = 0;
        for (caps[0..6], 0..) |c, i| {
            const sh = mlx.getShape(c);
            if (sh.len != 3 or sh[0] != 1 or sh[2] <= 0) return error.Dspine2TapShape;
            if (@as(usize, @intCast(sh[1])) < n_commit) return error.Dspine2TapShape;
            if (i == 0) h_dim = sh[2] else if (sh[2] != h_dim) return error.Dspine2TapShape;
        }
        for (bnd_rows) |b| {
            if (b.ctx == null) continue;
            const sh = mlx.getShape(b);
            if (sh.len != 3 or sh[0] != 1 or sh[2] != h_dim) return error.Dspine2TapShape;
            if (@as(usize, @intCast(sh[1])) < n_commit) return error.Dspine2TapShape;
        }
        for (qsa_blocks) |q| {
            if (q.ctx == null) continue;
            const sh = mlx.getShape(q);
            if (sh.len != 3 or sh[0] != 1) return error.Dspine2QsaPickShape;
            if (@as(usize, @intCast(sh[1])) < n_commit) return error.Dspine2QsaPickShape;
            if (sh[2] <= 0 or @as(usize, @intCast(sh[2])) > K_RAW_BLOCKS) return error.Dspine2QsaPickShape;
            if (mlx.mlx_array_dtype(q) != .int32) return error.Dspine2QsaPickShape;
        }

        var new_h: A = .{ .ctx = null };
        var new_aux: [5]A = @splat(.{ .ctx = null });
        var new_bnd: [2]A = @splat(.{ .ctx = null });
        var new_bnd_valid: [2]u8 = self.bnd_valid;
        var new_qsa: [5]A = @splat(.{ .ctx = null });
        var new_pick_len: [5]usize = @splat(0);
        var tmp_pick: [5][K_RAW_BLOCKS]i32 = undefined;

        // If anything below fails, free the partially built handles; old state stays intact.
        errdefer {
            freeA(&new_h);
            for (&new_aux) |*x| freeA(x);
            for (&new_bnd) |*x| freeA(x);
            for (&new_qsa) |*x| freeA(x);
        }

        // 1. Last committed row of the hidden captures: h_last + aux_last[0..5].
        {
            const row = n_commit - 1;
            new_h = try sliceAxis1(caps[5], row, row + 1, s);
            try evalHandle(new_h);
            for (0..5) |i| {
                new_aux[i] = try sliceAxis1(caps[i], row, row + 1, s);
                try evalHandle(new_aux[i]);
            }
        }

        // 2. GDN boundary ring update per pool.
        for (0..2) |g| {
            if (bnd_rows[g].ctx == null) continue;
            const k = @min(n_commit, 3);
            const old_valid: usize = @intCast(self.bnd_valid[g]);
            const keep: usize = if (self.bnd_x[g].ctx != null) @min(3 - k, old_valid) else 0;
            const pad = 3 - keep - k;

            var parts: [3]A = @splat(.{ .ctx = null });
            var n_parts: usize = 0;
            {
                errdefer for (&parts) |*p| freeA(p);
                if (pad > 0) {
                    parts[n_parts] = try zeros3(
                        .{ 1, @intCast(pad), h_dim },
                        mlx.mlx_array_dtype(bnd_rows[g]),
                        s,
                    );
                    n_parts += 1;
                }
                if (keep > 0) {
                    parts[n_parts] = try sliceAxis1(self.bnd_x[g], 3 - keep, 3, s);
                    n_parts += 1;
                }
                parts[n_parts] = try sliceAxis1(bnd_rows[g], n_commit - k, n_commit, s);
                n_parts += 1;
                const cat = try concatAxis1(parts[0..n_parts], s);
                for (&parts) |*p| freeA(p);
                new_bnd[g] = cat;
            }
            try evalHandle(new_bnd[g]);
            new_bnd_valid[g] = @intCast(keep + k);
        }

        // 3. QSA block picks for row n_commit-1 (host copy + retained row slice).
        for (0..5) |l| {
            if (qsa_blocks[l].ctx == null) continue;
            const kb: usize = @intCast(mlx.getShape(qsa_blocks[l])[2]);
            const row = n_commit - 1;
            var qrow = try sliceAxis1(qsa_blocks[l], row, row + 1, s);
            errdefer freeA(&qrow);
            try evalHandle(qrow);
            // Materialize a contiguous row so `mlx_array_data_int32` is unambiguous.
            var qc = mlx.mlx_array_new();
            errdefer freeA(&qc);
            try mlx.check(mlx.mlx_contiguous(&qc, qrow, false, s));
            try evalHandle(qc);
            const data = mlx.mlx_array_data_int32(qc) orelse return error.Dspine2QsaPickShape;
            @memcpy(tmp_pick[l][0..kb], data[0..kb]);
            freeA(&qrow);
            new_qsa[l] = qc;
            qc = .{ .ctx = null };
            new_pick_len[l] = kb;
        }

        // 4. Swap the freshly built rolling handles into the ctx.
        freeA(&self.h_last);
        self.h_last = new_h;
        new_h = .{ .ctx = null };
        for (0..5) |i| {
            freeA(&self.aux_last[i]);
            self.aux_last[i] = new_aux[i];
            new_aux[i] = .{ .ctx = null };
        }
        for (0..2) |g| {
            if (new_bnd[g].ctx == null) continue; // pool had a null capture: keep old ring
            freeA(&self.bnd_x[g]);
            self.bnd_x[g] = new_bnd[g];
            new_bnd[g] = .{ .ctx = null };
            self.bnd_valid[g] = new_bnd_valid[g];
        }
        for (0..5) |l| {
            if (new_qsa[l].ctx != null) {
                freeA(&self.qsa_picks[l]);
                self.qsa_picks[l] = new_qsa[l];
                new_qsa[l] = .{ .ctx = null };
                self.qsa_pick_len[l] = new_pick_len[l];
                @memset(self.pick_host[l][0..], -1);
                @memcpy(self.pick_host[l][0..new_pick_len[l]], tmp_pick[l][0..new_pick_len[l]]);
            } else {
                freeA(&self.qsa_picks[l]);
                self.qsa_pick_len[l] = 0;
                @memset(self.pick_host[l][0..], -1);
            }
            self.kv_len[l] = qsa_kv_len[l];
        }

        self.committed_len = anchor_pos + n_commit;
        self.refreshSel();
    }

    /// Pure-host refresh of `sel`/`cnt` for all 5 QSA layers from `committed_len`, `kv_len`
    /// and the retained `qsa_picks` host copy.
    pub fn refreshSel(self: *Dspine2TapCtx) void {
        const ratio: u32 = COMPRESS_RATIO;
        for (0..5) |l| {
            const raw: ?[]const i32 = if (self.qsa_picks[l].ctx != null)
                self.pick_host[l][0..self.qsa_pick_len[l]]
            else
                null;
            const kv = self.kv_len[l];
            const complete_blocks: usize = if (kv <= 0) 0 else @intCast(@divTrunc(kv, @as(c_int, @intCast(ratio))));
            self.cnt[l] = normalizeQsaSlots(&self.sel[l], raw, complete_blocks, self.committed_len, ratio, false);
        }
    }
};

fn freeA(x: *A) void {
    if (x.ctx != null) _ = mlx.mlx_array_free(x.*);
    x.* = .{ .ctx = null };
}

fn evalHandle(x: A) !void {
    try mlx.check(mlx.mlx_array_eval(x));
}

/// Slice rows `[lo, hi)` along axis 1 of a `[1,S,D]` capture, keeping the size-1 axis
/// (`[1, hi-lo, D]` owned view; caller evaluates before freeing the parent).
fn sliceAxis1(x: A, lo: usize, hi: usize, s: mlx.mlx_stream) !A {
    const sh = mlx.getShape(x);
    if (sh.len != 3 or sh[0] != 1) return error.Dspine2TapShape;
    if (lo > hi or hi > @as(usize, @intCast(sh[1]))) return error.Dspine2TapShape;
    const start = [3]c_int{ 0, @intCast(lo), 0 };
    const stop = [3]c_int{ 1, @intCast(hi), sh[2] };
    const strides = [3]c_int{ 1, 1, 1 };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, x, &start, 3, &stop, 3, &strides, 3, s));
    return out;
}

fn concatAxis1(parts: []const A, s: mlx.mlx_stream) !A {
    const vec = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 1, s));
    return out;
}

fn zeros3(shape: [3]c_int, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !A {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_zeros(&out, &shape, 3, dt, s));
    return out;
}

// ── tests ──────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn expectSelPrefix(out: *const [MAX_SEL]i32, want: []const i32) !void {
    try testing.expectEqualSlices(i32, want, out[0..want.len]);
}

test "dspine2 taps: dense slot list is the identity up to the budget" {
    var out: [MAX_SEL]i32 = undefined;
    const cases = [_]usize{ 0, 1, 100, MAX_SEL };
    for (cases) |lc| {
        const cnt = normalizeQsaSlots(&out, null, 0, lc, COMPRESS_RATIO, false);
        try testing.expectEqual(@as(i32, @intCast(lc)), cnt);
        for (0..MAX_SEL) |i| {
            const want: i32 = if (i < lc) @intCast(i) else -1;
            try testing.expectEqual(want, out[i]);
        }
    }
}

test "dspine2 taps: past the budget, sorted block picks + trailing window" {
    var out: [MAX_SEL]i32 = undefined;
    // L_c = 4096: tail_start = 3584, complete_blocks = 1024, 512 block picks.
    var picks: [512]i32 = undefined;
    for (&picks, 0..) |*p, i| p.* = @intCast(i);

    const cnt = normalizeQsaSlots(&out, &picks, 1024, 4096, COMPRESS_RATIO, false);
    // Candidates from blocks 0..511 are positions 0..2047, all < tail_start (3584).
    // Only 1536 fit; blocks 0..383 fill all 1536 sparse slots (positions 0..1535).
    try testing.expectEqual(@as(i32, 2048), cnt);
    for (0..SPARSE_CAP) |i| try testing.expectEqual(@as(i32, @intCast(i)), out[i]);
    for (0..TAIL_WIN) |w| try testing.expectEqual(@as(i32, @intCast(3584 + w)), out[SPARSE_CAP + w]);
}

test "dspine2 taps: padded picks and out-of-tail candidates are dropped" {
    var out: [MAX_SEL]i32 = undefined;
    // L_c = 2049: tail_start = 1537.
    // Picks: block 400 (pos 1600..1603, all >= tail_start -> dropped); block 10 (40..43 kept);
    // block -1 padding; block INT_MAX padding.
    var picks: [K_RAW_BLOCKS]i32 = @splat(-1);
    picks[0] = 400;
    picks[1] = 10;
    picks[2] = std.math.maxInt(i32);
    picks[3] = 300; // 1200..1203 kept
    picks[4] = -1;
    picks[5] = 384; // 1536 < 1537 kept

    const cnt = normalizeQsaSlots(&out, &picks, 512, 2049, COMPRESS_RATIO, false);
    // kept sparse: 40,41,42,43 (block 10); 1200..1203 (block 300); 1536 (block 384) => 9
    try expectSelPrefix(&out, &.{ 40, 41, 42, 43, 1200, 1201, 1202, 1203, 1536, 1537, 1538, 1539 });
    try testing.expectEqual(@as(i32, 9 + 512), cnt);
    try testing.expectEqual(@as(i32, 1537), out[9]);
    try testing.expectEqual(@as(i32, 2048), out[@as(usize, @intCast(cnt)) - 1]);
    try testing.expectEqual(@as(i32, -1), out[@intCast(cnt)]);
}

test "dspine2 taps: all-visible synthesis (raw == null) at the 2049 boundary" {
    var out: [MAX_SEL]i32 = undefined;
    // L_c = 2049, complete_blocks = 512, no sparse picks published: blocks 0..511 all visible.
    const cnt = normalizeQsaSlots(&out, null, 512, 2049, COMPRESS_RATIO, false);
    try testing.expectEqual(@as(i32, 2048), cnt);
    // Candidates are positions 0..2047, all < 1537; the 1536 cap keeps 0..1535, then the
    // tail 1537..2048 fills the rest (the gap at 1536 is never emitted).
    for (0..SPARSE_CAP) |i| try testing.expectEqual(@as(i32, @intCast(i)), out[i]);
    for (0..TAIL_WIN) |w| try testing.expectEqual(@as(i32, @intCast(1537 + w)), out[SPARSE_CAP + w]);
    try testing.expectEqual(@as(i32, 2048), cnt);
}

test "dspine2 taps: raw == null only covers complete blocks below the cap" {
    var out: [MAX_SEL]i32 = undefined;
    // L_c = 4096 but a target that did not publish picks: only 512 raw block columns exist,
    // so candidates are positions 0..2047 -> 1536 kept + tail 3584..4095.
    const cnt = normalizeQsaSlots(&out, null, 1024, 4096, COMPRESS_RATIO, false);
    try testing.expectEqual(@as(i32, 2048), cnt);
    try testing.expectEqual(@as(i32, 0), out[0]);
    try testing.expectEqual(@as(i32, 1535), out[1535]);
    try testing.expectEqual(@as(i32, 3584), out[1536]);
    try testing.expectEqual(@as(i32, 4095), out[2047]);
}

test "dspine2 taps: sparse cap is exactly 1536 then the 512 tail" {
    var out: [MAX_SEL]i32 = undefined;
    // L_c = 100000, tail_start = 99488. Picks are blocks 100..611 (positions 400..2447),
    // all below tail_start; the first 384 blocks fill the sparse cap.
    var picks: [512]i32 = undefined;
    for (&picks, 0..) |*p, i| p.* = @intCast(100 + i);
    const cnt = normalizeQsaSlots(&out, &picks, 25000, 100000, COMPRESS_RATIO, false);
    try testing.expectEqual(@as(i32, 2048), cnt);
    for (0..SPARSE_CAP) |i| try testing.expectEqual(@as(i32, @intCast(400 + i)), out[i]);
    for (0..TAIL_WIN) |w| try testing.expectEqual(@as(i32, @intCast(99488 + w)), out[SPARSE_CAP + w]);
    try testing.expectEqual(@as(i32, 99999), out[2047]);
}

test "dspine2 taps: sparse candidates stop before the trailing window overlap" {
    var out: [MAX_SEL]i32 = undefined;
    // L_c = 2560: tail_start = 2048. Block 512 would be position 2048..2051 (not < tail_start).
    // With picks = blocks 500..511, only blocks 500..511 (positions 2000..2047) are kept.
    var picks: [K_RAW_BLOCKS]i32 = @splat(-1);
    for (0..12) |i| picks[i] = @intCast(500 + i);
    const cnt = normalizeQsaSlots(&out, &picks, 640, 2560, COMPRESS_RATIO, false);
    try testing.expectEqual(@as(i32, 48 + 512), cnt);
    for (0..48) |i| try testing.expectEqual(@as(i32, @intCast(2000 + i)), out[i]);
    for (0..512) |w| try testing.expectEqual(@as(i32, @intCast(2048 + w)), out[48 + w]);
    try testing.expectEqual(@as(i32, -1), out[@intCast(cnt)]);
}

// ── Dspine2TapCtx tests ─────────────────────────────────────────────────────────────────────

test "dspine2 taps: Dspine2TapCtx refreshSel is pure host (dense and synthesized dense)" {
    const alloc = testing.allocator;
    var ctx = Dspine2TapCtx.init(alloc, .{}, 40);
    defer ctx.deinit();

    ctx.committed_len = 100;
    ctx.kv_len = @splat(100);
    ctx.refreshSel();
    for (0..5) |l| {
        try testing.expectEqual(@as(i32, 100), ctx.cnt[l]);
        for (0..100) |i| try testing.expectEqual(@as(i32, @intCast(i)), ctx.sel[l][i]);
        try testing.expectEqual(@as(i32, -1), ctx.sel[l][100]);
    }

    ctx.committed_len = 4096;
    ctx.kv_len = @splat(4096);
    ctx.refreshSel();
    var out: [MAX_SEL]i32 = undefined;
    const want_cnt = normalizeQsaSlots(&out, null, 1024, 4096, COMPRESS_RATIO, false);
    for (0..5) |l| {
        try testing.expectEqual(want_cnt, ctx.cnt[l]);
        try testing.expectEqualSlices(i32, out[0..], ctx.sel[l][0..]);
    }
    // Still all handles null, so deinit is a no-op free.
    try testing.expect(ctx.h_last.ctx == null);
    try testing.expect(ctx.bnd_x[0].ctx == null);
    try testing.expect(ctx.qsa_picks[0].ctx == null);
}

fn bf16Bits(x: f32) u16 {
    return @intCast(@as(u32, @bitCast(x)) >> 16);
}

fn f32ToBf16(try_s: mlx.mlx_stream, data: []const f32, shape: []const c_int) !A {
    const raw = mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .float32);
    defer _ = mlx.mlx_array_free(raw);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, raw, .bfloat16, try_s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

fn mkBf16Rows(alloc: std.mem.Allocator, s: mlx.mlx_stream, h: usize, markers: []const f32) !A {
    const nrows = markers.len;
    const data = try alloc.alloc(f32, nrows * h);
    defer alloc.free(data);
    for (0..nrows) |r| {
        @memset(data[r * h .. (r + 1) * h], markers[r]);
    }
    const shape = [3]c_int{ 1, @intCast(nrows), @intCast(h) };
    return f32ToBf16(s, data, &shape);
}

fn mkI32Array(data: []const i32, shape: []const c_int) !A {
    const arr = mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .int32);
    errdefer _ = mlx.mlx_array_free(arr);
    try mlx.check(mlx.mlx_array_eval(arr));
    return arr;
}

fn expectShape(a: A, want: []const c_int) !void {
    try testing.expectEqualSlices(c_int, want, mlx.getShape(a));
}

fn expectBf16Rows(a: A, markers: []const f32, h: usize) !void {
    const sh = mlx.getShape(a);
    try testing.expectEqual(@as(usize, 3), sh.len);
    try testing.expectEqual(@as(c_int, 1), sh[0]);
    try testing.expectEqual(@as(c_int, @intCast(markers.len)), sh[1]);
    try testing.expectEqual(@as(c_int, @intCast(h)), sh[2]);
    try mlx.check(mlx.mlx_array_eval(a));
    const ptr = mlx.mlx_array_data_bfloat16(a) orelse return error.MlxArrayDataNull;
    for (markers, 0..) |m, r| {
        const want = bf16Bits(m);
        for (0..h) |d| try testing.expectEqual(want, ptr[r * h + d]);
    }
}

test "dspine2 taps: Dspine2TapCtx commit takes the last committed row and rolls the bnd ring" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = testing.allocator;
    const s = mlx.gpuStream();
    const H = 2048;

    var ctx = Dspine2TapCtx.init(alloc, .{}, 40);
    defer ctx.deinit();

    // Commit 1: S=4, n_commit=4, anchor_pos=100.
    var caps: [6]A = @splat(.{ .ctx = null });
    defer for (&caps) |*c| freeA(c);
    for (0..6) |i| {
        const base: f32 = @floatFromInt(10 * (i + 1));
        const markers = [_]f32{ base, base + 1, base + 2, base + 3 };
        caps[i] = try mkBf16Rows(alloc, s, H, &markers);
    }
    var bnd_rows: [2]A = @splat(.{ .ctx = null });
    defer for (&bnd_rows) |*x| freeA(x);
    bnd_rows[0] = try mkBf16Rows(alloc, s, H, &.{ 1, 2, 3, 4 });
    bnd_rows[1] = try mkBf16Rows(alloc, s, H, &.{ 11, 12, 13, 14 });
    var qsa_blocks: [5]A = @splat(.{ .ctx = null });
    defer for (&qsa_blocks) |*x| freeA(x);
    const kv1 = [5]c_int{ 104, 104, 104, 104, 104 };
    try ctx.commit(&caps, bnd_rows, qsa_blocks, kv1, 100, 4, s);

    try expectShape(ctx.h_last, &.{ 1, 1, H });
    try expectBf16Rows(ctx.h_last, &.{63}, H); // caps[5] row 3 = 60+3
    for (0..5) |i| {
        try expectShape(ctx.aux_last[i], &.{ 1, 1, H });
        try expectBf16Rows(ctx.aux_last[i], &.{@as(f32, @floatFromInt(10 * (i + 1) + 3))}, H);
    }
    try expectShape(ctx.bnd_x[0], &.{ 1, 3, H });
    try expectShape(ctx.bnd_x[1], &.{ 1, 3, H });
    try expectBf16Rows(ctx.bnd_x[0], &.{ 2, 3, 4 }, H);
    try expectBf16Rows(ctx.bnd_x[1], &.{ 12, 13, 14 }, H);
    try testing.expectEqual([2]u8{ 3, 3 }, ctx.bnd_valid);
    try testing.expectEqual(@as(usize, 104), ctx.committed_len);
    for (0..5) |l| {
        try testing.expectEqual(@as(c_int, 104), ctx.kv_len[l]);
        try testing.expect(ctx.qsa_picks[l].ctx == null);
        try testing.expectEqual(@as(i32, 104), ctx.cnt[l]);
        for (0..104) |i| try testing.expectEqual(@as(i32, @intCast(i)), ctx.sel[l][i]);
        try testing.expectEqual(@as(i32, -1), ctx.sel[l][104]);
    }

    // Commit 2: S=2, n_commit=2, anchor_pos=104. Ring = 1 old row + 2 new rows.
    var caps2: [6]A = @splat(.{ .ctx = null });
    defer for (&caps2) |*c| freeA(c);
    for (0..6) |i| {
        const base: f32 = @floatFromInt(100 + 10 * i);
        const markers = [_]f32{ base, base + 1 };
        caps2[i] = try mkBf16Rows(alloc, s, H, &markers);
    }
    var bnd_rows2: [2]A = @splat(.{ .ctx = null });
    defer for (&bnd_rows2) |*x| freeA(x);
    bnd_rows2[0] = try mkBf16Rows(alloc, s, H, &.{ 31, 32 });
    bnd_rows2[1] = try mkBf16Rows(alloc, s, H, &.{ 41, 42 });
    const kv2 = [5]c_int{ 106, 106, 106, 106, 106 };
    try ctx.commit(&caps2, bnd_rows2, qsa_blocks, kv2, 104, 2, s);

    try expectShape(ctx.h_last, &.{ 1, 1, H });
    try expectBf16Rows(ctx.h_last, &.{151}, H); // caps2[5] row 1 = 150+1
    for (0..5) |i| {
        try expectBf16Rows(ctx.aux_last[i], &.{@as(f32, @floatFromInt(100 + 10 * i + 1))}, H);
    }
    try expectBf16Rows(ctx.bnd_x[0], &.{ 4, 31, 32 }, H);
    try expectBf16Rows(ctx.bnd_x[1], &.{ 14, 41, 42 }, H);
    try testing.expectEqual([2]u8{ 3, 3 }, ctx.bnd_valid);
    try testing.expectEqual(@as(usize, 106), ctx.committed_len);
    for (0..5) |l| {
        try testing.expectEqual(@as(c_int, 106), ctx.kv_len[l]);
        try testing.expectEqual(@as(i32, 106), ctx.cnt[l]);
        for (0..106) |i| try testing.expectEqual(@as(i32, @intCast(i)), ctx.sel[l][i]);
        try testing.expectEqual(@as(i32, -1), ctx.sel[l][106]);
    }
}

test "dspine2 taps: Dspine2TapCtx first commit with two rows zero-pads the bnd front" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = testing.allocator;
    const s = mlx.gpuStream();
    const H = 2048;

    var ctx = Dspine2TapCtx.init(alloc, .{}, 40);
    defer ctx.deinit();

    var caps: [6]A = @splat(.{ .ctx = null });
    defer for (&caps) |*c| freeA(c);
    for (0..6) |i| {
        const base: f32 = @floatFromInt(10 + 10 * i);
        const markers = [_]f32{ base, base + 1 };
        caps[i] = try mkBf16Rows(alloc, s, H, &markers);
    }
    var bnd_rows: [2]A = @splat(.{ .ctx = null });
    defer for (&bnd_rows) |*x| freeA(x);
    bnd_rows[0] = try mkBf16Rows(alloc, s, H, &.{ 5, 6 });
    bnd_rows[1] = try mkBf16Rows(alloc, s, H, &.{ 7, 8 });
    var qsa_blocks: [5]A = @splat(.{ .ctx = null });
    defer for (&qsa_blocks) |*x| freeA(x);
    const kv = [5]c_int{ 2, 2, 2, 2, 2 };
    try ctx.commit(&caps, bnd_rows, qsa_blocks, kv, 0, 2, s);

    try expectShape(ctx.h_last, &.{ 1, 1, H });
    try expectBf16Rows(ctx.h_last, &.{61}, H); // caps[5] row 1 = 60+1
    for (0..5) |i| {
        try expectBf16Rows(ctx.aux_last[i], &.{@as(f32, @floatFromInt(10 + 10 * i + 1))}, H);
    }
    // Fresh ctx: old_valid=0, k=2 -> keep=0, pad=1, valid=2.
    try expectShape(ctx.bnd_x[0], &.{ 1, 3, H });
    try expectShape(ctx.bnd_x[1], &.{ 1, 3, H });
    try expectBf16Rows(ctx.bnd_x[0], &.{ 0, 5, 6 }, H);
    try expectBf16Rows(ctx.bnd_x[1], &.{ 0, 7, 8 }, H);
    try testing.expectEqual([2]u8{ 2, 2 }, ctx.bnd_valid);
    try testing.expectEqual(@as(usize, 2), ctx.committed_len);
    for (0..5) |l| {
        try testing.expectEqual(@as(c_int, 2), ctx.kv_len[l]);
        try testing.expectEqual(@as(i32, 2), ctx.cnt[l]);
        try testing.expectEqual(@as(i32, 0), ctx.sel[l][0]);
        try testing.expectEqual(@as(i32, 1), ctx.sel[l][1]);
        try testing.expectEqual(@as(i32, -1), ctx.sel[l][2]);
    }
}

test "dspine2 taps: Dspine2TapCtx sparse qsa picks normalize past the budget" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = testing.allocator;
    const s = mlx.gpuStream();
    const H = 2048;
    const S = 4;
    const L_c = 2100;

    var ctx = Dspine2TapCtx.init(alloc, .{}, 40);
    defer ctx.deinit();

    var caps: [6]A = @splat(.{ .ctx = null });
    defer for (&caps) |*c| freeA(c);
    for (0..6) |i| {
        const markers = [_]f32{ 1, 2, 3, 4 };
        caps[i] = try mkBf16Rows(alloc, s, H, &markers);
    }
    var bnd_rows: [2]A = .{ .{ .ctx = null }, .{ .ctx = null } };
    defer for (&bnd_rows) |*x| freeA(x);

    var layer_picks: [5][S * K_RAW_BLOCKS]i32 = undefined;
    for (&layer_picks) |*p| @memset(p[0..], -1);
    const last_row = (S - 1) * K_RAW_BLOCKS;
    layer_picks[0][last_row + 0] = 10;
    layer_picks[0][last_row + 1] = 300;
    layer_picks[0][last_row + 2] = 400; // pos 1600..1603 >= tail_start 1588 -> dropped
    layer_picks[2][last_row + 0] = 0;
    layer_picks[3][last_row + 0] = 500; // pos 2000..2003 >= tail_start -> dropped
    layer_picks[4][last_row + 0] = 395; // pos 1580..1583 kept
    layer_picks[4][last_row + 1] = 400; // dropped

    var qsa_blocks: [5]A = @splat(.{ .ctx = null });
    defer for (&qsa_blocks) |*x| freeA(x);
    const qshape = [3]c_int{ 1, S, K_RAW_BLOCKS };
    for (0..5) |l| {
        if (l == 1) continue; // layer 1: null -> dense/all-visible synthesis path
        qsa_blocks[l] = try mkI32Array(&layer_picks[l], &qshape);
    }
    const kv = [5]c_int{ L_c, L_c, L_c, L_c, L_c };
    try ctx.commit(&caps, bnd_rows, qsa_blocks, kv, 2096, S, s);

    try testing.expectEqual(@as(usize, 2100), ctx.committed_len);
    try testing.expect(ctx.qsa_picks[0].ctx != null);
    try testing.expect(ctx.qsa_picks[1].ctx == null);
    try testing.expectEqual(@as(usize, 512), ctx.qsa_pick_len[0]);
    try testing.expectEqual(@as(usize, 0), ctx.qsa_pick_len[1]);
    try testing.expectEqual(@as(i32, 10), ctx.pick_host[0][0]);
    try testing.expectEqual(@as(i32, 300), ctx.pick_host[0][1]);
    try testing.expectEqual(@as(i32, 400), ctx.pick_host[0][2]);

    // Layer 0 literal check: blocks 10, 300 kept (8 positions), block 400 dropped, then tail.
    try testing.expectEqual(@as(i32, 520), ctx.cnt[0]);
    try testing.expectEqualSlices(i32, &.{ 40, 41, 42, 43, 1200, 1201, 1202, 1203, 1588, 1589 }, ctx.sel[0][0..10]);
    try testing.expectEqual(@as(i32, 2099), ctx.sel[0][519]);
    try testing.expectEqual(@as(i32, -1), ctx.sel[0][520]);

    // Layer 1 (raw == null, complete_blocks = 525): synthesized dense -> 1536 cap + tail.
    try testing.expectEqual(@as(i32, 2048), ctx.cnt[1]);
    try testing.expectEqual(@as(i32, 0), ctx.sel[1][0]);
    try testing.expectEqual(@as(i32, 1535), ctx.sel[1][1535]);
    try testing.expectEqual(@as(i32, 1588), ctx.sel[1][1536]);
    try testing.expectEqual(@as(i32, 2099), ctx.sel[1][2047]);

    // Every layer matches normalizeQsaSlots for the retained picks row.
    var expected_sel: [MAX_SEL]i32 = undefined;
    for (0..5) |l| {
        const raw: ?[]const i32 = if (qsa_blocks[l].ctx != null) layer_picks[l][last_row .. last_row + K_RAW_BLOCKS] else null;
        const want_cnt = normalizeQsaSlots(&expected_sel, raw, L_c / COMPRESS_RATIO, L_c, COMPRESS_RATIO, false);
        try testing.expectEqual(want_cnt, ctx.cnt[l]);
        try testing.expectEqualSlices(i32, expected_sel[0..], ctx.sel[l][0..]);
        try testing.expectEqual(@as(c_int, L_c), ctx.kv_len[l]);
    }
}

test "dspine2 taps: Dspine2TapCtx rejects an oversized qsa pick row without mutating state" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const alloc = testing.allocator;
    const s = mlx.gpuStream();
    const H = 2048;

    var ctx = Dspine2TapCtx.init(alloc, .{}, 40);
    defer ctx.deinit();

    var caps: [6]A = @splat(.{ .ctx = null });
    defer for (&caps) |*c| freeA(c);
    for (0..6) |i| caps[i] = try mkBf16Rows(alloc, s, H, &.{ 1, 2 });

    var bnd_rows: [2]A = .{ .{ .ctx = null }, .{ .ctx = null } };
    defer for (&bnd_rows) |*x| freeA(x);

    const bad_shape = [3]c_int{ 1, 2, K_RAW_BLOCKS + 1 };
    const bad_data = try alloc.alloc(i32, 2 * (K_RAW_BLOCKS + 1));
    defer alloc.free(bad_data);
    @memset(bad_data, 0);
    var qsa_blocks: [5]A = @splat(.{ .ctx = null });
    defer for (&qsa_blocks) |*x| freeA(x);
    qsa_blocks[0] = try mkI32Array(bad_data, &bad_shape);

    const kv = [5]c_int{ 2, 2, 2, 2, 2 };
    try testing.expectError(error.Dspine2QsaPickShape, ctx.commit(&caps, bnd_rows, qsa_blocks, kv, 0, 2, s));
    try testing.expectEqual(@as(usize, 0), ctx.committed_len);
    try testing.expect(ctx.h_last.ctx == null);
    try testing.expect(ctx.aux_last[0].ctx == null);
    try testing.expect(ctx.bnd_x[0].ctx == null);
    try testing.expect(ctx.qsa_picks[0].ctx == null);
}
