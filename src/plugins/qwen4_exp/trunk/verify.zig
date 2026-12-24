//! A grouped verify's joined projections: every slot's verify rows of one layer projected as one matrix (attention
//! q/k/v and out, GDN qkv/z/a/b and out), each slot's mixer run on its own slice.
//! The grouped verify itself (`forwardRowAxisVerify`) lives here too.
//! copied_from: engines/mlx/verify/joined_rows.zig, engines/mlx/batched/row_axis_verify.zig.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const layered = @import("../../../engines/mlx/batched/layered.zig");
const ple = @import("../ple.zig");
const VerifyRollback = @import("../../../engines/mlx/batched/row_axis_verify.zig").VerifyRollback;
const ssmFreeSpecCapture = @import("../../../engines/mlx/ssm/entry.zig").ssmFreeSpecCapture;
const ssmRollbackFromCapture = @import("../../../engines/mlx/ssm/entry.zig").ssmRollbackFromCapture;
const log = @import("../../../sdk/util/log.zig");
const verify_projection = @import("../../../sdk/blocks/linear/verify_projection.zig");
const LinearAttnWeights = @import("../../../sdk/blocks/gdn/gated_delta_net.zig").LinearAttnWeights;
const verifyAttnProjection = verify_projection.verifyAttnProjection;
const verifyGdnProjection = verify_projection.verifyGdnProjection;
const MAX_BATCH_ROWS = @import("../../../engines/mlx/batched/layered.zig").MAX_BATCH_ROWS;
const ForwardCtx = @import("../../../engines/mlx/forward_ctx.zig").ForwardCtx;
const FullAttnWeights = @import("../../../engines/mlx/layer_weights.zig").FullAttnWeights;
const SSMCacheEntry = @import("../../../engines/mlx/ssm/entry.zig").SSMCacheEntry;
const Trunk = @import("../trunk.zig").Trunk;

pub const AttnVerifyInputs = struct {
    q: mlx.mlx_array = .{},
    k: mlx.mlx_array = .{},
    v: mlx.mlx_array = .{},
    idx_qk: mlx.mlx_array = .{},

    pub fn deinit(self: *AttnVerifyInputs) void {
        inline for (.{ "q", "k", "v", "idx_qk" }) |name| {
            if (@field(self, name).ctx != null) _ = mlx.mlx_array_free(@field(self, name));
        }
    }

    pub fn slice(self: *const AttnVerifyInputs, s: mlx.mlx_stream, start: c_int, width: c_int) !AttnVerifyInputs {
        var result: AttnVerifyInputs = .{};
        errdefer result.deinit();
        inline for (.{ "q", "k", "v", "idx_qk" }) |name| {
            const value = @field(self, name);
            if (value.ctx != null) {
                try mlx.check(mlx.mlx_slice(&@field(result, name), value, &.{ 0, start, 0 }, 3, &.{ 1, start + width, mlx.getShape(value)[2] }, 3, &.{ 1, 1, 1 }, 3, s));
            }
        }
        return result;
    }
};

pub const VerifyRowsKind = enum { attention, gdn };

pub fn verifyRowsJoined(
    self: *Trunk,
    comptime kind: VerifyRowsKind,
    inputs: []const mlx.mlx_array,
    entries: []const *SSMCacheEntry,
    ctxs: []const *ForwardCtx,
    generations: []const u64,
    layer: usize,
    w: switch (kind) {
        .attention => *const FullAttnWeights,
        .gdn => *const LinearAttnWeights,
    },
) !?[]mlx.mlx_array {
    // The joined projections read affine rows; an outside plugin's linears run per row.
    if (self.outside != null) return null;
    if (inputs.len < 2 or inputs.len > 8) return null;
    var widths: [MAX_BATCH_ROWS]c_int = undefined;
    var total: c_int = 0;
    for (inputs, 0..) |input, i| {
        const shape = mlx.getShape(input);
        if (shape.len != 3 or shape[0] != 1 or shape[2] != self.config.hidden_size or shape[1] < 2 or shape[1] > 6) return null;
        widths[i] = shape[1];
        total += shape[1];
    }
    if (total > verify_projection.VERIFY_JOINED_MAX_ROWS) return null;
    const vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var joined = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(joined);
    try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 1, self.s));
    var projections: switch (kind) {
        .attention => AttnVerifyInputs,
        .gdn => GdnVerifyInputs,
    } = .{};
    defer projections.deinit();
    inline for (switch (kind) {
        .attention => .{ "q", "k", "v" },
        .gdn => .{ "qkv", "z", "a", "b" },
    }) |name| {
        const part = switch (kind) {
            .attention => try verifyAttnProjection(self.s, joined, @field(w, name ++ "_w"), @field(w, name ++ "_s"), @field(w, name ++ "_b"), widths[0..inputs.len]),
            .gdn => try verifyGdnProjection(self.s, joined, @field(w, name ++ "_w"), @field(w, name ++ "_s"), @field(w, name ++ "_b"), widths[0..inputs.len]),
        };
        @field(projections, name) = part orelse return null;
    }
    var flat: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{});
    defer for (flat[0..inputs.len]) |value| {
        if (value.ctx != null) _ = mlx.mlx_array_free(value);
    };
    var offset: c_int = 0;
    for (inputs, entries, generations, 0..) |input, entry, generation, i| {
        flat[i] = switch (kind) {
            .attention => blk: {
                var values = try projections.slice(self.s, offset, widths[i]);
                defer values.deinit();
                self.fwd_gen = generation;
                const ctx = ctxs[i];
                break :blk try self.qwen4AttnProjected(ctx, input, w, entry, @intCast(layer), @intCast(ctx.moe_seq_offset.*), 0, 1, widths[i], true, &values, true);
            },
            .gdn => blk: {
                const values = try projections.slice(self.s, offset, widths[i]);
                self.fwd_gen = generation;
                break :blk try self.gatedDeltaNetProjected(input, w, entry, layer, 1, widths[i], true, values, true);
            },
        };
        offset += widths[i];
    }
    const out_w, const out_s, const out_b = switch (kind) {
        .attention => .{ w.o_w, w.o_s, w.o_b },
        .gdn => .{ w.out_w, w.out_s, w.out_b },
    };
    const flat_vec = mlx.mlx_vector_array_new_data(&flat, inputs.len);
    defer _ = mlx.mlx_vector_array_free(flat_vec);
    var joined_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(joined_flat);
    try mlx.check(mlx.mlx_concatenate_axis(&joined_flat, flat_vec, 1, self.s));
    const projected = switch (kind) {
        .attention => try verifyAttnProjection(self.s, joined_flat, out_w, out_s, out_b, widths[0..inputs.len]),
        .gdn => try verifyGdnProjection(self.s, joined_flat, out_w, out_s, out_b, widths[0..inputs.len]),
    };
    defer if (projected) |value| {
        _ = mlx.mlx_array_free(value);
    };
    const result = try self.allocator.alloc(mlx.mlx_array, inputs.len);
    var built: usize = 0;
    errdefer {
        for (result[0..built]) |value| _ = mlx.mlx_array_free(value);
        self.allocator.free(result);
    }
    offset = 0;
    for (inputs, 0..) |_, i| {
        if (projected) |value| {
            result[i] = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(result[i]);
            try mlx.check(mlx.mlx_slice(&result[i], value, &.{ 0, offset, 0 }, 3, &.{ 1, offset + widths[i], mlx.getShape(value)[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
        } else result[i] = switch (kind) {
            .attention => try self.attnProj(flat[i], out_w, out_s, out_b, false, @intCast(layer)),
            .gdn => try self.qmatmul(flat[i], out_w, out_s, out_b),
        };
        built += 1;
        offset += widths[i];
    }
    switch (kind) {
        .attention => {
            verify_projection.mtp_verify_attn_rows_calls +%= 1;
            if (projected != null) verify_projection.mtp_verify_attn_output_calls +%= 1;
        },
        .gdn => {
            verify_projection.mtp_verify_gdn_rows_calls +%= 1;
            if (projected != null) verify_projection.mtp_verify_gdn_output_calls +%= 1;
        },
    }
    const Once = struct {
        const tag = kind;
        var logged = false;
    };
    if (!Once.logged) {
        Once.logged = true;
        log.info("[batched] " ++ switch (kind) {
            .attention => "attention",
            .gdn => "GDN",
        } ++ " verify projections engaged (slots={d})\n", .{inputs.len});
    }
    return result;
}

pub fn attnVerifyRows(self: *Trunk, inputs: []const mlx.mlx_array, entries: []const *SSMCacheEntry, ctxs: []const *ForwardCtx, generations: []const u64, layer: usize, fa: *const FullAttnWeights) !?[]mlx.mlx_array {
    return self.verifyRowsJoined(.attention, inputs, entries, ctxs, generations, layer, fa);
}

pub const GdnVerifyInputs = struct {
    qkv: mlx.mlx_array = .{},
    z: mlx.mlx_array = .{},
    a: mlx.mlx_array = .{},
    b: mlx.mlx_array = .{},

    pub fn deinit(self: *GdnVerifyInputs) void {
        inline for (.{ "qkv", "z", "a", "b" }) |name| {
            if (@field(self, name).ctx != null) _ = mlx.mlx_array_free(@field(self, name));
        }
    }

    pub fn slice(self: *const GdnVerifyInputs, s: mlx.mlx_stream, start: c_int, width: c_int) !GdnVerifyInputs {
        var result: GdnVerifyInputs = .{};
        errdefer result.deinit();
        inline for (.{ "qkv", "z", "a", "b" }) |name| {
            const value = @field(self, name);
            try mlx.check(mlx.mlx_slice(&@field(result, name), value, &.{ 0, start, 0 }, 3, &.{ 1, start + width, mlx.getShape(value)[2] }, 3, &.{ 1, 1, 1 }, 3, s));
        }
        return result;
    }
};

pub fn gdnVerifyRows(self: *Trunk, inputs: []const mlx.mlx_array, entries: []const *SSMCacheEntry, generations: []const u64, layer: usize, la: *const LinearAttnWeights) !?[]mlx.mlx_array {
    if (la.combined_proj) return null;
    return self.verifyRowsJoined(.gdn, inputs, entries, &.{}, generations, layer, la);
}

const MergedVerifyPlan = struct {
    width: c_int,
    ragged: bool,
};

fn qwen4MergedVerifyPlan(self: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *ForwardCtx) ?MergedVerifyPlan {
    if (self.tp != null or self.qwen4 == null or !mlx.streamIsGpu(self.s)) return null;
    if (token_rows.len < 2 or token_rows.len > MAX_BATCH_ROWS or token_rows.len != ctxs.len) return null;
    var min_w: c_int = std.math.maxInt(c_int);
    var max_w: c_int = 0;
    const cap0: ?[]const u32 = if (ctxs[0].capture_layers) |cl| cl.ids else null;
    // Layer-tap capture in the merged path: one `[N,S,H]` per id lands in row 0's
    // `CaptureLayers` and is sliced per row after the forward. Needs the `pre.mixed`
    // capture sites (`dflash_bound`, synced by the caller) and identical ids on every row.
    if (cap0 != null and !self.config.dflash_bound) return null;
    for (token_rows, ctxs) |row, ctx| {
        const sh = mlx.getShape(row);
        if (sh.len != 2 or sh[0] != 1 or sh[1] < 1) return null;
        if (ctx.mrope_pos != null or ctx.vision_embeddings != null or ctx.capture_stream_all != null) return null;
        if ((ctx.capture_layers == null) != (cap0 == null)) return null;
        if (ctx.capture_layers) |cl| if (!std.mem.eql(u32, cap0.?, cl.ids)) return null;
        min_w = @min(min_w, sh[1]);
        max_w = @max(max_w, sh[1]);
    }
    if (max_w < 2) return null;
    const ragged = min_w != max_w;
    // Small ragged groups stay on `forwardQwen4VerifyRows`; wide groups (N > 8) or
    // ineligible ragged shapes right-pad to `max_w` so they never drop to serial forwards.
    if (ragged and token_rows.len <= 8 and self.qwen4VerifyRowsEligible(token_rows, ctxs)) return null;
    if (!self.batchedGdnReady(ctxs)) return null;
    return .{ .width = max_w, .ragged = ragged };
}

/// One verify block per slot (`[1, S]` rows): the grouped MoE rows where they fit (`qwen4VerifyRowsEligible`), else
/// each row's own forward, every recurrent row's state captured for its rollback and the deferred PLE settled after
/// every row's build. A group of two or more snapshots each slot first (`rollback_out` takes them, else an error
/// restores them).
/// copied_from: engines/mlx/batched/row_axis_verify.zig (`forwardRowAxisVerify`, the qwen4_exp arm).
pub fn forwardRowAxisVerify(
    self: *Trunk,
    token_rows: []const mlx.mlx_array,
    ctxs: []const *ForwardCtx,
    out_logits: []mlx.mlx_array,
    out_last: []mlx.mlx_array,
    out_all: []mlx.mlx_array,
    row_ns: ?[]u64,
    rollback_out: ?[]VerifyRollback,
) !void {
    std.debug.assert(token_rows.len == ctxs.len);
    std.debug.assert(out_logits.len >= token_rows.len and out_last.len >= token_rows.len and out_all.len >= token_rows.len);
    // DSpine2 group rounds (engine-side `spec/dspine2/group.zig`) reach the trunk without the plugin's
    // `runOne` `row_exact` sync: a verify carrying layer taps needs the `pre.mixed`/final capture sites,
    // which forward under `config.dflash_bound`. Sync it here for the duration of the verify.
    const saved_dflash_bound = self.config.dflash_bound;
    if (!saved_dflash_bound and ctxs.len > 0) {
        if (ctxs[0].capture_layers != null) self.config.dflash_bound = true;
    }
    defer self.config.dflash_bound = saved_dflash_bound;
    const outer_group_rows = verify_projection.verify_group_rows;
    verify_projection.verify_group_rows = token_rows.len;
    defer verify_projection.verify_group_rows = outer_group_rows;
    if (token_rows.len > 1 and !layered.row_axis_verify_logged) {
        layered.row_axis_verify_logged = true;
        log.info("[batched] row-axis mtp verify engaged (slots={d}, width={d})\n", .{ token_rows.len, mlx.getShape(token_rows[0])[1] });
    }
    if (row_ns) |ns| @memset(ns[0..token_rows.len], 0);
    self.verify_laps = .{};
    if (self.verify_joined_logits.ctx != null) {
        _ = mlx.mlx_array_free(self.verify_joined_logits);
        self.verify_joined_logits = .{ .ctx = null };
    }
    var rollback: [MAX_BATCH_ROWS]VerifyRollback = undefined;
    var n_rollback: usize = 0;
    defer for (rollback[0..n_rollback]) |*saved| saved.deinit();
    errdefer for (rollback[0..n_rollback]) |*saved| saved.restore();
    const merged_plan = qwen4MergedVerifyPlan(self, token_rows, ctxs);
    if (token_rows.len > 1) {
        if (token_rows.len > MAX_BATCH_ROWS) return error.MtpBatchTooWide;
        if (merged_plan == null) {
            for (ctxs) |ctx| try self.ssmGroupRelease(ctx);
        }
        for (ctxs, 0..) |ctx, i| {
            var snapshot_lap = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
            rollback[i] = try VerifyRollback.capture(self.allocator, &self.fwd_gen, ctx);
            n_rollback += 1;
            if (row_ns) |ns| ns[i] = snapshot_lap.read();
        }
    }
    var lap = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
    var built: usize = 0;
    var touched: usize = 0;
    errdefer {
        for (0..built) |i| {
            _ = mlx.mlx_array_free(out_logits[i]);
            _ = mlx.mlx_array_free(out_last[i]);
            _ = mlx.mlx_array_free(out_all[i]);
        }
        for (0..touched) |i| {
            ple.discardDeferredPle(self, ctxs[i]);
            if (ctxs[i].ssm_entries) |entries| for (entries) |*e| ssmFreeSpecCapture(e);
        }
    }
    var ple_already_flushed = false;
    if (merged_plan) |plan| {
        const n = token_rows.len;
        const width = plan.width;
        var orig_widths: [MAX_BATCH_ROWS]c_int = undefined;
        var padded_rows: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
        var n_padded: usize = 0;
        defer for (padded_rows[0..n_padded]) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        };
        const rows_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(rows_vec);
        for (token_rows, 0..) |row, i| {
            const w = mlx.getShape(row)[1];
            orig_widths[i] = w;
            if (w < width) {
                const pad = width - w;
                const zero = mlx.mlx_array_new_int(0);
                defer _ = mlx.mlx_array_free(zero);
                var padded = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(padded);
                try mlx.check(mlx.mlx_pad(&padded, row, &.{1}, 1, &.{0}, 1, &.{pad}, 1, zero, "constant", self.s));
                padded_rows[n_padded] = padded;
                n_padded += 1;
                _ = mlx.mlx_vector_array_append_value(rows_vec, padded);
            } else {
                _ = mlx.mlx_vector_array_append_value(rows_vec, row);
            }
        }
        var token_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(token_arr);
        try mlx.check(mlx.mlx_concatenate_axis(&token_arr, rows_vec, 0, self.s));
        // Dispatch `token_arr` right behind the draft chain so GPU-PLE history settle reads
        // it without waiting for the 40-layer verify trunk command buffer.
        {
            const tv = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{token_arr}, 1);
            defer _ = mlx.mlx_vector_array_free(tv);
            try mlx.check(mlx.mlx_async_eval(tv));
        }
        var rope_offsets: [MAX_BATCH_ROWS]u32 = undefined;
        for (ctxs, 0..) |ctx, i| rope_offsets[i] = @intCast(ctx.moe_seq_offset.*);
        var hidden_last = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(hidden_last);
        var hidden_all = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(hidden_all);
        const logits = try self.forwardMoeBatchedVerify(token_arr, ctxs, rope_offsets[0..n], &hidden_last, &hidden_all);
        defer _ = mlx.mlx_array_free(logits);
        // When `!plan.ragged`, every row has `orig_w == width`, so the loop below is
        // infallible and publishing inside `sliceAndPublishMergedVerify` only runs after
        // every fallible slice succeeds.
        const sliced = try sliceAndPublishMergedVerify(self.allocator, self.s, n, logits, hidden_last, hidden_all, if (!plan.ragged) &self.verify_joined_logits else null);
        defer self.allocator.free(sliced.l_rows);
        defer self.allocator.free(sliced.last_rows);
        defer self.allocator.free(sliced.all_rows);
        const l_rows = sliced.l_rows;
        const last_rows = sliced.last_rows;
        const all_rows = sliced.all_rows;
        // Layer taps: `forwardMoeBatchedVerify` wrote one `[N,S,H]` per id into row 0's
        // `CaptureLayers`. Slice each row's real positions `[1,w_i,H]` into that row's own
        // `CaptureLayers` (when it carries one) and release the full handle.
        if (ctxs[0].capture_layers) |cl0| for (cl0.out, 0..) |full, k| {
            if (full.ctx == null) continue;
            const fsh = mlx.getShape(full);
            var slice_rows: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
            var slice_n: usize = 0;
            errdefer for (slice_rows[0..slice_n]) |x| if (x.ctx != null) {
                _ = mlx.mlx_array_free(x);
            };
            for (0..n) |i| {
                // `mlx_array` is a `{ctx}` handle: slice into the row itself, not a
                // local copy stored before the call fills the pointer.
                slice_rows[i] = mlx.mlx_array_new();
                slice_n = i + 1;
                const ic: c_int = @intCast(i);
                try mlx.check(mlx.mlx_slice(&slice_rows[i], full, &[_]c_int{ ic, 0, 0 }, 3, &[_]c_int{ ic + 1, orig_widths[i], fsh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, self.s));
            }
            if (cl0.out[k].ctx != null) _ = mlx.mlx_array_free(cl0.out[k]);
            cl0.out[k] = .{ .ctx = null };
            for (slice_rows[0..n], 0..) |row, i| {
                const cli = ctxs[i].capture_layers orelse continue;
                if (k >= cli.out.len) continue;
                if (cli.out[k].ctx != null) _ = mlx.mlx_array_free(cli.out[k]);
                cli.out[k] = row;
                slice_rows[i] = .{ .ctx = null };
            }
            for (slice_rows[0..slice_n]) |x| {
                if (x.ctx != null) _ = mlx.mlx_array_free(x);
            }
        };
        var l_taken: usize = 0;
        errdefer for (l_rows[l_taken..]) |a| {
            _ = mlx.mlx_array_free(a);
        };
        var last_taken: usize = 0;
        errdefer for (last_rows[last_taken..]) |a| {
            _ = mlx.mlx_array_free(a);
        };
        var all_taken: usize = 0;
        errdefer for (all_rows[all_taken..]) |a| {
            _ = mlx.mlx_array_free(a);
        };
        for (0..n) |i| {
            const orig_w = orig_widths[i];
            if (orig_w == width) {
                ctxs[i].moe_seq_offset.* += @intCast(width);
                out_logits[i] = l_rows[i];
                l_taken = i + 1;
                out_last[i] = last_rows[i];
                last_taken = i + 1;
                out_all[i] = all_rows[i];
                all_taken = i + 1;
                built = i + 1;
                continue;
            }
            // Strip pad positions from outputs, KV, QSA, and pending GDN/PLE state so
            // full-accept callers never retain pad-token-0 history.
            const keep_len: usize = @intCast(orig_w);
            const kv_step_snap = ctxs[i].cache.step;
            try ctxs[i].cache.truncate(rope_offsets[i] + keep_len, self.s);
            ctxs[i].cache.step = kv_step_snap;
            ctxs[i].moe_seq_offset.* = rope_offsets[i] + keep_len;
            if (ctxs[i].ssm_entries) |entries| {
                const pad_i: c_int = width - orig_w;
                const pad_u32: u32 = @intCast(pad_i);
                for (entries) |*e| {
                    try ssmRollbackFromCapture(e, @intCast(orig_w - 1), @intCast(width), self.s);
                    if (e.spec_ple_len >= @as(u32, @intCast(width))) e.spec_ple_len -= pad_u32;
                    if (e.spec_state_seq.ctx != null) {
                        const ssh = mlx.getShape(e.spec_state_seq);
                        const keep_s: c_int = @max(orig_w - 1, 1);
                        if (ssh.len == 5 and ssh[0] > keep_s) {
                            var trimmed = mlx.mlx_array_new();
                            errdefer _ = mlx.mlx_array_free(trimmed);
                            try mlx.check(mlx.mlx_slice(&trimmed, e.spec_state_seq, &.{ 0, 0, 0, 0, 0 }, 5, &.{ keep_s, ssh[1], ssh[2], ssh[3], ssh[4] }, 5, &.{ 1, 1, 1, 1, 1 }, 5, self.s));
                            _ = mlx.mlx_array_free(e.spec_state_seq);
                            e.spec_state_seq = trimmed;
                        }
                    }
                    if (e.spec_conv_input.ctx != null) {
                        const csh = mlx.getShape(e.spec_conv_input);
                        var trimmed = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(trimmed);
                        try mlx.check(mlx.mlx_slice(&trimmed, e.spec_conv_input, &.{ 0, 0, 0 }, 3, &.{ csh[0], csh[1] - pad_i, csh[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
                        _ = mlx.mlx_array_free(e.spec_conv_input);
                        e.spec_conv_input = trimmed;
                    }
                    if (e.spec_ple_input.ctx != null) {
                        const psh = mlx.getShape(e.spec_ple_input);
                        var trimmed = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(trimmed);
                        try mlx.check(mlx.mlx_slice(&trimmed, e.spec_ple_input, &.{ 0, 0, 0 }, 3, &.{ psh[0], psh[1] - pad_i, psh[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
                        _ = mlx.mlx_array_free(e.spec_ple_input);
                        e.spec_ple_input = trimmed;
                    }
                }
            }
            const lsh = mlx.getShape(l_rows[i]);
            var l_trim = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(l_trim);
            try mlx.check(mlx.mlx_slice(&l_trim, l_rows[i], &.{ 0, 0, 0 }, 3, &.{ lsh[0], orig_w, lsh[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
            const ash = mlx.getShape(all_rows[i]);
            var a_trim = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(a_trim);
            try mlx.check(mlx.mlx_slice(&a_trim, all_rows[i], &.{ 0, 0, 0 }, 3, &.{ ash[0], orig_w, ash[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
            var last_trim = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(last_trim);
            try mlx.check(mlx.mlx_slice(&last_trim, all_rows[i], &.{ 0, orig_w - 1, 0 }, 3, &.{ ash[0], orig_w, ash[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
            _ = mlx.mlx_array_free(l_rows[i]);
            l_taken = i + 1;
            _ = mlx.mlx_array_free(last_rows[i]);
            last_taken = i + 1;
            _ = mlx.mlx_array_free(all_rows[i]);
            all_taken = i + 1;
            out_logits[i] = l_trim;
            out_last[i] = last_trim;
            out_all[i] = a_trim;
            built = i + 1;
        }
        ple_already_flushed = true;
        const group_ns = lap.read();
        self.verify_laps.build_ns += group_ns;
        if (row_ns) |ns| {
            for (ns[0..n]) |*value| value.* += group_ns;
        }
        lap.reset();
    } else if (self.qwen4VerifyRowsEligible(token_rows, ctxs)) {
        const Once = struct {
            var logged = false;
        };
        if (!Once.logged) {
            Once.logged = true;
            log.info("[batched] row-axis mtp verify grouped MoE engaged (slots={d})\n", .{token_rows.len});
        }
        for (ctxs) |ctx| {
            ctx.capture_ssm_seq = true;
            ctx.ple_defer = !self.hasStreamedExperts();
        }
        touched = token_rows.len;
        {
            defer for (ctxs) |ctx| {
                ctx.ple_defer = false;
                ctx.capture_ssm_seq = false;
            };
            try self.forwardQwen4VerifyRows(token_rows, ctxs, out_logits, out_last, out_all);
        }
        built = token_rows.len;
        const group_ns = lap.read();
        self.verify_laps.build_ns += group_ns;
        if (row_ns) |ns| {
            for (ns[0..token_rows.len]) |*value| value.* += group_ns;
        }
        lap.reset();
    } else {
        for (token_rows, ctxs, 0..) |row, ctx, i| {
            touched = i + 1;
            var last = mlx.mlx_array_new();
            var all = mlx.mlx_array_new();
            // Per-position SSM capture lets a partial accept roll back without a re-forward; the deferred PLE leaf
            // keeps the host gather out of the graph build.
            ctx.capture_ssm_seq = ctx.ssm_entries != null;
            ctx.ple_defer = !self.hasStreamedExperts();
            const logits = self.forwardWithCaptureAll(ctx, row, &last, &all) catch |e| {
                ctx.ple_defer = false;
                ctx.capture_ssm_seq = false;
                _ = mlx.mlx_array_free(last);
                _ = mlx.mlx_array_free(all);
                return e;
            };
            ctx.ple_defer = false;
            ctx.capture_ssm_seq = false;
            out_logits[i] = logits;
            out_last[i] = last;
            out_all[i] = all;
            built = i + 1;
            // Independent per-slot forwards share no graph edge across slots: materialize and settle streamed expert
            // slots before slot `i + 1` calls `fetch()` and overwrites still-unevaluated slot buffers.
            if (self.hasStreamedExperts()) {
                try self.evalAndSettleStreamed(&.{ out_logits[i], out_last[i], out_all[i] });
            }
            const row_build_ns = lap.read();
            self.verify_laps.build_ns += row_build_ns;
            lap.reset();
            if (row_ns) |ns| ns[i] += row_build_ns;
        }
    }
    // Fills the deferred PLE leaves and advances every row's n-gram history: after every row's build, before the
    // first eval downstream of a leaf and before any rollback.
    if (!ple_already_flushed) {
        try ple.flushDeferredPleGroup(self, ctxs[0..token_rows.len]);
        const ple_ns = lap.read();
        self.verify_laps.ple_ns = ple_ns;
        if (row_ns) |ns| ns[0] += ple_ns;
    }
    if (self.hasStreamedExperts()) {
        try self.evalAndSettleStreamedGroups(&.{
            out_logits[0..token_rows.len],
            out_last[0..token_rows.len],
            out_all[0..token_rows.len],
            &.{self.verify_joined_logits},
        });
    }
    if (rollback_out) |out| {
        @memcpy(out[0..n_rollback], rollback[0..n_rollback]);
        n_rollback = 0;
    }
}

const SlicedVerifyOutputs = struct {
    l_rows: []mlx.mlx_array,
    last_rows: []mlx.mlx_array,
    all_rows: []mlx.mlx_array,
};

fn sliceAndPublishMergedVerify(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    n: usize,
    logits: mlx.mlx_array,
    hidden_last: mlx.mlx_array,
    hidden_all: mlx.mlx_array,
    publish_slot: ?*mlx.mlx_array,
) !SlicedVerifyOutputs {
    const l_rows = try layered.sliceBatchRows(alloc, s, logits, n);
    errdefer {
        for (l_rows) |a| _ = mlx.mlx_array_free(a);
        alloc.free(l_rows);
    }
    const last_rows = try layered.sliceBatchRows(alloc, s, hidden_last, n);
    errdefer {
        for (last_rows) |a| _ = mlx.mlx_array_free(a);
        alloc.free(last_rows);
    }
    const all_rows = try layered.sliceBatchRows(alloc, s, hidden_all, n);
    errdefer {
        for (all_rows) |a| _ = mlx.mlx_array_free(a);
        alloc.free(all_rows);
    }
    if (publish_slot) |slot| {
        var published = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(published);
        try mlx.check(mlx.mlx_array_set(&published, logits));
        if (slot.ctx != null) _ = mlx.mlx_array_free(slot.*);
        slot.* = published;
    }
    return .{ .l_rows = l_rows, .last_rows = last_rows, .all_rows = all_rows };
}

/// The joined verify block of the last grouped verify, handed to the caller (null when it projected per row).
pub fn takeJoinedVerifyLogits(self: *Trunk) mlx.mlx_array {
    const out = self.verify_joined_logits;
    self.verify_joined_logits = .{ .ctx = null };
    return out;
}

test "joined verify logits stay unpublished when row slicing fails" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_zeros(&logits, &.{ 2, 2, 4 }, 3, .float32, s));
    var hidden_last = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hidden_last);
    try mlx.check(mlx.mlx_zeros(&hidden_last, &.{ 2, 1, 4 }, 3, .float32, s));
    var hidden_all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hidden_all);
    try mlx.check(mlx.mlx_zeros(&hidden_all, &.{ 2, 2, 4 }, 3, .float32, s));
    var published: mlx.mlx_array = .{ .ctx = null };
    defer if (published.ctx != null) {
        _ = mlx.mlx_array_free(published);
    };
    // Fault each of the three row-slice allocations: none may leak or publish `logits`.
    for (0..3) |fail_idx| {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_idx });
        try std.testing.expectError(
            error.OutOfMemory,
            sliceAndPublishMergedVerify(failing.allocator(), s, 2, logits, hidden_last, hidden_all, &published),
        );
        try std.testing.expect(published.ctx == null);
    }
    const out = try sliceAndPublishMergedVerify(std.testing.allocator, s, 2, logits, hidden_last, hidden_all, &published);
    defer {
        for (out.l_rows) |a| _ = mlx.mlx_array_free(a);
        for (out.last_rows) |a| _ = mlx.mlx_array_free(a);
        for (out.all_rows) |a| _ = mlx.mlx_array_free(a);
        std.testing.allocator.free(out.l_rows);
        std.testing.allocator.free(out.last_rows);
        std.testing.allocator.free(out.all_rows);
    }
    try std.testing.expect(published.ctx != null);
}
