//! Lazy (graph-building) sampling, batched rows, and the per-draw seed key.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const keyed_sample = @import("keyed_sample.zig");
const gumbel_reject = @import("gumbel_reject.zig");
const log = @import("../../../sdk/util/log.zig");
const scheduler_mod = @import("../../../host/gpu_thread/scheduler.zig");
const testing = std.testing;
const SamplingParams = @import("params.zig").SamplingParams;
const applyMinP = @import("filters.zig").applyMinP;
const applySuppressMask = @import("params.zig").applySuppressMask;
const buildSuppressMask = @import("params.zig").buildSuppressMask;
const evalLazyToken = @import("params.zig").evalLazyToken;
const filterTopKTopP = @import("filters.zig").filterTopKTopP;
const pldOneHotRow = @import("spec_sampling.zig").pldOneHotRow;
const sampleFromProbs = @import("spec_sampling.zig").sampleFromProbs;
var unseeded_draw_ctr = std.atomic.Value(u64).init(1);

fn nextUnseededKeys() [2]u32 {
    const io = std.Io.Threaded.global_single_threaded.io();
    const ns: u64 = @truncate(@as(u96, @bitCast(std.Io.Timestamp.now(io, .real).toNanoseconds())));
    const ctr = unseeded_draw_ctr.fetchAdd(1, .monotonic);
    var z = (ns ^ (ctr *% 0x9E3779B97F4A7C15)) +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return .{ @truncate(z), @truncate(z >> 32) };
}
const sampleResidual = @import("spec_sampling.zig").sampleResidual;


/// Lazy categorical sample from an already-filtered probability row
/// ([1, vocab]): log(probs) puts masked tokens at -inf, categorical draws
/// within the kept set — the same distribution as sampling the filtered
/// logits directly, but the caller keeps `probs` as the proposal density q.
pub fn sampleFromProbsLazy(probs: mlx.mlx_array, sampling: SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    var logp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logp);
    try mlx.check(mlx.mlx_log(&logp, probs, s));
    var sampled = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sampled);
    const key = seedKey(sampling);
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_categorical(&sampled, logp, -1, key, s));
    return sampled;
}

pub fn sampleTokenLazy(logits_in: mlx.mlx_array, sampling: SamplingParams, s: mlx.mlx_stream) mlx.mlx_array {
    // Reserved-token suppression first, so every path below (greedy fast
    // path included — the collapse drew `<|fim_hole|>` at temp 0) sees the
    // masked row. Lazy like everything else here. The handle starts null-ctx
    // and is only materialized when a mask exists — the fast path below
    // exists to save ONE FFI call per decode step, so the no-mask case (every
    // non-suppressing model) must not spend two on an empty array.
    var suppressed: mlx.mlx_array = .{ .ctx = null };
    defer if (suppressed.ctx != null) {
        _ = mlx.mlx_array_free(suppressed);
    };
    const logits = if (sampling.suppress_mask) |m| blk: {
        suppressed = mlx.mlx_array_new();
        applySuppressMask(&suppressed, logits_in, m, s) catch break :blk logits_in;
        break :blk suppressed;
    } else logits_in;

    const shape = mlx.getShape(logits);
    const seq_len = shape[1];

    // Preserve the [1,1] lazy id shape on the one-token greedy path.
    if (seq_len == 1 and sampling.temperature < 0.01) {
        if (@import("../../../sdk/spec/mtp/mtp.zig").greedyTop1(s, logits) catch null) |ids| return ids;
        var result = mlx.mlx_array_new();
        _ = mlx.mlx_argmax_axis(&result, logits, -1, false, s);
        return result;
    }

    // Extract last position: [1, seq_len, vocab] -> [1, vocab]
    // `current` is the single owned intermediate — freed before each reassignment.
    var current = mlx.mlx_array_new();

    if (seq_len == 1) {
        const sq_shape = [_]c_int{ 1, shape[2] };
        _ = mlx.mlx_reshape(&current, logits, &sq_shape, 2, s);
    } else {
        const start = [_]c_int{ 0, seq_len - 1, 0 };
        const stop = [_]c_int{ 1, seq_len, shape[2] };
        const strides = [_]c_int{ 1, 1, 1 };
        var sliced = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sliced);
        _ = mlx.mlx_slice(&sliced, logits, &start, 3, &stop, 3, &strides, 3, s);

        const sq_shape = [_]c_int{ 1, shape[2] };
        _ = mlx.mlx_reshape(&current, sliced, &sq_shape, 2, s);
    }

    // Greedy: argmax (no temperature)
    if (sampling.temperature < 0.01) {
        var result = mlx.mlx_array_new();
        _ = mlx.mlx_argmax_axis(&result, current, -1, false, s);
        _ = mlx.mlx_array_free(current);
        return result;
    }

    if (sampling.keyed and sampling.seed != null and mlx.streamIsGpu(s) and !mlx.virtualGpu()) {
        defer _ = mlx.mlx_array_free(current);
        const p: keyed_sample.Params = .{ .seed = sampling.seed.?, .temperature = sampling.temperature, .top_p = sampling.top_p, .top_k = sampling.top_k, .min_p = sampling.min_p orelse 0 };
        const pos = [_]u32{@intCast(sampling.position_base + sampling.draw)};
        return keyed_sample.sample(current, p, &pos, s) catch mlx.mlx_array_new();
    }
    if (sampling.seed == null and mlx.streamIsGpu(s) and !mlx.virtualGpu()) {
        // Unseeded 1-row draw: single-kernel GPU Gumbel-Max replaces multi-op divide/filter/categorical.
        const k = nextUnseededKeys();
        if (gumbel_reject.sample1Row(current, sampling, k[0], k[1], s)) |tok| {
            _ = mlx.mlx_array_free(current);
            return tok;
        } else |err| log.warn("[sampling] GPU Gumbel-Max draw failed ({s}); this draw takes the multi-op path\n", .{@errorName(err)});
    }

    // Scale by 1/temperature
    if (sampling.temperature != 1.0) {
        const temp_arr = mlx.mlx_array_new_float(sampling.temperature);
        defer _ = mlx.mlx_array_free(temp_arr);
        var next = mlx.mlx_array_new();
        _ = mlx.mlx_divide(&next, current, temp_arr, s);
        _ = mlx.mlx_array_free(current);
        current = next;
    }

    // Apply top-k and top-p in one pass (lazy)
    if (sampling.top_k > 0 or sampling.top_p < 1.0) {
        var next = mlx.mlx_array_new();
        filterTopKTopP(&next, current, sampling.top_p, sampling.top_k, s) catch {};
        _ = mlx.mlx_array_free(current);
        current = next;
    }
    if ((sampling.min_p orelse 0) > 0) {
        var next = mlx.mlx_array_new();
        if (applyMinP(&next, current, sampling.min_p.?, s)) |_| {
            _ = mlx.mlx_array_free(current);
            current = next;
        } else |err| {
            _ = mlx.mlx_array_free(next);
            log.warn("[sampling] min_p failed ({s}); this draw skips min_p\n", .{@errorName(err)});
        }
    }

    // Sample from categorical distribution (lazy — no eval!)
    var sampled = mlx.mlx_array_new();
    const key = seedKey(sampling);
    defer _ = mlx.mlx_array_free(key);
    _ = mlx.mlx_random_categorical(&sampled, current, -1, key, s);
    _ = mlx.mlx_array_free(current);

    return sampled; // Shape [1], lazy
}

/// Lazy sample that switches temperature on the GPU if `pending_token == trigger_id`,
/// keeping the pipelined serial step stall-free across thinking-phase boundaries.
pub fn sampleTokenLazySplit(
    logits_in: mlx.mlx_array,
    cur_sampling: SamplingParams,
    alt_temp: f32,
    pending_token: mlx.mlx_array,
    trigger_id: u32,
    s: mlx.mlx_stream,
) mlx.mlx_array {
    var alt_sampling = cur_sampling;
    alt_sampling.temperature = alt_temp;
    const cur_raw = sampleTokenLazy(logits_in, cur_sampling, s);
    defer _ = mlx.mlx_array_free(cur_raw);
    const alt_raw = sampleTokenLazy(logits_in, alt_sampling, s);
    defer _ = mlx.mlx_array_free(alt_raw);

    const one = [_]c_int{1};
    var cur_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cur_1d);
    _ = mlx.mlx_reshape(&cur_1d, cur_raw, &one, 1, s);
    var cur_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cur_u32);
    _ = mlx.mlx_astype(&cur_u32, cur_1d, .uint32, s);

    var alt_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(alt_1d);
    _ = mlx.mlx_reshape(&alt_1d, alt_raw, &one, 1, s);
    var alt_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(alt_u32);
    _ = mlx.mlx_astype(&alt_u32, alt_1d, .uint32, s);

    var pend_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pend_1d);
    _ = mlx.mlx_reshape(&pend_1d, pending_token, &one, 1, s);
    var pend_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pend_u32);
    _ = mlx.mlx_astype(&pend_u32, pend_1d, .uint32, s);

    const trig_val: u32 = trigger_id;
    const trig_arr = mlx.mlx_array_new_data(&trig_val, &one, 1, .uint32);
    defer _ = mlx.mlx_array_free(trig_arr);

    var is_flip = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(is_flip);
    _ = mlx.mlx_equal(&is_flip, pend_u32, trig_arr, s);

    var out = mlx.mlx_array_new();
    _ = mlx.mlx_where(&out, is_flip, alt_u32, cur_u32, s);
    return out;
}

pub var sample_rows_evals: u64 = 0;

/// One sampling eval for every row of a batched tick. Homogeneous unseeded rows
/// draw over one stacked `[N, V]` graph (one argmax or one categorical draw);
/// a seed, mixed filters or a lone row take the per-row arm, whose parts are
/// reshaped to `[1]` before the concat because a greedy draw is `[1, 1]` and a
/// categorical draw is `[1]`. Every row advances its `draw` before the eval, so
/// a failed eval never replays a key.
pub fn sampleRows(out: []i32, row_logits: []const mlx.mlx_array, params: []SamplingParams, s: mlx.mlx_stream) !void {
    std.debug.assert(out.len == row_logits.len and out.len == params.len);
    const n = row_logits.len;
    if (n == 0) return;
    const lazy = try sampleRowsLazy(row_logits, params, s);
    defer _ = mlx.mlx_array_free(lazy);
    for (params) |*p| p.draw +%= 1;
    sample_rows_evals += 1;
    try mlx.check(mlx.mlx_array_eval(lazy));
    if (n == 1) {
        try mlx.check(mlx.mlx_array_item_int32(&out[0], lazy));
        return;
    }
    const data = mlx.mlx_array_data_uint32(lazy) orelse return error.MlxError;
    for (out, data[0..n]) |*dst, v| dst.* = @intCast(v);
}

/// Rows may share one stacked graph only when every filter matches; a seed
/// always takes the per-row arm so its key stays per row.
pub fn sampleRowsHomogeneous(params: []const SamplingParams) bool {
    const p0 = params[0];
    for (params[1..]) |p| {
        if (p.temperature != p0.temperature or p.top_k != p0.top_k or p.top_p != p0.top_p or (p.min_p orelse 0) != (p0.min_p orelse 0)) return false;
        const m0 = p0.suppress_mask;
        const m1 = p.suppress_mask;
        if (m0 == null and m1 == null) continue;
        if (m0 == null or m1 == null) return false;
        if (m0.?.ctx != m1.?.ctx) return false;
    }
    return true;
}

/// A penalized row arrives float32 beside a model-dtype row; one stacked graph would need a cast that moves the
/// plain row off its solo bits, so mixed dtypes take the per-row arm, whose concat joins ids, not logits.
fn sampleRowsSameDtype(row_logits: []const mlx.mlx_array) bool {
    const d0 = mlx.mlx_array_dtype(row_logits[0]);
    for (row_logits[1..]) |r| {
        if (mlx.mlx_array_dtype(r) != d0) return false;
    }
    return true;
}

fn sampleRowsAllGreedy(params: []const SamplingParams) bool {
    for (params) |p| {
        if (p.temperature >= 0.01) return false;
    }
    return true;
}

fn concatLogitRows(rows: []const mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    if (rows.len == 1) {
        var out = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&out, rows[0]));
        return out;
    }
    const vec = mlx.mlx_vector_array_new_data(rows.ptr, rows.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, s));
    return out;
}

fn logitsAsNV(logits: mlx.mlx_array, n: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(logits);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (sh.len == 2) {
        try mlx.check(mlx.mlx_array_set(&out, logits));
        return out;
    }
    if (sh.len != 3 or sh[0] != n) return error.BadShape;
    if (sh[1] == 1) {
        const sq = [_]c_int{ n, sh[2] };
        try mlx.check(mlx.mlx_reshape(&out, logits, &sq, 2, s));
        return out;
    }
    const start = [_]c_int{ 0, sh[1] - 1, 0 };
    const stop = [_]c_int{ n, sh[1], sh[2] };
    const strides = [_]c_int{ 1, 1, 1 };
    var sliced = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sliced);
    try mlx.check(mlx.mlx_slice(&sliced, logits, &start, 3, &stop, 3, &strides, 3, s));
    const sq = [_]c_int{ n, sh[2] };
    try mlx.check(mlx.mlx_reshape(&out, sliced, &sq, 2, s));
    return out;
}

fn sampleRowsLazyConcat(row_logits: []const mlx.mlx_array, params: []const SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    var parts: [scheduler_mod.MAX_BATCH_GROUP]mlx.mlx_array = undefined;
    const n = row_logits.len;
    if (n > parts.len) return error.BatchTooWide;
    var n_parts: usize = 0;
    // One release on every exit: the concat output holds its own references.
    defer {
        for (parts[0..n_parts]) |a| _ = mlx.mlx_array_free(a);
    }
    const one = [_]c_int{1};
    for (row_logits, params) |logits, p| {
        const raw = sampleTokenLazy(logits, p, s);
        defer _ = mlx.mlx_array_free(raw);
        parts[n_parts] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&parts[n_parts], raw, &one, 1, s));
        n_parts += 1;
    }
    return concatLogitRows(parts[0..n_parts], s);
}

pub fn sampleRowsAnySeed(params: []const SamplingParams) bool {
    for (params) |p| {
        if (p.seed != null) return true;
    }
    return false;
}

fn sampleRowsLazy(row_logits: []const mlx.mlx_array, params: []const SamplingParams, s: mlx.mlx_stream) !mlx.mlx_array {
    const n: c_int = @intCast(row_logits.len);
    const all_greedy = sampleRowsAllGreedy(params);
    if (row_logits.len == 1 or !sampleRowsHomogeneous(params) or !sampleRowsSameDtype(row_logits) or (sampleRowsAnySeed(params) and !all_greedy)) {
        return sampleRowsLazyConcat(row_logits, params, s);
    }
    const stacked = try concatLogitRows(row_logits, s);
    defer _ = mlx.mlx_array_free(stacked);
    var current = try logitsAsNV(stacked, n, s);
    var owned = true;
    errdefer if (owned) {
        _ = mlx.mlx_array_free(current);
    };
    const p0 = params[0];

    var suppressed: mlx.mlx_array = .{ .ctx = null };
    defer if (suppressed.ctx != null) {
        _ = mlx.mlx_array_free(suppressed);
    };
    if (p0.suppress_mask) |m| {
        suppressed = mlx.mlx_array_new();
        applySuppressMask(&suppressed, current, m, s) catch {
            _ = mlx.mlx_array_free(suppressed);
            suppressed = .{ .ctx = null };
        };
        if (suppressed.ctx != null) {
            _ = mlx.mlx_array_free(current);
            current = suppressed;
            suppressed = .{ .ctx = null };
        }
    }

    if (sampleRowsAllGreedy(params)) {
        var result = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(result);
        try mlx.check(mlx.mlx_argmax_axis(&result, current, -1, false, s));
        _ = mlx.mlx_array_free(current);
        owned = false;
        return result;
    }

    if (p0.temperature != 1.0) {
        const temp_arr = mlx.mlx_array_new_float(p0.temperature);
        defer _ = mlx.mlx_array_free(temp_arr);
        var next = mlx.mlx_array_new();
        mlx.check(mlx.mlx_divide(&next, current, temp_arr, s)) catch |err| {
            _ = mlx.mlx_array_free(next);
            return err;
        };
        _ = mlx.mlx_array_free(current);
        current = next;
    }
    var columns = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(columns);
    if (p0.top_k > 0 or p0.top_p < 1.0) {
        var next = mlx.mlx_array_new();
        @import("filters.zig").filterDrawRows(&next, &columns, current, p0.top_p, p0.top_k, s) catch {
            _ = mlx.mlx_array_free(next);
            next = current;
            current = mlx.mlx_array_new();
        };
        if (current.ctx != null) _ = mlx.mlx_array_free(current);
        current = next;
    }
    if ((p0.min_p orelse 0) > 0) {
        var next = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(next);
        try applyMinP(&next, current, p0.min_p.?, s);
        _ = mlx.mlx_array_free(current);
        current = next;
    }

    const key = seedKey(p0);
    defer _ = mlx.mlx_array_free(key);
    var sampled = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sampled);
    try mlx.check(mlx.mlx_random_categorical(&sampled, current, -1, key, s));
    // Seeded rows take the per-row arm above and retain the full-vocabulary noise layout.
    if (columns.ctx != null) {
        var g = @import("../../../mlx/ops.zig").Graph.init(std.heap.page_allocator, s);
        defer g.deinit();
        const selected = try g.takeAlong(columns, try g.expandDims(sampled, -1), -1);
        try mlx.check(mlx.mlx_array_set(&sampled, try g.astype(try g.reshape(selected, &.{n}), .uint32)));
    }
    _ = mlx.mlx_array_free(current);
    owned = false;
    return sampled;
}

/// PRNG key for one draw: `seed` mixed with the draw index, so a seeded
/// request replays byte-for-byte and consecutive draws never share a key.
/// Null-ctx (MLX global RNG) when the request set no seed.
/// `logits + Gumbel(key)` over the vocab row `[1, V]`, in f32.
pub fn seedKey(sampling: SamplingParams) mlx.mlx_array {
    const seed = sampling.seed orelse return mlx.mlx_array_new();
    var key = mlx.mlx_array_new();
    _ = mlx.mlx_random_key(&key, seed +% sampling.draw *% 0x9E3779B97F4A7C15);
    return key;
}

// ── tests ──


test "seeded lazy sampling replays the same draws and advances per draw" {
    const s = mlx.gpuStream();
    const data = [_]f32{ 0.0, 0.0 };
    const shape = [_]c_int{ 1, 1, 2 };
    const logits = mlx.mlx_array_new_data(&data, &shape, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);

    var runs: [2][24]i32 = undefined;
    for (&runs) |*run| {
        var params = SamplingParams{ .temperature = 1.0, .seed = 42 };
        for (run) |*out| {
            const lazy = sampleTokenLazy(logits, params, s);
            defer _ = mlx.mlx_array_free(lazy);
            try mlx.check(mlx.mlx_array_eval(lazy));
            try mlx.check(mlx.mlx_array_item_int32(out, lazy));
            params.draw +%= 1;
        }
    }
    try testing.expectEqualSlices(i32, &runs[0], &runs[1]);
    // The same key every draw replays ONE coin flip 24 times (p = 2^-23).
    var all_same = true;
    for (runs[0][1..]) |v| all_same = all_same and v == runs[0][0];
    try testing.expect(!all_same);
}

test "batched greedy ids equal two solo ids and one sampling eval" {
    const s = mlx.gpuStream();
    const data = [_]f32{
        0.1, 5.0, 0.2, 0.3,
        0.4, 0.5, 0.6, 9.0,
    };
    const row_shape = [_]c_int{ 1, 1, 4 };
    const r0 = mlx.mlx_array_new_data(&data[0], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r0);
    const r1 = mlx.mlx_array_new_data(&data[4], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r1);

    const greedy = SamplingParams{ .temperature = 0.0 };
    const solo0 = try evalLazyToken(sampleTokenLazy(r0, greedy, s));
    const solo1 = try evalLazyToken(sampleTokenLazy(r1, greedy, s));

    sample_rows_evals = 0;
    var ids: [2]i32 = undefined;
    var params = [_]SamplingParams{ greedy, greedy };
    const rows = [_]mlx.mlx_array{ r0, r1 };
    try sampleRows(&ids, &rows, &params, s);
    try testing.expectEqual(@as(u64, 1), sample_rows_evals);
    try testing.expectEqual(@as(i32, @intCast(solo0)), ids[0]);
    try testing.expectEqual(@as(i32, @intCast(solo1)), ids[1]);
}

test "batched mixed greedy and sampled rows produce two ids" {
    const s = mlx.gpuStream();
    const data = [_]f32{
        0.1, 5.0, 0.2, 0.3,
        0.4, 0.5, 0.6, 9.0,
    };
    const row_shape = [_]c_int{ 1, 1, 4 };
    const r0 = mlx.mlx_array_new_data(&data[0], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r0);
    const r1 = mlx.mlx_array_new_data(&data[4], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r1);

    const greedy = SamplingParams{ .temperature = 0.0 };
    const sampled = SamplingParams{ .temperature = 0.7 };
    const solo_g = try evalLazyToken(sampleTokenLazy(r0, greedy, s));

    sample_rows_evals = 0;
    var ids: [2]i32 = undefined;
    var params = [_]SamplingParams{ greedy, sampled };
    const rows = [_]mlx.mlx_array{ r0, r1 };
    try sampleRows(&ids, &rows, &params, s);
    try testing.expectEqual(@as(u64, 1), sample_rows_evals);
    try testing.expectEqual(@as(i32, @intCast(solo_g)), ids[0]);
    try testing.expect(ids[1] >= 0 and ids[1] < 4);
}

test "batched stacked seedless top_k top_p rows equal solo draws" {
    const s = mlx.gpuStream();
    const data = [_]f32{
        0.1, 5.0, 0.2, 0.3,
        0.4, 0.5, 0.6, 9.0,
    };
    const row_shape = [_]c_int{ 1, 1, 4 };
    const r0 = mlx.mlx_array_new_data(&data[0], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r0);
    const r1 = mlx.mlx_array_new_data(&data[4], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r1);

    const p = SamplingParams{ .temperature = 0.7, .top_k = 1, .top_p = 0.9 };
    const solo0 = try evalLazyToken(sampleTokenLazy(r0, p, s));
    const solo1 = try evalLazyToken(sampleTokenLazy(r1, p, s));

    sample_rows_evals = 0;
    var ids: [2]i32 = undefined;
    var params = [_]SamplingParams{ p, p };
    const rows = [_]mlx.mlx_array{ r0, r1 };
    try sampleRows(&ids, &rows, &params, s);
    try testing.expectEqual(@as(u64, 1), sample_rows_evals);
    try testing.expectEqual(@as(i32, @intCast(solo0)), ids[0]);
    try testing.expectEqual(@as(i32, @intCast(solo1)), ids[1]);
}

test "batched stacked seedless rows honour a suppress mask" {
    const s = mlx.gpuStream();
    const mask = try buildSuppressMask(&[_]u32{1}, 0, 4, s);
    defer _ = mlx.mlx_array_free(mask);
    const data = [_]f32{
        0.1, 5.0, 0.2, 0.3,
        0.4, 9.0, 0.5, 0.6,
    };
    const row_shape = [_]c_int{ 1, 1, 4 };
    const r0 = mlx.mlx_array_new_data(&data[0], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r0);
    const r1 = mlx.mlx_array_new_data(&data[4], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r1);

    const p = SamplingParams{ .temperature = 0.7, .top_k = 1, .top_p = 0.9, .suppress_mask = mask };
    const solo0 = try evalLazyToken(sampleTokenLazy(r0, p, s));
    const solo1 = try evalLazyToken(sampleTokenLazy(r1, p, s));

    sample_rows_evals = 0;
    var ids: [2]i32 = undefined;
    var params = [_]SamplingParams{ p, p };
    const rows = [_]mlx.mlx_array{ r0, r1 };
    try sampleRows(&ids, &rows, &params, s);
    try testing.expectEqual(@as(u64, 1), sample_rows_evals);
    try testing.expectEqual(@as(i32, @intCast(solo0)), ids[0]);
    try testing.expectEqual(@as(i32, @intCast(solo1)), ids[1]);
    try testing.expect(ids[0] != 1);
    try testing.expect(ids[1] != 1);
}

test "batched stacked draws map each filtered rank back to its own vocabulary" {
    const s = mlx.gpuStream();
    const mask = try buildSuppressMask(&.{511}, 0, 512, s);
    defer _ = mlx.mlx_array_free(mask);
    var rows: [8]mlx.mlx_array = undefined;
    var expected: [8]i32 = undefined;
    for (&rows, &expected, 0..) |*row, *id, i| {
        var logits: [512]f32 = @splat(0);
        const best = 510 - 53 * i;
        logits[best] = 1;
        logits[511] = 2;
        id.* = @intCast(best);
        row.* = mlx.mlx_array_new_data(&logits, &.{ 1, 1, 512 }, 3, .float32);
    }
    defer for (rows) |row| {
        _ = mlx.mlx_array_free(row);
    };
    for ([_]f32{ 0.95, 1 }) |p| {
        var params: [8]SamplingParams = @splat(.{ .temperature = 0.7, .top_k = 20, .top_p = p, .min_p = 0.8, .suppress_mask = mask });
        var ids: [8]i32 = undefined;
        sample_rows_evals = 0;
        try sampleRows(&ids, &rows, &params, s);
        try testing.expectEqualSlices(i32, &expected, &ids);
        try testing.expectEqual(1, sample_rows_evals);
        for (params) |row| try testing.expectEqual(1, row.draw);
    }
}

test "batched seeded draws keep per-row keys" {
    const s = mlx.gpuStream();
    const data = [_]f32{
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
    };
    const row_shape = [_]c_int{ 1, 1, 4 };
    const r0 = mlx.mlx_array_new_data(&data[0], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r0);
    const r1 = mlx.mlx_array_new_data(&data[4], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(r1);

    const p0 = SamplingParams{ .temperature = 1.0, .seed = 7, .draw = 2 };
    const p1 = SamplingParams{ .temperature = 1.0, .seed = 99, .draw = 5 };
    const solo0 = try evalLazyToken(sampleTokenLazy(r0, p0, s));
    const solo1 = try evalLazyToken(sampleTokenLazy(r1, p1, s));

    sample_rows_evals = 0;
    var ids: [2]i32 = undefined;
    var params = [_]SamplingParams{ p0, p1 };
    const rows = [_]mlx.mlx_array{ r0, r1 };
    try sampleRows(&ids, &rows, &params, s);
    try testing.expectEqual(@as(u64, 1), sample_rows_evals);
    try testing.expectEqual(@as(i32, @intCast(solo0)), ids[0]);
    try testing.expectEqual(@as(i32, @intCast(solo1)), ids[1]);
    try testing.expectEqual(p0.draw +% 1, params[0].draw);
    try testing.expectEqual(p1.draw +% 1, params[1].draw);
}

test "a seeded correction draw replays: same seed and position, same token; positions differ" {
    // Bar: the bonus/residual draw of a verify round is keyed like every other draw.
    const s = mlx.gpuStream();
    const v: c_int = 64;
    var vals: [64]f32 = undefined;
    var sum: f32 = 0;
    for (&vals, 0..) |*x, i| {
        x.* = 1.0 / @as(f32, @floatFromInt(i + 1));
        sum += x.*;
    }
    for (&vals) |*x| x.* /= sum;
    const shape = [_]c_int{ 1, v };
    const probs = mlx.mlx_array_new_data(&vals, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(probs);
    const onehot = try pldOneHotRow(0, v, s);
    defer _ = mlx.mlx_array_free(onehot);

    var distinct = false;
    var prev: ?u32 = null;
    for (0..16) |d| {
        const sp: SamplingParams = .{ .seed = 11, .draw = d };
        const a = try sampleFromProbs(probs, sp, s);
        try testing.expectEqual(a, try sampleFromProbs(probs, sp, s));
        try testing.expectEqual(try sampleResidual(probs, onehot, sp, s), try sampleResidual(probs, onehot, sp, s));
        try testing.expect(try sampleResidual(probs, onehot, sp, s) != 0); // the rejected draft is never redrawn
        if (prev) |q| distinct = distinct or q != a;
        prev = a;
    }
    try testing.expect(distinct);
}

test "keyed sampling draws the softmax distribution" {
    if (!mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const probs = [_]f32{ 0.1, 0.2, 0.3, 0.4 };
    var logv: [4]f32 = undefined;
    for (probs, &logv) |p, *l| l.* = @log(p);
    const logits = mlx.mlx_array_new_data(&logv, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);
    var counts: [4]u32 = @splat(0);
    const n: u32 = 4000;
    for (0..n) |d| {
        const tok = sampleTokenLazy(logits, .{ .temperature = 1.0, .seed = 11, .draw = d, .keyed = true }, s);
        defer _ = mlx.mlx_array_free(tok);
        try mlx.check(mlx.mlx_array_eval(tok));
        var v: i32 = 0;
        try mlx.check(mlx.mlx_array_item_int32(&v, tok));
        counts[@intCast(v)] += 1;
    }
    for (probs, counts) |p, c| try testing.expect(@abs(@as(f32, @floatFromInt(c)) / @as(f32, @floatFromInt(n)) - p) < 0.03);
}

test "sampleTokenLazySplit: selects answer temperature on the GPU when pending_token closes thinking" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const CLOSE: u32 = 11;
    // Token 0 leads slightly so greedy always picks 0, while T=2.0 spreads across all 32 tokens.
    var logv: [32]f32 = @splat(1.9);
    logv[0] = 2.0;
    const logits = mlx.mlx_array_new_data(&logv, &[_]c_int{ 1, 1, 32 }, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);

    const think_tok: u32 = 5;
    const pend_think = mlx.mlx_array_new_data(&think_tok, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(pend_think);
    const pend_close = mlx.mlx_array_new_data(&CLOSE, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(pend_close);

    // Thinking T=2.0 -> Answer T=0.0 (greedy): inside think draws non-zero; right after </think> always picks 0.
    var non_zero_think: u32 = 0;
    for (0..64) |d| {
        const sp: SamplingParams = .{ .temperature = 2.0, .seed = 7, .draw = d };
        const tok_think = sampleTokenLazySplit(logits, sp, 0.0, pend_think, CLOSE, s);
        defer _ = mlx.mlx_array_free(tok_think);
        try mlx.check(mlx.mlx_array_eval(tok_think));
        var vt: i32 = -1;
        try mlx.check(mlx.mlx_array_item_int32(&vt, tok_think));
        if (vt != 0) non_zero_think += 1;

        const tok_ans = sampleTokenLazySplit(logits, sp, 0.0, pend_close, CLOSE, s);
        defer _ = mlx.mlx_array_free(tok_ans);
        try mlx.check(mlx.mlx_array_eval(tok_ans));
        var va: i32 = -1;
        try mlx.check(mlx.mlx_array_item_int32(&va, tok_ans));
        try testing.expectEqual(@as(i32, 0), va);
    }
    try testing.expect(non_zero_think > 20);

    // Reverse: Thinking T=0.0 (greedy) -> Answer T=2.0: inside think always picks 0; right after </think> draws non-zero.
    var non_zero_ans: u32 = 0;
    for (0..64) |d| {
        const sp: SamplingParams = .{ .temperature = 0.0, .seed = 19, .draw = d };
        const tok_think = sampleTokenLazySplit(logits, sp, 2.0, pend_think, CLOSE, s);
        defer _ = mlx.mlx_array_free(tok_think);
        try mlx.check(mlx.mlx_array_eval(tok_think));
        var vt: i32 = -1;
        try mlx.check(mlx.mlx_array_item_int32(&vt, tok_think));
        try testing.expectEqual(@as(i32, 0), vt);

        const tok_ans = sampleTokenLazySplit(logits, sp, 2.0, pend_close, CLOSE, s);
        defer _ = mlx.mlx_array_free(tok_ans);
        try mlx.check(mlx.mlx_array_eval(tok_ans));
        var va: i32 = -1;
        try mlx.check(mlx.mlx_array_item_int32(&va, tok_ans));
        if (va != 0) non_zero_ans += 1;
    }
    try testing.expect(non_zero_ans > 20);
}

test "sampleRows: seeded greedy rows match unseeded greedy argmax" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var l0 = [_]f32{ 0.1, 0.9, 0.2, 0.3 };
    var l1 = [_]f32{ 0.4, 0.2, 0.8, 0.1 };
    var l2 = [_]f32{ 0.0, 0.1, 0.2, 0.95 };
    const a0 = mlx.mlx_array_new_data(&l0, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(a0);
    const a1 = mlx.mlx_array_new_data(&l1, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(a1);
    const a2 = mlx.mlx_array_new_data(&l2, &[_]c_int{ 1, 1, 4 }, 3, .float32);
    defer _ = mlx.mlx_array_free(a2);
    const rows = [_]mlx.mlx_array{ a0, a1, a2 };

    var seeded = [_]SamplingParams{
        .{ .temperature = 0.0, .seed = 101 },
        .{ .temperature = 0.0, .seed = 102 },
        .{ .temperature = 0.0, .seed = 103 },
    };
    var unseeded = [_]SamplingParams{
        .{ .temperature = 0.0 },
        .{ .temperature = 0.0 },
        .{ .temperature = 0.0 },
    };
    var out_seeded: [3]i32 = undefined;
    var out_unseeded: [3]i32 = undefined;
    try sampleRows(&out_seeded, &rows, &seeded, s);
    try sampleRows(&out_unseeded, &rows, &unseeded, s);
    try testing.expectEqualSlices(i32, &.{ 1, 2, 3 }, &out_seeded);
    try testing.expectEqualSlices(i32, &out_unseeded, &out_seeded);
}

test "sampleRows: a penalized float32 row beside a bf16 row draws each row's solo token" {
    // The batched decode tick hands sampleRows a penalized row (float32 once presence/frequency apply) beside a
    // plain model-dtype row. Each must draw what its solo draw does, in one sampling eval.
    const applyPenaltiesCounted = @import("filters.zig").applyPenaltiesCounted;
    const PenaltyCounts = @import("filters.zig").PenaltyCounts;
    const s = mlx.gpuStream();
    // Row 0's argmax (id 1) loses to id 2 once id 1 is seen under presence_penalty 1.0.
    const data = [_]f32{
        0.125, 5.0, 4.5, 0.25,
        0.5,   0.5, 0.5, 9.0,
    };
    const row_shape = [_]c_int{ 1, 1, 4 };
    const f0 = mlx.mlx_array_new_data(&data[0], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(f0);
    const f1 = mlx.mlx_array_new_data(&data[4], &row_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(f1);
    var r0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r0);
    try mlx.check(mlx.mlx_astype(&r0, f0, .bfloat16, s));
    var r1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r1);
    try mlx.check(mlx.mlx_astype(&r1, f1, .bfloat16, s));

    const greedy = SamplingParams{ .temperature = 0.0 };
    for ([_]SamplingParams{
        .{ .temperature = 0.0, .presence_penalty = 1.0 },
        .{ .temperature = 0.0, .frequency_penalty = 1.0 },
    }) |pen_params| {
        var pc: PenaltyCounts = .{};
        defer pc.deinit();
        const seen = [_]u32{1};
        var pen = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pen);
        try applyPenaltiesCounted(&pen, r0, &seen, pen_params, &pc, s);
        try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(pen));
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(r1));

        const solo0 = try evalLazyToken(sampleTokenLazy(pen, pen_params, s));
        const solo1 = try evalLazyToken(sampleTokenLazy(r1, greedy, s));
        try testing.expectEqual(@as(u32, 2), solo0);
        try testing.expectEqual(@as(u32, 3), solo1);

        // Same filters, so only the dtype keeps these rows off the stacked graph.
        try testing.expect(sampleRowsHomogeneous(&[_]SamplingParams{ pen_params, greedy }));
        try testing.expect(!sampleRowsSameDtype(&[_]mlx.mlx_array{ pen, r1 }));

        sample_rows_evals = 0;
        var ids: [2]i32 = undefined;
        var params = [_]SamplingParams{ pen_params, greedy };
        const rows = [_]mlx.mlx_array{ pen, r1 };
        try sampleRows(&ids, &rows, &params, s);
        try testing.expectEqual(@as(u64, 1), sample_rows_evals);
        try testing.expectEqual(@as(i32, @intCast(solo0)), ids[0]);
        try testing.expectEqual(@as(i32, @intCast(solo1)), ids[1]);

        // Penalized row second: the order of the rows does not matter.
        var ids_rev: [2]i32 = undefined;
        var params_rev = [_]SamplingParams{ greedy, pen_params };
        const rows_rev = [_]mlx.mlx_array{ r1, pen };
        try sampleRows(&ids_rev, &rows_rev, &params_rev, s);
        try testing.expectEqual(@as(i32, @intCast(solo1)), ids_rev[0]);
        try testing.expectEqual(@as(i32, @intCast(solo0)), ids_rev[1]);
    }
}
