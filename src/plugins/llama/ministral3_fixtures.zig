//! plugins/llama/ministral3_fixtures: a served Ministral 3 (this plugin behind the driver) against mlx-lm's `mistral3`
//! model (`tests/dump_ministral3_fixtures.py`). Owns tests only.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const model_mod = @import("../../sdk/config/model.zig");
const ForwardCtx = @import("../../engines/mlx/forward_ctx.zig").ForwardCtx;
const KVCache = @import("../../engines/mlx/kv/cache.zig").KVCache;
const testing = @import("../../engines/mlx/kv/cache.zig").testing;
const Transformer = @import("../../engines/mlx/transformer.zig").Transformer;
const driver = @import("../../engines/mlx/plugin/driver.zig");
const parity = @import("../../sdk/testing/parity.zig");

const Fixture = struct {
    config: model_mod.ModelConfig,
    xfm: Transformer,
    fx: model_mod.Weights,
    ids: []const i32,
    ref: []f32,
    no_temp: []f32,
    v: usize,

    /// The pack and logits `MINISTRAL3_MODEL` / `MINISTRAL3_FIXTURE` name; SkipZigTest without them.
    fn open(f: *Fixture, s: mlx.mlx_stream) !void {
        const model_dir = std.c.getenv("MINISTRAL3_MODEL") orelse return error.SkipZigTest;
        const fixture_path = std.c.getenv("MINISTRAL3_FIXTURE") orelse return error.SkipZigTest;
        if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
        const a = testing.allocator;
        const io = std.Io.Threaded.global_single_threaded.io();
        f.config = try model_mod.parseConfig(io, a, std.mem.span(model_dir));
        errdefer f.config.deinit(a);
        f.xfm = try driver.load(io, a, &f.config, std.mem.span(model_dir), s);
        errdefer f.xfm.deinit();
        f.fx = try model_mod.loadWeightsSingleFile(a, std.mem.span(fixture_path));
        errdefer f.fx.deinit();
        const ids_arr = f.fx.get("input_ids") orelse return error.MissingFixtureTensor;
        try mlx.check(mlx.mlx_array_eval(ids_arr));
        f.ids = (mlx.mlx_array_data_int32(ids_arr) orelse return error.Unreadable)[0..mlx.mlx_array_size(ids_arr)];
        f.v = @intCast(f.config.vocab_size);
        f.ref = try parity.qwen4ReadF32(a, f.fx.get("logits_full") orelse return error.MissingFixtureTensor, s);
        errdefer a.free(f.ref);
        f.no_temp = try parity.qwen4ReadF32(a, f.fx.get("logits_no_temp") orelse return error.MissingFixtureTensor, s);
    }

    fn close(f: *Fixture) void {
        testing.allocator.free(f.no_temp);
        testing.allocator.free(f.ref);
        f.fx.deinit();
        f.xfm.deinit();
        f.config.deinit(testing.allocator);
    }

    fn row(f: *const Fixture, logits: []const f32, t: usize) []const f32 {
        return logits[t * f.v ..][0..f.v];
    }
};

fn rows(x: *Transformer, ids: []const i32) !mlx.mlx_array {
    const arr = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{ 1, @intCast(ids.len) }, 2, .int32);
    defer _ = mlx.mlx_array_free(arr);
    return x.forward(arr);
}

// ── tests ──

test "ministral3 fixture: one-shot and chunked prefill + decode vs mlx-lm's mistral3 (MINISTRAL3_MODEL, MINISTRAL3_FIXTURE)" {
    // 40 tokens across an 8-token rope window: YaRN's spectrum and four steps of the query temperature.
    // Bar: rows agree, no decided row picks another token, and beta 0's logits are farther away than beta 0.1's.
    const s = mlx.gpuStream();
    var f: Fixture = undefined;
    try f.open(s);
    defer f.close();
    const a = testing.allocator;
    const T = f.ids.len;

    const full = try rows(&f.xfm, f.ids);
    defer _ = mlx.mlx_array_free(full);
    const ours = try parity.qwen4ReadF32(a, full, s);
    defer a.free(ours);
    const want = parity.qwen4CompareRows(ours, f.ref, T, f.v);
    const without = parity.qwen4CompareRows(ours, f.no_temp, T, f.v);
    std.debug.print("[ministral3 fixture] one-shot {d} rows: min cos {d:.5} (beta 0: {d:.5}), argmax {d}/{d}\n", .{ want.rows, want.min_cos, without.min_cos, want.argmax_agree, want.rows });
    try testing.expect(want.min_cos > 0.995 and parity.decidedMisses(ours, f.ref, T, f.v) == 0);
    try testing.expect(want.min_cos > without.min_cos + 1e-3);

    try f.xfm.resetCache();
    const t_pre = T - 10;
    for ([_][2]usize{ .{ 0, 5 }, .{ 5, t_pre } }) |c| _ = mlx.mlx_array_free(try rows(&f.xfm, f.ids[c[0]..c[1]]));
    var worst: f64 = 1.0;
    var misses: usize = 0;
    for (t_pre..T) |t| {
        const out = try rows(&f.xfm, f.ids[t .. t + 1]);
        defer _ = mlx.mlx_array_free(out);
        const r = try parity.qwen4ReadF32(a, out, s);
        defer a.free(r);
        worst = @min(worst, parity.qwen4CompareRows(r, f.row(f.ref, t), 1, f.v).min_cos);
        misses += parity.decidedMisses(r, f.row(f.ref, t), 1, f.v);
    }
    std.debug.print("[ministral3 fixture] chunked prefill + {d} decode steps: min cos {d:.5}, decided misses {d}\n", .{ T - t_pre, worst, misses });
    try testing.expect(worst > 0.995 and misses == 0);
}

test "ministral3 batched decode: two slots at different positions track mlx-lm's mistral3 as serial decode does (MINISTRAL3_MODEL, MINISTRAL3_FIXTURE)" {
    const s = mlx.gpuStream();
    var f: Fixture = undefined;
    try f.open(s);
    defer f.close();
    const a = testing.allocator;
    const T = f.ids.len;

    const Slot = struct {
        cache: KVCache,
        off: usize = 0,
        ctx: ForwardCtx = undefined,
        fn init(sl: *@This(), n_layers: u32) !void {
            sl.* = .{ .cache = try KVCache.init(testing.allocator, n_layers) };
            sl.ctx = .{ .cache = &sl.cache, .moe_seq_offset = &sl.off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
        }
        fn forward(sl: *@This(), x: *Transformer, toks: []const i32) !mlx.mlx_array {
            const arr = mlx.mlx_array_new_data(toks.ptr, &[_]c_int{ 1, @intCast(toks.len) }, 2, .int32);
            defer _ = mlx.mlx_array_free(arr);
            return x.forwardWith(&sl.ctx, arr);
        }
    };
    // Slot A decodes the fixture's own tokens; slot B a shifted copy, three positions behind, so the two slots' rows
    // cross the temperature's steps on different ticks.
    const pa: usize = T / 2;
    const pb: usize = pa - 3;
    const K: usize = T - pa;
    const a_ids = f.ids[0 .. pa + K];
    const b_ids = f.ids[3 .. 3 + pb + K];
    var slots: [4]Slot = undefined; // serial A, serial B, batched A, batched B
    for (&slots) |*sl| try sl.init(f.config.num_hidden_layers);
    defer for (&slots) |*sl| sl.cache.deinit();
    for (&slots, [_][]const i32{ a_ids[0..pa], b_ids[0..pb], a_ids[0..pa], b_ids[0..pb] }) |*sl, p| _ = mlx.mlx_array_free(try sl.forward(&f.xfm, p));

    var positions = [2]u32{ @intCast(pa), @intCast(pb) };
    var cos_serial: f64 = 1.0;
    var cos_batched: f64 = 1.0;
    var misses: usize = 0;
    for (0..K) |k| {
        const ta = a_ids[pa + k];
        const tb = b_ids[pb + k];
        const la = try slots[0].forward(&f.xfm, &.{ta});
        defer _ = mlx.mlx_array_free(la);
        const lb = try slots[1].forward(&f.xfm, &.{tb});
        defer _ = mlx.mlx_array_free(lb);
        const ctxs = [_]*ForwardCtx{ &slots[2].ctx, &slots[3].ctx };
        const out = try f.xfm.forwardBatchedDecode(&.{ @intCast(ta), @intCast(tb) }, &ctxs, &positions);
        defer {
            for (out) |o| _ = mlx.mlx_array_free(o);
            a.free(out);
        }
        for (&positions) |*p| p.* += 1;
        const r = f.row(f.ref, pa + k);
        const sv = try parity.qwen4ReadF32(a, la, s);
        defer a.free(sv);
        const bv = try parity.qwen4ReadF32(a, out[0], s);
        defer a.free(bv);
        cos_serial = @min(cos_serial, parity.qwen4CompareRows(sv, r, 1, f.v).min_cos);
        cos_batched = @min(cos_batched, parity.qwen4CompareRows(bv, r, 1, f.v).min_cos);
        misses += parity.decidedMisses(bv, r, 1, f.v);
        const sb = try parity.qwen4ReadF32(a, lb, s);
        defer a.free(sb);
        const bb = try parity.qwen4ReadF32(a, out[1], s);
        defer a.free(bb);
        cos_batched = @min(cos_batched, parity.qwen4CompareRows(bb, sb, 1, f.v).min_cos);
    }
    std.debug.print("[ministral3 batched] {d} ticks: min cos vs reference, serial {d:.5} batched {d:.5}; batched decided misses {d}\n", .{ K, cos_serial, cos_batched, misses });
    try testing.expect(cos_batched > cos_serial - 0.001 and misses == 0);
}
