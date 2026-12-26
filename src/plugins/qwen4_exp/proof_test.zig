//! Parity proof for the qwen4_exp plugin: on a tiny random pack, the table's forward (prefill, decode across the QSA
//! budget, verify, a later chunk, layer and stream captures, batched rows) is bit-equal to the legacy forward the
//! engine ran (`Transformer.forwardWith` / `forwardMoeBatchedDecode`, recorded on the tapes), on the engine's slot caches and on the
//! model's own.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const model = @import("../../sdk/config/model.zig");
const sdk = @import("../../sdk/root.zig");
const engine_cache_ops = @import("../../engines/mlx/kv/cache_ops.zig");
const Trunk = @import("trunk.zig").Trunk;
const ForwardCtx = @import("../../engines/mlx/forward_ctx.zig").ForwardCtx;
const CaptureLayers = @import("../../engines/mlx/forward_ctx.zig").CaptureLayers;
const KVCache = @import("../../engines/mlx/kv/cache.zig").KVCache;
const SSMCacheEntry = @import("../../engines/mlx/ssm/entry.zig").SSMCacheEntry;
const nextSsmMemberGen = @import("../../engines/mlx/ssm/group.zig").nextSsmMemberGen;
const ssmFreeQsaState = @import("qsa/history.zig").ssmFreeQsaState;
const q4 = @import("plugin.zig");
const fixture = @import("fixture.zig");
const Oracle = @import("oracle_test.zig").Oracle;
const weights_util = @import("../../engines/mlx/load/weights.zig");
const taps = @import("../../engines/mlx/spec/dspine2/taps.zig");

const testing = std.testing;
const Array = mlx.mlx_array;

/// A slot's engine caches: what `Slot.init` allocates for a GDN trunk.
const Caches = struct {
    kv: KVCache,
    ssm: []SSMCacheEntry,
    pos: u32 = 0,
    slot: engine_cache_ops.Slot = undefined,

    fn init(layers: u32) !Caches {
        const ssm = try testing.allocator.alloc(SSMCacheEntry, layers);
        const gen = nextSsmMemberGen();
        for (ssm) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false, .member_gen = gen };
        return .{ .kv = try KVCache.init(testing.allocator, layers), .ssm = ssm };
    }

    fn deinit(c: *Caches, xfm: *Trunk) void {
        xfm.ssmGroupDrop(c.ssm);
        for (c.ssm) |*e| {
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
            ssmFreeQsaState(e);
        }
        testing.allocator.free(c.ssm);
        c.kv.deinit();
    }

    fn handle(c: *Caches) abi.Handle {
        c.slot = .{ .kv = &c.kv, .ssm = c.ssm };
        return c.slot.handle();
    }
};

/// A pack on disk, loaded twice on the GPU stream: a bare trunk module and the plugin's table.
const Twin = struct {
    tmp: testing.TmpDir,
    cfg: model.ModelConfig,
    weights: model.Weights,
    xfm: Trunk,
    parsed: abi.Parsed = .{},
    m: *anyopaque,

    fn open(files: []const sdk.fixture.File) !*Twin {
        return openWithSettings(files, "");
    }

    fn openWithSettings(files: []const sdk.fixture.File, settings: []const u8) !*Twin {
        const a = testing.allocator;
        const io = testing.io;
        const t = try a.create(Twin);
        errdefer a.destroy(t);
        t.tmp = testing.tmpDir(.{});
        errdefer t.tmp.cleanup();
        for (files) |f| try t.tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = buf[0..try t.tmp.dir.realPath(io, &buf)];
        t.cfg = try model.parseConfigLegacy(io, a, dir);
        errdefer t.cfg.deinit(a);
        t.weights = try model.loadModelWeights(io, a, dir, &t.cfg, false);
        errdefer t.weights.deinit();
        model.resolveWeightPrefix(&t.cfg, &t.weights);
        t.xfm = try Trunk.init(io, a, t.cfg, &t.weights);
        errdefer t.xfm.deinit();
        t.xfm.prepare();
        const mem: sdk.fixture.MemDir = .{ .files = files };
        const pd = mem.packDir();
        try testing.expect(q4.table.parse(&pd, .of(files[0].bytes), .{}, null, false, &t.parsed).isOk());
        var why: abi.Verdict = .{};
        t.m = q4.table.load(&.{ .model_dir = .of(dir), .dir = &pd, .parsed = &t.parsed, .settings_json = .of(settings), .stream = .{ .ctx = mlx.gpuStream().ctx } }, &why) orelse {
            std.debug.print("load: {s}\n", .{why.why.slice()});
            return error.PluginLoad;
        };
        return t;
    }

    fn close(t: *Twin) void {
        q4.table.unload(t.m);
        q4.table.free_parsed(&t.parsed);
        t.xfm.deinit();
        t.weights.deinit();
        t.cfg.deinit(testing.allocator);
        t.tmp.cleanup();
        testing.allocator.destroy(t);
    }

    /// The plugin's trunk module: the engine slots it batched are dropped from its group.
    fn inner(t: *Twin) *Trunk {
        return &@as(*q4.Model, @ptrCast(@alignCast(t.m))).trunk;
    }

    fn ids(toks: []const u32) Array {
        var buf: [32]i32 = undefined;
        for (toks, 0..) |id, k| buf[k] = @intCast(id);
        return mlx.mlx_array_new_data(&buf, &[_]c_int{ 1, @intCast(toks.len) }, 2, .int32);
    }

    /// The legacy forward's logits `[S, V]` on `c`, as the engine calls it; the stream and layer 2 when asked.
    fn legacy(t: *Twin, c: *Caches, mode: abi.Mode, toks: []const u32, stream: ?*Array, layer2: ?*Array) !Array {
        const x = ids(toks);
        defer _ = mlx.mlx_array_free(x);
        var off: usize = c.pos;
        var cap_out = [_]Array{mlx.mlx_array_new()};
        defer _ = mlx.mlx_array_free(cap_out[0]);
        var cl: CaptureLayers = .{ .ids = &.{2}, .out = &cap_out };
        var ctx: ForwardCtx = .{ .cache = &c.kv, .moe_seq_offset = &off, .ssm_entries = c.ssm, .capture_hidden = null, .capture_hidden_all = stream, .capture_layers = if (layer2 != null) &cl else null, .vision_embeddings = null, .spec_verify = mode == .verify, .capture_ssm_seq = mode == .verify };
        const l = try t.xfm.forwardWith(&ctx, x);
        defer _ = mlx.mlx_array_free(l);
        if (layer2) |dst| _ = mlx.mlx_array_set(dst, cap_out[0]);
        c.pos += @intCast(toks.len);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&o, l, &[_]c_int{ @intCast(toks.len), -1 }, 2, mlx.gpuStream()));
        return o;
    }

    /// The table's logits `[S, V]`: on the engine's caches `c`, or (null) the model's own slot 0.
    fn plugin(t: *Twin, c: ?*Caches, pos: u32, mode: abi.Mode, toks: []const u32, out: *abi.ForwardOut, capture: bool) !Array {
        const h = [_]abi.Handle{if (c) |cc| cc.handle() else null};
        const v = q4.table.forward(t.m, &.{
            .mode = mode,
            .logits = .all_rows,
            .want_hidden = capture,
            .rows = @intCast(toks.len),
            .tokens = .of(toks),
            .positions = .of(&.{pos}),
            .caches = if (c != null) .of(&h) else .{},
            .cache_ops = if (c != null) &engine_cache_ops.ops else null,
            .capture_layers = if (capture) .of(&.{2}) else .{},
        }, out);
        if (!v.isOk()) {
            std.debug.print("forward: {s}\n", .{v.why.slice()});
            return error.PluginForward;
        }
        if (c) |cc| cc.pos += @intCast(toks.len);
        return .{ .ctx = out.logits.ctx };
    }
};

const Step = struct { mode: abi.Mode, ids: []const u32, capture: bool = false };

/// Prefill below the QSA budget, decodes across it, a verify block, a later chunk past it.
const steps = [_]Step{
    .{ .mode = .prefill, .ids = &.{ 3, 17, 42, 9, 7, 25, 1 }, .capture = true },
    .{ .mode = .decode, .ids = &.{8} },
    .{ .mode = .decode, .ids = &.{55} },
    .{ .mode = .verify, .ids = &.{ 5, 61, 20 } },
    .{ .mode = .decode, .ids = &.{12} },
    .{ .mode = .prefill, .ids = &.{ 4, 33, 7, 40, 90, 101, 2, 64, 77 }, .capture = true },
    .{ .mode = .decode, .ids = &.{2} },
    .{ .mode = .verify, .ids = &.{ 6, 70 } },
};

fn expectSteps(precision: fixture.Precision, own: bool, oracle: *Oracle) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try Twin.open(try fixture.files(arena.allocator(), 5, precision));
    defer t.close();
    const layers = t.cfg.num_hidden_layers;
    var lc = try Caches.init(layers);
    defer lc.deinit(&t.xfm);
    var pc = try Caches.init(layers);
    defer pc.deinit(t.inner());
    for (steps, 0..) |st, k| {
        errdefer std.debug.print("qwen4_exp proof: step {d} ({s})\n", .{ k, @tagName(st.mode) });
        var stream = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(stream);
        var layer2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(layer2);
        const pos = lc.pos;
        const want = try t.legacy(&lc, st.mode, st.ids, if (st.capture) &stream else null, if (st.capture) &layer2 else null);
        defer _ = mlx.mlx_array_free(want);
        var captured = [_]abi.Array{.{}};
        var out: abi.ForwardOut = .{ .captured = &captured };
        const got = try t.plugin(if (own) null else &pc, pos, st.mode, st.ids, &out, st.capture);
        defer _ = mlx.mlx_array_free(got);
        try oracle.check(got, want, false);
        if (st.capture) {
            const hs: Array = .{ .ctx = out.hidden.ctx };
            defer _ = mlx.mlx_array_free(hs);
            const l2: Array = .{ .ctx = captured[0].ctx };
            defer _ = mlx.mlx_array_free(l2);
            try oracle.check(hs, stream, false);
            try oracle.check(l2, layer2, false);
        }
    }
    try oracle.close();
}

// Bar: dense Qwen4 (no PLE table, a dense MLP) loads and serves every step bit-equal to the bare trunk, finite.
test "qwen4_exp plugin: dense Qwen4 loads with no n-gram table and every step equals the bare trunk bit for bit" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    for ([_]fixture.Precision{ .bf16, .q4 }) |precision| {
        const t = try Twin.open(try fixture.filesWith(arena.allocator(), 7, precision, .{ .dense = true }));
        defer t.close();
        try testing.expect(t.inner().qwen4.?.table == null and t.cfg.ple_layer_idx == -1);
        for (t.inner().moe_layers) |*lw| try testing.expect(lw.mlp == .dense and lw.ple == null);
        var lc = try Caches.init(t.cfg.num_hidden_layers);
        defer lc.deinit(&t.xfm);
        var pc = try Caches.init(t.cfg.num_hidden_layers);
        defer pc.deinit(t.inner());
        for (steps) |st| {
            const pos = lc.pos;
            const want = try t.legacy(&lc, st.mode, st.ids, null, null);
            defer _ = mlx.mlx_array_free(want);
            var out: abi.ForwardOut = .{};
            const got = try t.plugin(&pc, pos, st.mode, st.ids, &out, false);
            defer _ = mlx.mlx_array_free(got);
            try ops.expectBitEqual(got, want);
            try testing.expect(try relErr(got, want) == 0);
        }
    }
}

// Bar: a config that names no PLE layer beside shards that carry one is refused at load, never served PLE-less.
test "qwen4_exp plugin: PLE weights in a pack whose config names no PLE layer are refused by name" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const fs = try fixture.files(arena.allocator(), 9, .bf16);
    var stripped = fs[0..2].*;
    stripped[0].bytes = try std.mem.replaceOwned(u8, arena.allocator(), fs[0].bytes, "\"ple_layer_ids\":[3],", "");
    try testing.expect(stripped[0].bytes.len < fs[0].bytes.len);
    try @import("../../sdk/testing/expect.zig").expectError(error.Qwen4PleNotInstalled, Twin.open(&stripped));
}

/// Least cosine between `got` and `want` rows of `v` logits.
fn minRowCos(got: Array, want: []const f32, v: usize) !f32 {
    const g = try @import("../../sdk/testing/parity.zig").qwen4ReadF32(testing.allocator, got, mlx.gpuStream());
    defer testing.allocator.free(g);
    try testing.expectEqual(want.len, g.len);
    var worst: f32 = 1;
    var r: usize = 0;
    while (r < want.len) : (r += v) {
        var dot: f64 = 0;
        var gg: f64 = 0;
        var ww: f64 = 0;
        for (g[r..][0..v], want[r..][0..v]) |x, y| {
            dot += x * y;
            gg += x * x;
            ww += y * y;
        }
        worst = @min(worst, @as(f32, @floatCast(dot / @sqrt(gg * ww))));
    }
    return worst;
}

// Bar: an mlx-vlm dense Qwen4 pack (unmarked zero-centered norms, no PLE) served by the table tracks transformers'
// logits at cos 0.995 per row (the family oracle's bar), f32 streams, over a full prefill and a decode past the QSA budget.
test "qwen4 dense fixture: an mlx-vlm dense Qwen4 pack matches transformers (QWEN4_DENSE_MODEL, QWEN4_DENSE_FIXTURE)" {
    const env = @import("../../env.zig");
    const model_dir = env.span(.QWEN4_DENSE_MODEL) orelse return error.SkipZigTest;
    const fixture_path = env.span(.QWEN4_DENSE_FIXTURE) orelse return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var dir = try std.Io.Dir.cwd().openDir(io, model_dir, .{});
    defer dir.close(io);
    var files: [2]sdk.fixture.File = undefined;
    for (&files, [_][]const u8{ "config.json", "model.safetensors" }) |*f, name| f.* = .{ .name = name, .bytes = try dir.readFileAlloc(io, name, arena.allocator(), .limited(1 << 30)) };
    const t = try Twin.open(&files);
    defer t.close();
    try testing.expectEqual(model.Qwen4NormConvention.delta, t.cfg.qwen4_norm_convention.?);
    t.inner().qwen4_stream_f32 = true;

    var fx = try model.loadWeightsSingleFile(a, fixture_path);
    defer fx.deinit();
    const read = @import("../../sdk/testing/parity.zig").qwen4ReadF32;
    const s = mlx.gpuStream();
    const ids_arr = fx.get("input_ids") orelse return error.MissingFixtureTensor;
    try mlx.check(mlx.mlx_array_eval(ids_arr));
    const ids_i = mlx.mlx_array_data_int32(ids_arr) orelse return error.Unreadable;
    const T: usize = mlx.mlx_array_size(ids_arr);
    const ids = try arena.allocator().alloc(u32, T);
    for (ids, ids_i[0..T]) |*d, x| d.* = @intCast(x);
    const v: usize = t.cfg.vocab_size;
    const full = try read(a, fx.get("logits_full") orelse return error.MissingFixtureTensor, s);
    defer a.free(full);
    const dec = try read(a, fx.get("logits_decode") orelse return error.MissingFixtureTensor, s);
    defer a.free(dec);
    const t_pre = T - dec.len / v;

    var worst: f32 = 1;
    {
        var c = try Caches.init(t.cfg.num_hidden_layers);
        defer c.deinit(t.inner());
        var out: abi.ForwardOut = .{};
        const got = try t.plugin(&c, 0, .prefill, ids, &out, false);
        defer _ = mlx.mlx_array_free(got);
        worst = @min(worst, try minRowCos(got, full, v));
    }
    {
        var c = try Caches.init(t.cfg.num_hidden_layers);
        defer c.deinit(t.inner());
        var out: abi.ForwardOut = .{};
        const pre = try t.plugin(&c, 0, .prefill, ids[0..t_pre], &out, false);
        _ = mlx.mlx_array_free(pre);
        for (t_pre..T) |k| {
            var o: abi.ForwardOut = .{};
            const got = try t.plugin(&c, @intCast(k), .decode, ids[k..][0..1], &o, false);
            defer _ = mlx.mlx_array_free(got);
            worst = @min(worst, try minRowCos(got, dec[(k - t_pre) * v ..][0..v], v));
        }
    }
    std.debug.print("[qwen4 dense fixture] min row cos {d:.6} over {d} prefill + {d} decode rows\n", .{ worst, T, T - t_pre });
    try testing.expect(worst > 0.995);
}

test "qwen4_exp plugin: bf16 pack, every step on the engine's slot caches equals the legacy forward bit for bit" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var oracle = try Oracle.open("proof-bf16");
    try expectSteps(.bf16, false, &oracle);
}

test "qwen4_exp plugin: 4-bit pack, every step on the engine's slot caches equals the legacy forward bit for bit" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var oracle = try Oracle.open("proof-q4");
    try expectSteps(.q4, false, &oracle);
}

test "qwen4_exp plugin: on the model's own slot state every step equals the legacy forward bit for bit" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var oracle = try Oracle.open("proof-q4-own");
    try expectSteps(.q4, true, &oracle);
}

test "qwen4_exp plugin: batched rows equal the legacy batched GDN tick per slot, and a cold group steps serially" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try Twin.open(try fixture.files(arena.allocator(), 9, .q4));
    defer t.close();
    var oracle = try Oracle.open("proof-batched");
    const layers = t.cfg.num_hidden_layers;
    var lc: [2]Caches = .{ try Caches.init(layers), try Caches.init(layers) };
    defer for (&lc) |*c| c.deinit(&t.xfm);
    var pc: [2]Caches = .{ try Caches.init(layers), try Caches.init(layers) };
    defer for (&pc) |*c| c.deinit(t.inner());
    const prompts = [_][]const u32{ &.{ 3, 17, 42, 9, 7, 25, 1, 50, 60, 70 }, &.{ 11, 4, 99 } };
    for (prompts, 0..) |p, i| {
        const want = try t.legacy(&lc[i], .prefill, p, null, null);
        _ = mlx.mlx_array_free(want);
        var out: abi.ForwardOut = .{};
        const got = try t.plugin(&pc[i], 0, .prefill, p, &out, false);
        _ = mlx.mlx_array_free(got);
    }
    const ticks = [_][2]u32{ .{ 8, 21 }, .{ 55, 3 }, .{ 13, 88 } };
    for (ticks) |toks| {
        var lctx: [2]ForwardCtx = undefined;
        var lptr: [2]*ForwardCtx = undefined;
        var offs: [2]usize = undefined;
        const pos = [_]u32{ lc[0].pos, lc[1].pos };
        for (0..2) |i| {
            offs[i] = pos[i];
            lctx[i] = .{ .cache = &lc[i].kv, .moe_seq_offset = &offs[i], .ssm_entries = lc[i].ssm, .capture_hidden = null, .vision_embeddings = null };
            lptr[i] = &lctx[i];
        }
        // Both slots' recurrent state is live: the engine's gate takes the batched tick, not the serial fallback.
        try testing.expect(t.xfm.batchedGdnReady(&lptr));
        const want = try t.xfm.forwardMoeBatchedDecode(&toks, &lptr, &pos, null);
        defer {
            for (want) |w| _ = mlx.mlx_array_free(w);
            testing.allocator.free(want);
        }
        const h = [_]abi.Handle{ pc[0].handle(), pc[1].handle() };
        var out: abi.ForwardOut = .{};
        try testing.expect(q4.table.forward(t.m, &.{ .mode = .batched_rows, .rows = 1, .tokens = .of(&toks), .positions = .of(&pos), .caches = .of(&h), .cache_ops = &engine_cache_ops.ops }, &out).isOk());
        const got: Array = .{ .ctx = out.logits.ctx };
        defer _ = mlx.mlx_array_free(got);
        for (want, 0..) |w, i| {
            var row = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(row);
            try mlx.check(mlx.mlx_slice(&row, got, &[_]c_int{ @intCast(i), 0 }, 2, &[_]c_int{ @intCast(i + 1), @intCast(t.cfg.vocab_size) }, 2, &[_]c_int{ 1, 1 }, 2, mlx.gpuStream()));
            var w2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w2);
            try mlx.check(mlx.mlx_reshape(&w2, w, &[_]c_int{ 1, -1 }, 2, mlx.gpuStream()));
            try oracle.check(row, w2, false);
        }
        for (0..2) |i| {
            lc[i].pos += 1;
            pc[i].pos += 1;
        }
    }
    try oracle.close();
}

test "qwen4_exp plugin: a position that does not follow the slot's state is refused by name" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try Twin.open(try fixture.files(arena.allocator(), 3, .bf16));
    defer t.close();
    var out: abi.ForwardOut = .{};
    const l = try t.plugin(null, 0, .prefill, &.{ 1, 2, 3 }, &out, false);
    _ = mlx.mlx_array_free(l);
    var bad: abi.ForwardOut = .{};
    const v = q4.table.forward(t.m, &.{ .mode = .decode, .rows = 1, .tokens = .of(&.{4}), .positions = .of(&.{5}) }, &bad);
    try testing.expect(!v.isOk() and bad.logits.ctx == null);
}

/// The routed experts' output of layer 0 on `x` (shared expert skipped), evaluated.
fn routedOut(t: *Trunk, x: Array) !Array {
    const y = try t.moeMLP2WithRouter(x, x, &t.moe_layers[0].mlp.moe, null, true);
    try mlx.check(mlx.mlx_array_eval(y));
    return y;
}

/// `x * k` in `x`'s dtype, evaluated.
fn scaled(x: Array, k: f32) !Array {
    const s = mlx.gpuStream();
    const kk = mlx.mlx_array_new_float(k);
    defer _ = mlx.mlx_array_free(kk);
    var kd = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kd);
    try mlx.check(mlx.mlx_astype(&kd, kk, mlx.mlx_array_dtype(x), s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_multiply(&y, x, kd, s));
    try mlx.check(mlx.mlx_array_eval(y));
    return y;
}

test "qwen4_exp plugin: a per-expert scale of 2 doubles the routed experts exactly, at decode, verify and prefill widths" {
    // ModelOpt packs carry each expert's up x down weight_scale_2 as `mlp.switch_mlp.expert_scale`, on the routing
    // weight; dropping it decodes garbage. Doubling every routing weight doubles the routed sum bit for bit.
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    for ([_]fixture.Precision{ .bf16, .q4 }) |prec| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const t = try Twin.open(try fixture.filesWith(arena.allocator(), 61, prec, .{ .expert_scale = 2.0 }));
        defer t.close();
        // The plugin's own load binds the scale on every layer.
        for (t.inner().moe_layers) |*lw| try testing.expect(lw.mlp.moe.per_expert_scale != null);
        const mw = &t.xfm.moe_layers[0].mlp.moe;
        const bound = mw.*;
        var prng = std.Random.DefaultPrng.init(0x5CA1E);
        for ([_]c_int{ 1, 3, 9 }) |rows| {
            const x = try randRows(prng.random(), rows);
            defer _ = mlx.mlx_array_free(x);
            const with = try routedOut(&t.xfm, x);
            defer _ = mlx.mlx_array_free(with);
            mw.per_expert_scale = null;
            const without = routedOut(&t.xfm, x);
            mw.* = bound;
            const plain = try without;
            defer _ = mlx.mlx_array_free(plain);
            const want = try scaled(plain, 2.0);
            defer _ = mlx.mlx_array_free(want);
            try ops.expectBitEqual(with, want);
        }
        // A grouped verify's joined rows equal each row's own MoE with the scale bound.
        var inputs: [2]Array = undefined;
        for (&inputs) |*in| in.* = try randRows(prng.random(), 3);
        defer for (inputs) |in| {
            _ = mlx.mlx_array_free(in);
        };
        const rows = try t.xfm.moeVerifyRows(&inputs, mw);
        defer {
            for (rows) |r| _ = mlx.mlx_array_free(r);
            testing.allocator.free(rows);
        }
        for (inputs, rows) |in, got| {
            const solo = try t.xfm.moeMLP(in, mw);
            defer _ = mlx.mlx_array_free(solo);
            try mlx.check(mlx.mlx_array_eval(got));
            try mlx.check(mlx.mlx_array_eval(solo));
            try ops.expectBitEqual(got, solo);
        }
    }
}

test "qwen4_exp plugin: a per-expert gate scale equals the gate projection scaled by it" {
    // ModelOpt's gate weight_scale_2 (`gate_proj.expert_scale`) multiplies the gate before the SiLU; on a bf16 bank a
    // scale of 2 is the bank times 2, exactly. Prompt widths: both sides take the sorted path.
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try Twin.open(try fixture.filesWith(arena.allocator(), 63, .bf16, .{ .gate_expert_scale = 2.0 }));
    defer t.close();
    for (t.inner().moe_layers) |*lw| try testing.expect(lw.mlp.moe.gate_expert_scale.ctx != null);
    const mw = &t.xfm.moe_layers[0].mlp.moe;
    const bound = mw.*;
    const doubled = try scaled(mw.switch_gate_w, 2.0);
    defer _ = mlx.mlx_array_free(doubled);
    var prng = std.Random.DefaultPrng.init(0x6A7E);
    for ([_]c_int{ 1, 3, 9 }) |rows| {
        const x = try randRows(prng.random(), rows);
        defer _ = mlx.mlx_array_free(x);
        const with = try routedOut(&t.xfm, x);
        defer _ = mlx.mlx_array_free(with);
        mw.gate_expert_scale = .{ .ctx = null };
        mw.switch_gate_w = doubled;
        const folded = routedOut(&t.xfm, x);
        mw.* = bound;
        const want = try folded;
        defer _ = mlx.mlx_array_free(want);
        if (rows == 1) try testing.expect(try relErr(with, want) < 1e-2) else try ops.expectBitEqual(with, want);
    }
}

/// `rows` random bf16 hidden rows `[1, rows, 64]`.
fn randRows(r: std.Random, rows: c_int) !Array {
    var buf: [9 * 64]f32 = undefined;
    for (buf[0..@intCast(rows * 64)]) |*v| v.* = r.floatNorm(f32) * 0.5;
    const xf = mlx.mlx_array_new_data(&buf, &[_]c_int{ 1, rows, 64 }, 3, .float32);
    defer _ = mlx.mlx_array_free(xf);
    var x = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&x, xf, .bfloat16, mlx.gpuStream()));
    return x;
}

/// Columns `[lo, lo + n)` of a `[in, out]` weight.
fn cols(w: Array, lo: c_int, n: c_int) !Array {
    const sh = mlx.getShape(w);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&out, w, &[_]c_int{ 0, lo }, 2, &[_]c_int{ sh[0], lo + n }, 2, &[_]c_int{ 1, 1 }, 2, mlx.gpuStream()));
    return out;
}

/// A fresh recurrent entry.
fn freshEntry() SSMCacheEntry {
    return .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
}

fn freeEntry(e: *SSMCacheEntry) void {
    _ = mlx.mlx_array_free(e.conv_state);
    _ = mlx.mlx_array_free(e.ssm_state);
    ssmFreeQsaState(e);
}

/// `|got - want|` over `|want|`, in f32.
fn relErr(got: Array, want: Array) !f32 {
    const read = @import("../../sdk/testing/parity.zig").qwen4ReadF32;
    const a = try read(testing.allocator, got, mlx.gpuStream());
    defer testing.allocator.free(a);
    const b = try read(testing.allocator, want, mlx.gpuStream());
    defer testing.allocator.free(b);
    var err: f64 = 0;
    var ref: f64 = 0;
    for (a, b) |x, y| {
        try testing.expect(std.math.isFinite(x));
        err += (x - y) * (x - y);
        ref += y * y;
    }
    return @floatCast(@sqrt(err / @max(ref, 1e-30)));
}

test "qwen4_exp plugin: a GDN layer with the combined in_proj_qkvz/in_proj_ba projections equals the separate ones" {
    // The binder takes `linear_attn.in_proj_qkvz` (qwen3_next's interleaved layout) whenever a pack ships it.
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try Twin.open(try fixture.files(arena.allocator(), 71, .bf16));
    defer t.close();
    const la = &t.xfm.moe_layers[0].attn.linear;
    try testing.expect(la.qkv_s.ctx == null and la.in.w.ctx == null); // bf16: [in, out], no joined rows
    const cfg = &t.xfm.config;
    const hk: c_int = @intCast(cfg.linear_num_key_heads);
    const dk: c_int = @intCast(cfg.linear_key_head_dim);
    const dv: c_int = @intCast(cfg.linear_value_head_dim);
    const vph: c_int = @divExact(@as(c_int, @intCast(cfg.linear_num_value_heads)), hk);
    const key_dim = hk * dk;
    // Per key head: [q, k, v, z] and [b, a].
    var qkvz_parts: std.ArrayList(Array) = .empty;
    defer {
        for (qkvz_parts.items) |p| _ = mlx.mlx_array_free(p);
        qkvz_parts.deinit(testing.allocator);
    }
    var ba_parts: std.ArrayList(Array) = .empty;
    defer {
        for (ba_parts.items) |p| _ = mlx.mlx_array_free(p);
        ba_parts.deinit(testing.allocator);
    }
    var g: c_int = 0;
    while (g < hk) : (g += 1) {
        try qkvz_parts.append(testing.allocator, try cols(la.qkv_w, g * dk, dk));
        try qkvz_parts.append(testing.allocator, try cols(la.qkv_w, key_dim + g * dk, dk));
        try qkvz_parts.append(testing.allocator, try cols(la.qkv_w, 2 * key_dim + g * vph * dv, vph * dv));
        try qkvz_parts.append(testing.allocator, try cols(la.z_w, g * vph * dv, vph * dv));
        try ba_parts.append(testing.allocator, try cols(la.b_w, g * vph, vph));
        try ba_parts.append(testing.allocator, try cols(la.a_w, g * vph, vph));
    }
    const qkvz = try @import("../../mlx/array.zig").concatAxis1(mlx.gpuStream(), qkvz_parts.items);
    defer _ = mlx.mlx_array_free(qkvz);
    const ba = try @import("../../mlx/array.zig").concatAxis1(mlx.gpuStream(), ba_parts.items);
    defer _ = mlx.mlx_array_free(ba);
    var comb = la.*;
    comb.combined_proj = true;
    comb.qkv_w = qkvz;
    comb.b_w = ba;
    comb.z_w = .{ .ctx = null };
    comb.a_w = .{ .ctx = null };

    var e_sep = freshEntry();
    defer freeEntry(&e_sep);
    var e_comb = freshEntry();
    defer freeEntry(&e_comb);
    var prng = std.Random.DefaultPrng.init(0xC0B);
    for ([_]c_int{ 5, 1, 3 }, [_]bool{ true, false, false }) |rows, prefill| {
        var buf: [5 * 64]f32 = undefined;
        for (buf[0..@intCast(rows * 64)]) |*v| v.* = prng.random().floatNorm(f32) * 0.5;
        const xf = mlx.mlx_array_new_data(&buf, &[_]c_int{ 1, rows, 64 }, 3, .float32);
        defer _ = mlx.mlx_array_free(xf);
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_astype(&x, xf, .bfloat16, mlx.gpuStream()));
        const want = try t.xfm.gatedDeltaNet(x, la, &e_sep, 0, 1, rows, prefill);
        defer _ = mlx.mlx_array_free(want);
        const got = try t.xfm.gatedDeltaNet(x, &comb, &e_comb, 0, 1, rows, prefill);
        defer _ = mlx.mlx_array_free(got);
        try testing.expect(try relErr(got, want) < 1e-2);
        try testing.expect(try relErr(e_comb.ssm_state, e_sep.ssm_state) < 1e-2);
    }
}

test "qwen4_exp plugin: a GDN projection op that fails returns MlxError and frees only the arrays it made" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try Twin.open(try fixture.files(arena.allocator(), 71, .bf16));
    defer t.close();
    const la = &t.xfm.moe_layers[0].attn.linear;
    var prng = std.Random.DefaultPrng.init(0xFA17);
    const x = try randRows(prng.random(), 3);
    defer _ = mlx.mlx_array_free(x);

    var e = freshEntry();
    defer freeEntry(&e);
    _ = mlx.mlx_array_free(try t.xfm.gatedDeltaNet(x, la, &e, 0, 1, 3, true));

    const before = mlx.op_count.load(.monotonic);
    const proj = try t.xfm.gdnProjGpu(x, la);
    for ([_]Array{ proj.qkv, proj.z, try t.xfm.qmatmul(x, la.a_w, la.a_s, la.a_b), try t.xfm.qmatmul(x, la.b_w, la.b_s, la.b_b) }) |a| _ = mlx.mlx_array_free(a);
    const proj_ops = mlx.op_count.load(.monotonic) - before;
    try testing.expect(proj_ops > 1);

    var k: u64 = 1;
    while (k <= proj_ops) : (k += 1) {
        mlx.fault.arm(k);
        const r = t.xfm.gatedDeltaNet(x, la, &e, 0, 1, 3, true);
        mlx.fault.disarm();
        try testing.expect(mlx.fault.didFire());
        try testing.expectError(error.MlxError, r);
    }
}

test "qwen4_exp plugin: DFlash next_layer_mix capture fills every slot including the last layer" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const files = try fixture.files(arena.allocator(), 73, .bf16);
    var t = try Twin.open(files);
    defer t.close();

    const toks = [_]u32{ 3, 17, 42, 9 };
    const n_layers = t.xfm.config.num_hidden_layers;
    const hidden: c_int = @intCast(t.xfm.config.hidden_size);
    const hc: c_int = @intCast(t.xfm.config.hc_count);
    const cap_ids = [_]u32{ 0, n_layers - 2, n_layers - 1 };

    // Bound DFlash (`row_exact = true`): every requested slot (including the last layer) is filled
    // with single-stream `[1, S, hidden]` (`pre.mixed` of layer `cid + 1`, or `qwen4_mixer` for last).
    var cap_bound: [cap_ids.len]abi.Array = @splat(.{});
    var out_bound: abi.ForwardOut = .{ .captured = &cap_bound };
    var c_bound = try Caches.init(n_layers);
    defer c_bound.deinit(&t.xfm);
    const h_bound = [_]abi.Handle{c_bound.handle()};
    const vb = q4.table.forward(t.m, &.{
        .mode = .prefill,
        .row_exact = true,
        .logits = .none,
        .rows = toks.len,
        .tokens = .of(&toks),
        .positions = .of(&.{0}),
        .caches = .of(&h_bound),
        .cache_ops = &engine_cache_ops.ops,
        .capture_layers = .of(&cap_ids),
    }, &out_bound);
    try testing.expect(vb.isOk());
    defer if (out_bound.hidden.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = out_bound.hidden.ctx });
    };
    defer for (cap_bound) |h| if (h.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = h.ctx });
    };
    for (cap_bound) |h| {
        try testing.expect(h.ctx != null);
        const arr: Array = .{ .ctx = h.ctx };
        try testing.expectEqualSlices(c_int, &.{ 1, toks.len, hidden }, mlx.getShape(arr));
    }
    // Last layer's next_layer_mix capture equals the final `qwen4_mixer` output bit for bit.
    try testing.expect(out_bound.hidden.ctx != null);
    try testing.expectEqual(@as(f32, 0.0), try relErr(.{ .ctx = cap_bound[cap_ids.len - 1].ctx }, .{ .ctx = out_bound.hidden.ctx }));

    // Unbound (`row_exact = false`): preserves the 4-stream `[1, S, hc * hidden]` capture.
    var cap_raw: [1]abi.Array = .{.{}};
    var out_raw: abi.ForwardOut = .{ .captured = &cap_raw };
    var c_raw = try Caches.init(n_layers);
    defer c_raw.deinit(&t.xfm);
    const h_raw = [_]abi.Handle{c_raw.handle()};
    const vr = q4.table.forward(t.m, &.{
        .mode = .prefill,
        .row_exact = false,
        .logits = .last_row,
        .rows = toks.len,
        .tokens = .of(&toks),
        .positions = .of(&.{0}),
        .caches = .of(&h_raw),
        .cache_ops = &engine_cache_ops.ops,
        .capture_layers = .of(&.{2}),
    }, &out_raw);
    try testing.expect(vr.isOk());
    defer if (out_raw.logits.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = out_raw.logits.ctx });
    };
    defer if (cap_raw[0].ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = cap_raw[0].ctx });
    };
    try testing.expect(cap_raw[0].ctx != null);
    try testing.expectEqualSlices(c_int, &.{ 1, toks.len, hc * hidden }, mlx.getShape(.{ .ctx = cap_raw[0].ctx }));

    // Capturing prefill with logits kept (`.all_rows`) vs dropped (`.none`): every captured slot matches bit for bit.
    var cap_with_logits: [cap_ids.len]abi.Array = @splat(.{});
    var out_with_logits: abi.ForwardOut = .{ .captured = &cap_with_logits };
    var c_with = try Caches.init(n_layers);
    defer c_with.deinit(&t.xfm);
    const h_with = [_]abi.Handle{c_with.handle()};
    const vw = q4.table.forward(t.m, &.{
        .mode = .prefill,
        .row_exact = true,
        .logits = .all_rows,
        .rows = toks.len,
        .tokens = .of(&toks),
        .positions = .of(&.{0}),
        .caches = .of(&h_with),
        .cache_ops = &engine_cache_ops.ops,
        .capture_layers = .of(&cap_ids),
    }, &out_with_logits);
    try testing.expect(vw.isOk());
    defer if (out_with_logits.logits.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = out_with_logits.logits.ctx });
    };
    defer for (cap_with_logits) |h| if (h.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = h.ctx });
    };
    for (cap_bound, cap_with_logits) |a_drop, a_keep| {
        try testing.expect(a_keep.ctx != null);
        try testing.expectEqual(@as(f32, 0.0), try relErr(.{ .ctx = a_drop.ctx }, .{ .ctx = a_keep.ctx }));
    }
}

test "qwen4_exp plugin: DSpine2 taps capture QSA block picks and GDN mixer rows" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try Twin.open(try fixture.files(arena.allocator(), 11, .bf16));
    defer t.close();
    const n_layers = t.cfg.num_hidden_layers;
    const hidden: c_int = @intCast(t.cfg.hidden_size);
    var c = try Caches.init(n_layers);
    defer c.deinit(&t.xfm);

    // The 4-layer fixture: GDN at 0, 2 and QSA full attention at 1, 3.
    var qsa: taps.QsaRoundTap = .{ .layers = .{ 1, 3, 0, 2, 7 } };
    defer qsa.deinit();
    var gdn: taps.GdnRoundTap = .{ .layers = .{ 0, 2 } };
    defer gdn.deinit();

    var off: usize = 0;
    var engine_ctx: ForwardCtx = .{
        .cache = &c.kv,
        .moe_seq_offset = &off,
        .ssm_entries = c.ssm,
        .capture_hidden = null,
        .vision_embeddings = null,
        .dspine2_qsa = &qsa,
        .dspine2_gdn = &gdn,
    };
    q4.engineCtx().* = &engine_ctx;
    defer q4.engineCtx().* = null;

    // Prefill past the indexer budget (8 + ratio - 1 = 11): the prefill width keeps the dense
    // mask arm, so the QSA tap records the length but no picks. The decode at kv = 13 takes the
    // QSA block-selection arm and retains `[1, 1, kb]` block picks.
    const pre = [_]u32{ 3, 17, 42, 9, 7, 25, 1, 61, 20, 12, 4, 55 };
    for (0..2) |step| {
        const toks: []const u32 = if (step == 0) &pre else &.{8};
        const mode: abi.Mode = if (step == 0) .prefill else .decode;
        const pos: u32 = @intCast(if (step == 0) 0 else pre.len);
        const h = [_]abi.Handle{c.handle()};
        var out: abi.ForwardOut = .{};
        const v = q4.table.forward(t.m, &.{
            .mode = mode,
            .logits = .all_rows,
            .rows = @intCast(toks.len),
            .tokens = .of(toks),
            .positions = .of(&.{pos}),
            .caches = .of(&h),
            .cache_ops = &engine_cache_ops.ops,
        }, &out);
        try testing.expect(v.isOk());
        defer if (out.logits.ctx != null) {
            _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
        };
        try mlx.check(mlx.mlx_array_eval(.{ .ctx = out.logits.ctx }));
        c.pos += @intCast(toks.len);

        // GDN tap: both GDN layers (`lw.attn == .linear`) captured `pre.mixed` `[1, S, H]`.
        for (0..2) |slot| {
            try testing.expect(gdn.rows[slot].ctx != null);
            try testing.expectEqualSlices(c_int, &.{ 1, @intCast(toks.len), hidden }, mlx.getShape(gdn.rows[slot]));
            try testing.expectEqual(mlx.mlx_array_dtype(gdn.rows[slot]), .bfloat16);
            try testing.expectEqual(@as(c_int, @intCast(toks.len)), gdn.seq_len[slot]);
            try mlx.check(mlx.mlx_array_eval(gdn.rows[slot]));
        }
        // QSA tap: length metadata on every captured QSA layer.
        for (0..2) |slot| {
            try testing.expectEqual(@as(c_int, @intCast(if (step == 0) pre.len else pre.len + 1)), qsa.kv_len[slot]);
            try testing.expectEqual(@divTrunc(qsa.kv_len[slot], 4), qsa.complete_blocks[slot]);
        }
        if (step == 0) {
            // Prefill at S = 12: the fused verify-width kernel may select blocks here too (a
            // verify-width mask), else the dense all-visible arm leaves the picks null.
            for (0..2) |slot| {
                if (qsa.blocks[slot].ctx == null) continue;
                try testing.expectEqualSlices(c_int, &.{ 1, @intCast(toks.len), 2 }, mlx.getShape(qsa.blocks[slot]));
                try testing.expectEqual(mlx.mlx_array_dtype(qsa.blocks[slot]), .int32);
                try mlx.check(mlx.mlx_array_eval(qsa.blocks[slot]));
            }
        } else {
            for (0..2) |slot| {
                try testing.expect(qsa.blocks[slot].ctx != null);
                try testing.expectEqualSlices(c_int, &.{ 1, 1, 2 }, mlx.getShape(qsa.blocks[slot]));
                try testing.expectEqual(mlx.mlx_array_dtype(qsa.blocks[slot]), .int32);
                try mlx.check(mlx.mlx_array_eval(qsa.blocks[slot]));
                const ids = (mlx.mlx_array_data_int32(qsa.blocks[slot]) orelse return error.TestUnexpectedResult)[0..2];
                for (ids) |id| try testing.expect(id >= 0 and id <= 3);
            }
        }
    }
    // Non-QSA / absent layers never got a slot.
    try testing.expect(qsa.blocks[2].ctx == null);
    try testing.expect(qsa.blocks[3].ctx == null);
    try testing.expect(qsa.blocks[4].ctx == null);
    try testing.expectEqual(@as(c_int, 0), qsa.kv_len[2]);
}

/// One tensor rank's bare trunk over a pack on disk: its slice of every routed and shared expert.
const TpRank = struct {
    cfg: model.ModelConfig,
    weights: model.Weights,
    xfm: Trunk,

    fn open(r: *TpRank, dir: []const u8, rank: u32, size: u32) !void {
        const a = testing.allocator;
        r.cfg = try model.parseConfigLegacy(testing.io, a, dir);
        errdefer r.cfg.deinit(a);
        try r.cfg.applyShard(.{ .rank = rank, .size = size });
        r.weights = try model.loadModelWeights(testing.io, a, dir, &r.cfg, false);
        errdefer r.weights.deinit();
        model.resolveWeightPrefix(&r.cfg, &r.weights);
        r.xfm = try Trunk.init(testing.io, a, r.cfg, &r.weights);
    }

    fn close(r: *TpRank) void {
        r.xfm.deinit();
        r.weights.deinit();
        r.cfg.deinit(testing.allocator);
    }
};

/// A group's `all_sum` seen from rank 0: its part plus every other rank's, counted.
const GroupSum = struct {
    others: []const Array,
    calls: u32 = 0,

    fn sum(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        const p: *GroupSum = @ptrCast(@alignCast(ctx.?));
        p.calls += 1;
        var acc: Array = .{ .ctx = x.ctx };
        for (p.others) |o| {
            var r = mlx.mlx_array_new();
            mlx.check(mlx.mlx_add(&r, acc, o, mlx.gpuStream())) catch return .{ .code = .failed, .why = .of("add") };
            if (acc.ctx != x.ctx) _ = mlx.mlx_array_free(acc);
            acc = r;
        }
        out.* = .{ .ctx = acc.ctx };
        return .ok;
    }
};

// Bar: on a pair and on four Macs, each rank's MoE over its expert slices, summed across the group once per layer in
// the graph, is the whole layer's MoE (routed and gated shared experts), at decode and prompt widths, bf16 and 4-bit.
test "qwen4_exp tensor split: rank 0's experts plus every other rank's, summed once per layer, are the whole layer's MoE" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const s = mlx.gpuStream();
    for ([_]fixture.Precision{ .bf16, .q4 }) |prec| {
      for ([_]u32{ 2, 4 }) |size| {
        const t = try Twin.open(try fixture.filesWith(arena.allocator(), 81, prec, .{ .expert_width = 256 }));
        defer t.close();
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = buf[0..try t.tmp.dir.realPath(testing.io, &buf)];
        var ranks: [4]TpRank = undefined;
        var opened: u32 = 0;
        defer for (ranks[0..opened]) |*r| r.close();
        while (opened < size) : (opened += 1) try ranks[opened].open(dir, opened, size);
        try testing.expectEqual(256 / size, @as(u32, @intCast(ranks[0].xfm.config.moe_intermediate_size)));
        // The MTP head never loads on a tensor rank (the worker follows rank 0 only forward); the whole pack has one.
        try testing.expect(t.xfm.qwen4_mtp != null);
        try testing.expect(ranks[0].xfm.qwen4_mtp == null);
        // The final mixer is resident before the first step: a lazy load there would hang the pair's first step.
        {
            const mixer = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(mixer);
            weights_util.appendStructArrays(mixer, &ranks[0].xfm.qwen4_mixer);
            try testing.expect(mlx.mlx_vector_array_size(mixer) > 0);
            for (0..mlx.mlx_vector_array_size(mixer)) |i| {
                var w = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(w);
                try mlx.check(mlx.mlx_vector_array_get(&w, mixer, i));
                var avail = false;
                try mlx.check(mlx._mlx_array_is_available(&avail, w));
                try testing.expect(avail);
            }
        }
        var key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(key);
        try mlx.check(mlx.mlx_random_key(&key, 5));
        for ([_]c_int{ 1, 9 }) |rows| {
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ 1, rows, @intCast(t.cfg.hidden_size) }, 3, .bfloat16, 0, 1, key, s));
            const li = 1;
            const want = try t.xfm.moeMLP(x, &t.xfm.moe_layers[li].mlp.moe);
            defer _ = mlx.mlx_array_free(want);
            var theirs: [3]Array = undefined;
            for (1..size) |r| theirs[r - 1] = try ranks[r].xfm.moeMLP(x, &ranks[r].xfm.moe_layers[li].mlp.moe);
            defer for (theirs[0 .. size - 1]) |a| {
                _ = mlx.mlx_array_free(a);
            };
            var group: GroupSum = .{ .others = theirs[0 .. size - 1] };
            ranks[0].xfm.tp = .{ .ctx = &group, .rank = 0, .world_size = size, .all_sum = &GroupSum.sum, .all_gather = undefined };
            defer ranks[0].xfm.tp = null;
            const got = try ranks[0].xfm.moeTensorParallel(ranks[0].xfm.tp.?, x, &ranks[0].xfm.moe_layers[li].mlp.moe);
            defer _ = mlx.mlx_array_free(got);
            try testing.expectEqual(@as(u32, 1), group.calls);
            const err = try relErr(got, want);
            errdefer std.debug.print("{s} {d} Macs rows={d}: rel err {d}\n", .{ @tagName(prec), size, rows, err });
            try testing.expect(err < 1e-2);
        }
      }
    }
}

test "qwen4_exp outside trunk: a whole prompt's axis positions match the engine's M-RoPE table" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try Twin.open(try fixture.filesWith(arena.allocator(), 53, .bf16, .{ .vision = true }));
    defer t.close();
    const ids = [_]u32{ 3, 5, 8, 2, 4, 6, 12, 14, 3, 1, 7, 9 };
    const axes = [_]i32{ 0, 1, 2, 2, 2, 2, 4, 5, 6, 7, 8, 9 } ++
        [_]i32{ 0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9 } ++
        [_]i32{ 0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 8, 9 };
    const pos = mlx.mlx_array_new_data(&axes, &.{ 3, ids.len }, 2, .int32);
    defer _ = mlx.mlx_array_free(pos);
    var f: abi.Forward = .{ .mode = .prefill, .rows = ids.len, .tokens = .{}, .logits = .none, .want_hidden = true, .mrope = .{ .ctx = pos.ctx } };
    var out: abi.ForwardOut = .{};
    defer q4.table.release_slot.?(t.m, 0);
    const device_ids = mlx.mlx_array_new_data(&ids, &.{ 1, ids.len }, 2, .uint32);
    defer _ = mlx.mlx_array_free(device_ids);
    f.ids = .{ .ctx = device_ids.ctx };
    for ([_]c_int{ ids.len - 1, ids.len + 1 }) |n| {
        const bad = mlx.mlx_array_new_data(&@as([3 * (ids.len + 1)]i32, @splat(0)), &.{ 3, n }, 2, .int32);
        defer _ = mlx.mlx_array_free(bad);
        f.mrope.ctx = bad.ctx;
        try testing.expectEqual(.unsupported, q4.table.forward(t.m, &f, &out).code);
    }
    f.mrope.ctx = pos.ctx;
    const short = mlx.mlx_array_new_data(&ids, &.{ 1, ids.len - 1 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(short);
    f.ids.ctx = short.ctx;
    try testing.expectEqual(.unsupported, q4.table.forward(t.m, &f, &out).code);
    f.ids.ctx = device_ids.ctx;

    var lazy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lazy);
    try mlx.check(mlx.mlx_copy(&lazy, pos, mlx.gpuStream()));
    f.mrope.ctx = lazy.ctx;
    const refusal = q4.table.forward(t.m, &f, &out);
    try testing.expectEqual(.unsupported, refusal.code);
    try testing.expectEqualStrings("qwen4_exp: the M-RoPE position table is not evaluated on the host", refusal.why.slice());
    try testing.expect(!mlx.arrayIsAvailable(lazy));

    try mlx.check(mlx.mlx_array_eval(lazy));
    try testing.expect(q4.table.forward(t.m, &f, &out).isOk());
    const got = Array{ .ctx = out.hidden.ctx };
    defer _ = mlx.mlx_array_free(got);
    const m: *q4.Model = @ptrCast(@alignCast(t.m));
    try testing.expect(m.trunk.qsa_pooled_rope.stale.load(.acquire));
    out = .{};
    try testing.expectEqual(.unsupported, q4.table.forward(t.m, &.{ .mode = .decode, .rows = 1, .tokens = .of(&.{1}), .positions = .of(&.{ids.len}) }, &out).code);
    try testing.expectEqual(.unsupported, q4.table.forward(t.m, &f, &out).code);
    q4.table.release_slot.?(t.m, 0);

    var off: usize = 0;
    var ctx: ForwardCtx = .{ .cache = undefined, .ssm_entries = null, .moe_seq_offset = &off, .capture_hidden = null, .vision_embeddings = null };
    q4.engineCtx().* = &ctx;
    defer q4.engineCtx().* = null;
    try testing.expect(q4.table.forward(t.m, &f, &out).isOk());
    defer _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
    try ops.expectBitEqual(got, .{ .ctx = out.hidden.ctx });
    q4.table.release_slot.?(t.m, 0);

    ctx.mrope_pos = &axes;
    ctx.mrope_total = ids.len;
    ctx.mrope_delta = -2;
    f.mrope = .{};
    var engine: abi.ForwardOut = .{};
    try testing.expect(q4.table.forward(t.m, &f, &engine).isOk());
    defer _ = mlx.mlx_array_free(.{ .ctx = engine.hidden.ctx });
    try ops.expectBitEqual(got, .{ .ctx = engine.hidden.ctx });
}

test "qwen4_exp outside trunk: host PLE suppresses only this load's Metal table" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const gpu = @import("ple_gpu.zig");
    if (!mlx.metalKernelsAvailable() or mlx.maxRecommendedWorkingSet() <= gpu.HEADROOM) return error.SkipZigTest;
    const saved = gpu.pleGpu().mode;
    defer gpu.pleGpu().mode = saved;
    gpu.pleGpu().mode = .on;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const files = try fixture.files(arena.allocator(), 51, .q4);
    for ([_]bool{ true, false }) |host| {
        const t = try Twin.openWithSettings(files, if (host) "{\"host_ple\":true}" else "{}");
        defer t.close();
        const m: *q4.Model = @ptrCast(@alignCast(t.m));
        try testing.expectEqual(host, m.trunk.qwen4.?.gpu == null);
    }
}
