//! A request's bytes are a function of the request and its server. Inkling 2 on its pack (`INKLING2_RELEASE`, any
//! Inkling 2 pack), served through the engine's chunk loop at the served width: a prompt of three 8192-row chunks and a
//! tail (two chunks past the packs' log-scaling floor, 8192) gives the same first-token logprobs, cache rows and conv
//! states when every buffer the allocator hands out starts as NaN or as a finite pattern (rule B: no kernel reads a
//! byte nobody wrote), and with its eval points async or synchronous. The tensor-unit read behind an earlier chunk's
//! keys repeats bit for bit (no race inside a kernel, which a fill cannot show) and writes the staged kernel's bytes.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const env = @import("../../env.zig");
const model = @import("../../sdk/config/model.zig");
const driver = @import("../../engines/mlx/plugin/driver.zig");
const Transformer = @import("../../engines/mlx/transformer.zig").Transformer;
const Generator = @import("../../engines/mlx/generate/generator.zig").Generator;
const Tokenizer = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const ops = @import("../../mlx/ops.zig");
const kernels = @import("kernels.zig");
const test_loads = @import("test_loads.zig");
const fixture = @import("../../sdk/testing/fixture.zig");
const SdkKvCache = @import("../../sdk/kv/cache.zig").KVCache;
const KvQuant = @import("../../sdk/blocks/attention/kv_quant.zig").KVQuantConfig;
const TokenLogprob = @import("../../sdk/request/logprob.zig").TokenLogprob;

const testing = std.testing;
const TOP = 20;
/// The served prompt width.
const chunk = 8192;
const prompt_len = 3 * chunk + 17;
const max_visits = 128;
const max_parts = 16;

/// A digest of one cached part: `name`'s bytes, its rows from `chunk_at` x `chunk` (null: the whole view).
const Part = struct { d: u64 = 0, name: []const u8 = "", chunk_at: ?usize = null };

/// One prefill's bytes: the first token's top logprobs and, per visit, a digest of each cached part (keys and values
/// a chunk at a time where the view holds every row, else whole; quantized triples; the conv state).
const Bytes = struct {
    first: [TOP]TokenLogprob = undefined,
    parts: [max_visits][max_parts]Part = undefined,
    visits: usize = 0,
};


fn promptIds(buf: []u32) void {
    for (buf, 0..) |*t, i| t.* = @intCast((i * 7919 + 13) % 50000);
}

/// XxHash3 of `x`'s dtype, shape and bytes, contiguous on the CPU.
fn digest(x: mlx.mlx_array) !u64 {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, x, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const n = mlx.mlx_array_size(c) * mlx.mlx_array_itemsize(c);
    const p = mlx.mlx_array_data_uint8(c) orelse return error.NoData;
    var h = std.hash.XxHash3.init(0);
    h.update(std.mem.asBytes(&@backingInt(mlx.mlx_array_dtype(x))));
    h.update(std.mem.sliceAsBytes(mlx.getShape(x)));
    h.update(p[0..n]);
    return h.final();
}

/// Rows `[from, to)` of a `[B, H, T, D]` view.
fn rows(x: mlx.mlx_array, from: c_int, to: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(x);
    const start = [_]c_int{ 0, 0, from, 0 };
    const stop = [_]c_int{ sh[0], sh[1], to, sh[3] };
    const strides = [_]c_int{ 1, 1, 1, 1 };
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&out, x, &start, 4, &stop, 4, &strides, 4, s));
    return out;
}

fn add(b: *Bytes, v: usize, k: *usize, part: Part) !void {
    if (k.* == max_parts) return error.TooManyParts;
    b.parts[v][k.*] = part;
    k.* += 1;
}

/// The bytes the prefill of `step` rows left in `xfm`'s cache.
fn capture(xfm: *Transformer, b: *Bytes, step: usize) !void {
    const cache = &xfm.cache;
    b.visits = cache.entries.len;
    if (b.visits > max_visits) return error.TooManyVisits;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    for (cache.entries, 0..) |*e, v| {
        var k: usize = 0;
        for (&b.parts[v]) |*p| p.* = .{};
        if (!e.initialized) continue;
        const view = try cache.denseView(@intCast(v), xfm.s);
        if (view.owned) {
            _ = mlx.mlx_array_free(view.k);
            _ = mlx.mlx_array_free(view.v);
        }
        for ([_]mlx.mlx_array{ e.key_view, e.value_view }, [_][]const u8{ "keys", "values" }) |x, nm| {
            const t: usize = @intCast(mlx.getShape(x)[2]);
            if (t != step) {
                try add(b, v, &k, .{ .d = try digest(x), .name = nm });
                continue;
            }
            var from: usize = 0;
            while (from < t) : (from += chunk) {
                const r = try rows(x, @intCast(from), @intCast(@min(t, from + chunk)), s);
                defer _ = mlx.mlx_array_free(r);
                try add(b, v, &k, .{ .d = try digest(r), .name = nm, .chunk_at = from / chunk });
            }
        }
        for ([_]mlx.mlx_array{ e.key_scales_view, e.key_biases_view, e.value_scales_view, e.value_biases_view }) |x|
            if (x.ctx != null) try add(b, v, &k, .{ .d = try digest(x), .name = "a quantized triple" });
        if (xfm.ssm_entries) |ents| if (v < ents.len and ents[v].conv_state.ctx != null) try add(b, v, &k, .{ .d = try digest(ents[v].conv_state), .name = "conv state" });
    }
}

/// `prompt` cold through the scheduler's generator at the served width.
fn prefill(xfm: *Transformer, prompt: []const u32) !Bytes {
    const a = testing.allocator;
    try xfm.resetCache();
    _ = mlx.mlx_clear_cache();
    var tok: Tokenizer = undefined;
    var b: Bytes = .{};
    {
        var gen = try Generator.initWithOptions(testing.io, a, xfm, &tok, prompt, 1, .{ .temperature = 0.0 }, &.{}, .{ .pinned_prefill_chunk = chunk, .logprobs_n = TOP, .skip_lazy_preforward = true });
        defer gen.deinit(a);
        try mlx.checkError();
        @memcpy(&b.first, gen.pending_logprob.?.top_logprobs[0..TOP]);
    }
    try capture(xfm, &b, xfm.cache.step);
    return b;
}

/// Where `got` first differs from `want` (null: byte-equal).
fn firstDiff(want: *const Bytes, got: *const Bytes) ?struct { visit: usize, part: usize } {
    if (!std.mem.eql(u8, std.mem.asBytes(&want.first), std.mem.asBytes(&got.first))) return .{ .visit = max_visits, .part = 0 };
    for (0..want.visits) |v| for (want.parts[v], got.parts[v], 0..) |x, y, k| if (x.d != y.d) return .{ .visit = v, .part = k };
    return null;
}

/// Says where `got` (`what`) first departs from `want`; true when it does.
fn report(what: []const u8, want: *const Bytes, got: *const Bytes) bool {
    const d = firstDiff(want, got) orelse return false;
    if (d.visit == max_visits) {
        std.debug.print("[inkling2 repro] {s}: the first token's logprobs differ, every cached byte equal\n", .{what});
        return true;
    }
    const p = want.parts[d.visit][d.part];
    if (p.chunk_at) |c| {
        std.debug.print("[inkling2 repro] {s}: visit {d} of {d} first differs, its {s} in chunk {d} (rows {d}..)\n", .{ what, d.visit, want.visits, p.name, c, c * chunk });
    } else std.debug.print("[inkling2 repro] {s}: visit {d} of {d} first differs, its {s} (a sliding ring: the whole view)\n", .{ what, d.visit, want.visits, p.name });
    return true;
}

/// The pack served through the engine, on the C allocator: held for every test that asks (`test_loads.hold`).
const Pack = struct {
    cfg: model.ModelConfig,
    xfm: Transformer,

    pub fn close(p: *Pack) void {
        p.xfm.deinit();
        p.cfg.deinit(std.heap.c_allocator);
    }
};

/// The pack, loaded with no pipeline record (a test writes nothing under the home folder).
fn loadPack() !*Pack {
    const dir = std.mem.span(env.get(.INKLING2_RELEASE) orelse return error.SkipZigTest);
    const ov = env.override(.MLX_SERVE_INKLING2_PIPELINES_AT_LOAD, "0");
    defer ov.restore();
    const Opener = struct {
        dir: []const u8,
        pub fn open(o: @This(), p: *Pack, _: std.mem.Allocator) !void {
            const gpa = std.heap.c_allocator;
            p.cfg = try model.parseConfig(testing.io, gpa, o.dir);
            errdefer p.cfg.deinit(gpa);
            p.xfm = try driver.load(testing.io, gpa, &p.cfg, o.dir, mlx.gpuStream());
        }
    };
    return test_loads.hold(Pack, &.{dir}, Opener{ .dir = dir });
}

// Bar: the prompt's eval points as async evals (as served) give the bytes main's synchronous ones give
// (`kernels.test_main` at `.prefill_async`).
test "inkling2 pack: a prompt's async eval points leave the bytes synchronous ones leave (INKLING2_RELEASE)" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const xfm = &(try loadPack()).xfm;
    const prompt = try a.alloc(u32, prompt_len);
    defer a.free(prompt);
    promptIds(prompt);

    const on = try prefill(xfm, prompt);
    const off = blk: {
        const saved = kernels.test_main;
        defer kernels.test_main = saved;
        kernels.test_main.set(.prefill_async, true);
        break :blk try prefill(xfm, prompt);
    };
    try testing.expect(!report("synchronous eval points against async", &on, &off));
}

fn random(g: *ops.Graph, seed: u64, shape: []const c_int, scale: f32, dt: ops.Dtype) !ops.Array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const data = try fixture.randomF32(testing.allocator, seed, n, scale);
    defer testing.allocator.free(data);
    return g.astype(try g.fromSlice(f32, data, shape), dt);
}

/// The tensor-unit read (`relativeNaxStates`) of a served chunk: `n_rows` rows behind `earlier` keys an earlier chunk
/// appended to a kv-off cache (none at 0), read through the cache's view as `layers.appendKv` hands it, the projection
/// `shift` distances late. Evaluated, owned by `g`.
fn chunkRead(g: *ops.Graph, window: c_int, n_rows: c_int, earlier: c_int, seed: u64, shift: c_int) !ops.Array {
    const H = 24;
    const HKV = 8;
    const R = 1024;
    const keys = earlier + n_rows;
    const q = try g.transpose(try random(g, seed, &.{ 1, n_rows, H, 128 }, 0.6, .bfloat16), &.{ 0, 2, 1, 3 });
    const st = try random(g, seed + 1, &.{ 1, n_rows, H, 16 }, 2.0, .bfloat16);
    const sinks = try g.contiguous(try random(g, seed + 2, &.{ 1, n_rows, H }, 1.0, .float32));
    const k_all = try random(g, seed + 3, &.{ 1, HKV, keys, 128 }, 0.6, .bfloat16);
    const v_all = try random(g, seed + 4, &.{ 1, HKV, keys, 128 }, 1.0, .bfloat16);
    const proj = try random(g, seed + 5, &.{ 16, R }, 1.0, .bfloat16);
    const relp = try g.contiguous(try g.concat(&.{ try g.zeros(&.{ 16, kernels.relp_before + shift }, .bfloat16), proj, try g.zeros(&.{ 16, 64 - shift }, .bfloat16) }, 1));
    var cache = try SdkKvCache.initWithConfig(testing.allocator, 1, KvQuant.dense);
    defer cache.deinit();
    cache.reserve(@intCast(keys + 4096));
    if (earlier > 0) {
        var first = try cache.update(0, try g.sliceAxis(k_all, 2, 0, earlier), try g.sliceAxis(v_all, 2, 0, earlier), g.s, 0);
        first.deinit();
    }
    var dv = try cache.update(0, try g.sliceAxis(k_all, 2, earlier, keys), try g.sliceAxis(v_all, 2, earlier, keys), g.s, 0);
    defer dv.deinit();
    const from = if (window > 0) @max(0, keys - (window + n_rows - 1)) else 0;
    const k = try g.sliceAxis(dv.k, 2, from, keys);
    const v = try g.sliceAxis(dv.v, 2, from, keys);
    const ins = [_]ops.Array{ q, st, sinks, relp, k, v };
    for (ins) |x| try mlx.check(mlx.mlx_array_eval(x));
    const o = (try kernels.relativeNaxStates(g, H, HKV, q, k, v, st, relp, sinks, window, n_rows, ops.shape(k)[2], R, 1.0 / @sqrt(128.0))) orelse return error.TestUnexpectedResult;
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

/// `x`'s bytes, contiguous on the CPU, owned by the caller.
fn hostBytes(a: std.mem.Allocator, x: mlx.mlx_array) ![]u8 {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, x, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const p = mlx.mlx_array_data_uint8(c) orelse return error.NoData;
    return a.dupe(u8, p[0 .. mlx.mlx_array_size(c) * mlx.mlx_array_itemsize(c)]);
}

// Bar: the tensor-unit read behind an earlier chunk's keys writes the same bytes each time it runs on the same inputs,
// 24 times a case: sliding 1,024 and global, its rows ragged or whole against 64-row tiles and its keys ragged or whole
// against 32-key blocks.
test "inkling2 kernels: the tensor-unit prompt read behind an earlier chunk's keys repeats bit for bit" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (!@import("../../sdk/blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    const reps = 24;
    // Rows behind 4096 keys (a sliding view has window + rows - 1 keys): ragged rows with whole key blocks (4065, 4033,
    // 4097), ragged rows and keys (4064), whole rows with ragged keys (4096), and the second 8K chunk (8161 behind 8192).
    const cases = [_][3]c_int{ .{ 1024, 4065, 4096 }, .{ 1024, 4033, 4096 }, .{ 1024, 4097, 4096 }, .{ 1024, 4064, 4096 }, .{ 1024, 4096, 4096 }, .{ 1024, 8161, 8192 }, .{ 0, 4065, 4096 }, .{ 0, 8161, 8192 } };
    var failed = false;
    for (cases, 0..) |c, ci| {
        const seed: u64 = 61000 + 10 * ci;
        var g0 = ops.Graph.init(a, mlx.gpuStream());
        const want = try hostBytes(a, try chunkRead(&g0, c[0], c[1], c[2], seed, 0));
        g0.deinit();
        defer a.free(want);
        var moved: usize = 0;
        for (1..reps) |_| {
            var g = ops.Graph.init(a, mlx.gpuStream());
            defer g.deinit();
            const got = try hostBytes(a, try chunkRead(&g, c[0], c[1], c[2], seed, 0));
            defer a.free(got);
            if (!std.mem.eql(u8, want, got)) moved += 1;
        }
        if (moved > 0) {
            failed = true;
            std.debug.print("[inkling2 repro] relnax window {d}, {d} rows behind {d} keys: {d} of {d} repeats moved\n", .{ c[0], c[1], c[2], moved, reps - 1 });
        }
    }
    try testing.expect(!failed);
}

// Bar: the tensor-unit read writes the bytes of the kernel its shuffled bias replaced (`TestControls.relnax_staged`, the
// bias staged through threadgroup memory) at the release's shapes: a sliding first chunk, a sliding chunk behind an
// earlier chunk's keys, a ragged last chunk (rows and keys) sliding and global, a global chunk behind 16,384 keys
// (near and far blocks), and ragged chunks whose carried bias half crosses the window edge and R and starts at the
// first key or 517 keys in (mid-block). Control: the projection one distance late must change the bytes.
test "inkling2 kernels: the tensor-unit prompt read writes the staged kernel's bytes" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (!@import("../../sdk/blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    const saved = kernels.test_controls;
    defer kernels.test_controls = saved;
    const cases = [_][3]c_int{ .{ 1024, 8192, 0 }, .{ 1024, 8161, 8192 }, .{ 1024, 6693, 16384 }, .{ 0, 6693, 16384 }, .{ 0, 8192, 16384 }, .{ 1024, 2085, 0 }, .{ 1024, 2085, 517 }, .{ 0, 2085, 517 } };
    var failed = false;
    for (cases, 0..) |c, ci| {
        const seed: u64 = 62000 + 10 * ci;
        kernels.test_controls.relnax_staged = true;
        var g0 = ops.Graph.init(a, mlx.gpuStream());
        const want = try hostBytes(a, try chunkRead(&g0, c[0], c[1], c[2], seed, 0));
        g0.deinit();
        defer a.free(want);
        kernels.test_controls.relnax_staged = false;
        for ([_]c_int{ 0, 1 }) |shift| {
            var g = ops.Graph.init(a, mlx.gpuStream());
            defer g.deinit();
            const got = try hostBytes(a, try chunkRead(&g, c[0], c[1], c[2], seed, shift));
            defer a.free(got);
            if (std.mem.eql(u8, want, got) != (shift == 0)) {
                failed = true;
                std.debug.print("[inkling2 repro] relnax window {d}, {d} rows behind {d} keys, projection {d} late: {s} the staged kernel's bytes\n", .{ c[0], c[1], c[2], shift, if (shift == 0) "differs from" else "still matches" });
            }
        }
    }
    try testing.expect(!failed);
}
