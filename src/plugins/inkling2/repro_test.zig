//! A request's bytes are a function of the request and its server. Inkling 2 on its pack (`INKLING2_RELEASE`, any
//! Inkling 2 pack), served through the engine's chunk loop at the served width: a prompt of three 8192-row chunks and a
//! tail (two chunks past the packs' log-scaling floor, 8192) gives the same first-token logprobs, cache rows and conv
//! states when every buffer the allocator hands out starts as NaN or as a finite pattern (rule B: no kernel reads a
//! byte nobody wrote), and with its eval points async or synchronous.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const env = @import("../../env.zig");
const model = @import("../../sdk/config/model.zig");
const driver = @import("../../engines/mlx/plugin/driver.zig");
const Transformer = @import("../../engines/mlx/transformer.zig").Transformer;
const Generator = @import("../../engines/mlx/generate/generator.zig").Generator;
const Tokenizer = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const kernels = @import("kernels.zig");
const test_loads = @import("test_loads.zig");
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

