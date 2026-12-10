//! Single-kernel GPU Gumbel-Max Leviathan rejection sampling for speculative decoding.
//! Reads `[1+m, V]` verify logits + optional `[m, V]` draft logits and returns `[1+m, 2]` u32
//! (`accept_flag, tok_id`), avoiding `[1+m, V]` softmax/residual materialization.
const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const SamplingParams = @import("params.zig").SamplingParams;

pub const HEADER = kernelSource("kernels/sampling/gumbel_reject_header.metal");
pub const SOURCE = kernelSource("kernels/sampling/gumbel_reject.metal");

pub const MAX_ROWS: usize = 16;
const TG: c_int = 1024;

var kernel: ?mlx.mlx_fast_metal_kernel = null;
const CfgKey = struct { rows: c_int, vocab: c_int, dtype: mlx.mlx_dtype };
var cfg_cache: std.AutoHashMapUnmanaged(CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn config(key: CfgKey) !mlx.mlx_fast_metal_kernel_config {
    if (cfg_cache.get(key)) |c| return c;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const out_shape = [_]c_int{ key.rows, 2 };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 2, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, TG * key.rows, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, TG, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", key.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "V", key.vocab));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TG", TG));
    try cfg_cache.put(std.heap.c_allocator, key, c);
    return c;
}

/// Runs single-kernel GPU Gumbel-Max Leviathan rejection over `v_logits` `[rows, V]`.
/// `d_logits`: optional `[draft_q_rows, V]` draft logits (when null, `v_logits` is passed as a dummy
/// and `draft_q_rows` must be 0 so all draft rows use point-mass acceptance).
/// Returns `[rows, 2]` uint32 (`accept_flag, tok_id`), lazy on stream `s`.
pub fn reject(
    v_logits: mlx.mlx_array,
    d_logits: ?mlx.mlx_array,
    draft_ids: []const u32,
    draft_q_rows: u32,
    sp: SamplingParams,
    keys: []const [6]u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const sh = mlx.getShape(v_logits);
    if (sh.len < 2) return error.InvalidShape;
    const vocab = sh[sh.len - 1];
    const rows: c_int = @intCast(draft_ids.len);
    if (rows <= 0 or draft_ids.len > MAX_ROWS or keys.len != draft_ids.len) return error.InvalidShape;

    var v_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_flat);
    try mlx.check(mlx.mlx_reshape(&v_flat, v_logits, &[_]c_int{ rows, vocab }, 2, s));

    const dtype = mlx.mlx_array_dtype(v_flat);
    const d_in = d_logits orelse v_flat;

    const inv_t: f32 = 1.0 / @max(sp.temperature, 1e-6);
    const min_p = sp.min_p orelse 0.0;
    const do_m: u32 = if (min_p > 0.0) 1 else 0;
    const lmp: f32 = if (do_m != 0) @log(@max(min_p, 1e-38)) else -std.math.inf(f32);

    const fparams_v = [_]f32{ inv_t, sp.top_p, lmp };
    const fparams = mlx.mlx_array_new_data(&fparams_v, &[_]c_int{3}, 1, .float32);
    defer _ = mlx.mlx_array_free(fparams);

    const uparams_v = [_]u32{ sp.top_k, do_m, draft_q_rows, @intCast(rows) };
    const uparams = mlx.mlx_array_new_data(&uparams_v, &[_]c_int{4}, 1, .uint32);
    defer _ = mlx.mlx_array_free(uparams);

    const dids = mlx.mlx_array_new_data(draft_ids.ptr, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(dids);

    const key_arr = mlx.mlx_array_new_data(@ptrCast(keys.ptr), &[_]c_int{rows * 6}, 1, .uint32);
    defer _ = mlx.mlx_array_free(key_arr);

    if (kernel == null) {
        const names_in = [_][*:0]const u8{ "v_logits", "d_logits", "draft_ids", "fparams", "uparams", "keys" };
        const names_out = [_][*:0]const u8{"out"};
        const in_n = mlx.mlx_vector_string_new_data(&names_in, names_in.len);
        defer _ = mlx.mlx_vector_string_free(in_n);
        const out_n = mlx.mlx_vector_string_new_data(&names_out, names_out.len);
        defer _ = mlx.mlx_vector_string_free(out_n);
        const k = mlx.mlx_fast_metal_kernel_new("msv_gumbel_reject", in_n, out_n, SOURCE, HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        kernel = k;
    }

    const inputs = [_]mlx.mlx_array{ v_flat, d_in, dids, fparams, uparams, key_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kernel.?, in_vec, try config(.{ .rows = rows, .vocab = vocab, .dtype = dtype }), s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}

/// Single-kernel 1-row GPU Gumbel-Max sample for `logits` `[1, V]`, returning `[1]` uint32 (lazy).
pub fn sample1Row(logits: mlx.mlx_array, sp: SamplingParams, k0: u32, k1: u32, s: mlx.mlx_stream) !mlx.mlx_array {
    const draft_ids = [_]u32{0};
    const keys = [_][6]u32{.{ 0, 0, 0, 0, k0, k1 }};
    const out = try reject(logits, null, &draft_ids, 0, sp, &keys, s);
    defer _ = mlx.mlx_array_free(out);
    var tok2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tok2d);
    try mlx.check(mlx.mlx_slice(&tok2d, out, &[_]c_int{ 0, 1 }, 2, &[_]c_int{ 1, 2 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    var tok = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&tok, tok2d, &[_]c_int{1}, 1, s));
    return tok;
}

// ── Host reference for differential testing ──

fn mix32(h_in: u32) u32 {
    var h = h_in;
    h ^= h >> 16;
    h *%= 0x7FEB352D;
    h ^= h >> 15;
    h *%= 0x846CA68B;
    h ^= h >> 16;
    return h;
}

fn drawGumbel(id: u32, k0: u32, k1: u32) f32 {
    const h = mix32(mix32(id *% 0x9E3779B1 +% k0) +% k1);
    const u: f32 = (@as(f32, @floatFromInt(h >> 9)) + 0.5) * 1.1920928955078125e-7;
    return -@log(-@log(u));
}

fn drawUnif(k0: u32, k1: u32) f32 {
    const h = mix32(mix32(k0) +% k1);
    return (@as(f32, @floatFromInt(h >> 9)) + 0.5) * 1.1920928955078125e-7;
}

fn drawVal(x: f32) f32 {
    return if (std.math.isNan(x)) -std.math.inf(f32) else @min(x, std.math.floatMax(f32));
}

pub const RowVerdict = struct { accept: u32, tok: u32 };

/// Exact CPU reference for one row of `msv_gumbel_reject` (point-mass or bonus row).
pub fn cpuReferencePointMass(
    allocator: std.mem.Allocator,
    logits: []const f32,
    d_id: u32,
    is_point_mass: bool,
    sp: SamplingParams,
    bk0: u32,
    bk1: u32,
) !RowVerdict {
    const V = logits.len;
    const inv_t: f32 = 1.0 / @max(sp.temperature, 1e-6);
    const min_p = sp.min_p orelse 0.0;
    const lmp: f32 = if (min_p > 0.0) @log(@max(min_p, 1e-38)) else -std.math.inf(f32);

    const Item = struct { v: f32, id: u32 };
    const items = try allocator.alloc(Item, V);
    defer allocator.free(items);
    var m: f32 = -std.math.inf(f32);
    for (logits, 0..) |x, i| {
        const v = drawVal(x * inv_t);
        items[i] = .{ .v = v, .id = @intCast(i) };
        if (v > m) m = v;
    }
    if (!(m > -std.math.inf(f32))) {
        return .{ .accept = if (is_point_mass and d_id == 0) 1 else 0, .tok = 0 };
    }
    std.mem.sort(Item, items, {}, struct {
        fn lt(_: void, a: Item, b: Item) bool {
            if (a.v != b.v) return a.v > b.v;
            return a.id < b.id;
        }
    }.lt);

    const k_lim: usize = if (sp.top_k > 0 and sp.top_k < V) sp.top_k else V;
    var z_k: f64 = 0;
    for (items[0..k_lim]) |it| {
        if (it.v > -std.math.inf(f32)) z_k += @exp(@as(f64, it.v - m));
    }
    const p_lim: f64 = @as(f64, @max(sp.top_p, 1.17549435e-38)) * z_k;

    var above: f64 = 0;
    var best_s: f32 = -std.math.inf(f32);
    var best_id: u32 = items[0].id;
    for (items[0..k_lim], 0..) |it, rank| {
        if (!(it.v > -std.math.inf(f32))) break;
        const keep = (rank == 0) or ((sp.top_p >= 1.0 or above < p_lim) and (min_p <= 0.0 or it.v - m >= lmp));
        if (keep) {
            const s = (it.v - m) + drawGumbel(it.id, bk0, bk1);
            if (s > best_s or (s == best_s and it.id < best_id)) {
                best_s = s;
                best_id = it.id;
            }
        }
        above += @exp(@as(f64, it.v - m));
    }
    return .{ .accept = if (is_point_mass and best_id == d_id) 1 else 0, .tok = best_id };
}

const testing = std.testing;

test "gumbel_reject: V=129280 temp=1.0 top_p=0.95 top_k=0 route-1/route-2/suppress/bonus zero stray id=0" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const alloc = testing.allocator;
    const s = mlx.gpuStream();
    const V: usize = 129_280;
    const rows: usize = 4; // row 0: peaked (route-1), row 1: high-entropy (route-2), row 2: suppressed id=0, row 3: bonus

    const logits = try alloc.alloc(f32, rows * V);
    defer alloc.free(logits);

    // Row 0: peaked distribution (route-1 shortlist), id=0 is low
    for (0..V) |i| logits[i] = -12.0;
    logits[42] = 8.0;
    logits[1001] = 7.5;
    logits[77777] = 7.2;
    logits[129279] = 6.9;

    // Row 1: high-entropy flat-ish distribution (forces route-2 radix descent), id=0 is -10
    const r1 = logits[V .. 2 * V];
    for (0..V) |i| {
        const f: f32 = @floatFromInt(i % 251);
        r1[i] = -0.01 * f;
    }
    r1[0] = -10.0;

    // Row 2: suppressed id=0 (-inf) with moderate entropy
    const r2 = logits[2 * V .. 3 * V];
    for (0..V) |i| r2[i] = if (i % 64 == 0) 2.0 else -6.0;
    r2[0] = -std.math.inf(f32);

    // Row 3 (bonus): peaked at high id
    const r3 = logits[3 * V .. 4 * V];
    for (0..V) |i| r3[i] = -8.0;
    r3[123456] = 10.0;
    r3[65432] = 9.0;

    const v_arr = mlx.mlx_array_new_data(logits.ptr, &[_]c_int{ @intCast(rows), @intCast(V) }, 2, .float32);
    defer _ = mlx.mlx_array_free(v_arr);

    const draft_ids = [_]u32{ 42, 500, 64, 0 };
    const keys = [_][6]u32{
        .{ 11, 22, 33, 44, 55, 66 },
        .{ 101, 202, 303, 404, 505, 606 },
        .{ 1001, 2002, 3003, 4004, 5005, 6006 },
        .{ 77, 88, 99, 111, 222, 333 },
    };
    const sp: SamplingParams = .{ .temperature = 1.0, .top_p = 0.95, .top_k = 0 };

    const out = try reject(v_arr, null, &draft_ids, 0, sp, &keys, s);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    const got = mlx.mlx_array_data_uint32(out) orelse return error.MlxArrayDataNull;

    for (0..rows) |r| {
        const ref = try cpuReferencePointMass(
            alloc,
            logits[r * V .. (r + 1) * V],
            draft_ids[r],
            r + 1 < rows,
            sp,
            keys[r][4],
            keys[r][5],
        );
        const got_acc = got[r * 2 + 0];
        const got_tok = got[r * 2 + 1];
        try testing.expect(got_tok != 0);
        try testing.expectEqual(ref.accept, got_acc);
        try testing.expectEqual(ref.tok, got_tok);
    }
}

test "gumbel_reject: 23-bit Gumbel uniform endpoints stay strictly in (0, 1)" {
    const u_min: f32 = (@as(f32, @floatFromInt(@as(u32, 0) >> 9)) + 0.5) * 1.1920928955078125e-7;
    const u_max: f32 = (@as(f32, @floatFromInt(@as(u32, 0xFFFF_FFFF) >> 9)) + 0.5) * 1.1920928955078125e-7;
    try testing.expect(u_min > 0.0 and u_min < 1.0);
    try testing.expect(u_max > 0.0 and u_max < 1.0);
    try testing.expect(std.math.isFinite(-@log(-@log(u_min))));
    try testing.expect(std.math.isFinite(-@log(-@log(u_max))));
}

test "gumbel_reject: route-2 flat vocab V=2048 top_p=0 keeps only token 0" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const alloc = testing.allocator;
    const s = mlx.gpuStream();
    const V: usize = 2048;
    const logits = try alloc.alloc(f32, V);
    defer alloc.free(logits);
    @memset(logits, 0.0);
    const v_arr = mlx.mlx_array_new_data(logits.ptr, &[_]c_int{ 1, @intCast(V) }, 2, .float32);
    defer _ = mlx.mlx_array_free(v_arr);
    const sp: SamplingParams = .{ .temperature = 1.0, .top_p = 0.0, .top_k = 0 };
    for (0..8) |trial| {
        const k0: u32 = @intCast(100 + trial * 17);
        const k1: u32 = @intCast(900 + trial * 31);
        const out = try sample1Row(v_arr, sp, k0, k1, s);
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        const got = mlx.mlx_array_data_uint32(out) orelse return error.MlxArrayDataNull;
        try testing.expectEqual(@as(u32, 0), got[0]);
    }
}

test "gumbel_reject: large logit offset preserves Gumbel noise" {
    const sp: SamplingParams = .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0 };
    const zero = [_]f32{ 0.0, 0.0 };
    const big = [_]f32{ 1e8, 1e8 };
    const ref0 = try cpuReferencePointMass(testing.allocator, &zero, 0, false, sp, 0, 77);
    const ref1 = try cpuReferencePointMass(testing.allocator, &big, 0, false, sp, 0, 77);
    try testing.expectEqual(ref0.tok, ref1.tok);
    if (mlx.metalKernelsAvailable() and !mlx.noGpuBackend() and !mlx.virtualGpu()) {
        const s = mlx.gpuStream();
        const a0 = mlx.mlx_array_new_data(&zero, &[_]c_int{ 1, 2 }, 2, .float32);
        defer _ = mlx.mlx_array_free(a0);
        const a1 = mlx.mlx_array_new_data(&big, &[_]c_int{ 1, 2 }, 2, .float32);
        defer _ = mlx.mlx_array_free(a1);
        const o0 = try sample1Row(a0, sp, 0, 77, s);
        defer _ = mlx.mlx_array_free(o0);
        const o1 = try sample1Row(a1, sp, 0, 77, s);
        defer _ = mlx.mlx_array_free(o1);
        try mlx.check(mlx.mlx_array_eval(o0));
        try mlx.check(mlx.mlx_array_eval(o1));
        const p0 = mlx.mlx_array_data_uint32(o0) orelse return error.MlxArrayDataNull;
        const p1 = mlx.mlx_array_data_uint32(o1) orelse return error.MlxArrayDataNull;
        try testing.expectEqual(ref0.tok, p0[0]);
        try testing.expectEqual(ref0.tok, p1[0]);
    }
}
