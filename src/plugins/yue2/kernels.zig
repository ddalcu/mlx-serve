//! Fused Metal kernels for YuE2: batched rotate-half QKV split + per-head RMSNorm + RoPE + transpose.
//! Serves AR prefill (`B=1, L>1`), AR decode (`B=1, L=1`), batched CFG decode (`B=2, L=1` with
//! distinct per-branch KV offsets), and the NAR bidirectional canvas (`B=1, L=frames+2, offset=ar_len`).

const std = @import("std");
const kernelSource = @import("../../mlx/kernels.zig").source;
const mlx = @import("../../mlx/ffi.zig");

const S = mlx.mlx_stream;

pub const QKV_ROPE_SOURCE = kernelSource("plugins/yue2/kernels/qkv_rope.metal");
pub const SAMPLE_CHUNKS_SOURCE = kernelSource("plugins/yue2/kernels/sample_chunks.metal");
pub const SAMPLE_PICK_SOURCE = kernelSource("plugins/yue2/kernels/sample_pick.metal");

var qkv_rope_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sample_chunks_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sample_pick_kernel: ?mlx.mlx_fast_metal_kernel = null;

const QkvCfgKey = struct { b: c_int, l: c_int, heads: c_int, kv_heads: c_int, dt: mlx.mlx_dtype };
var qkv_cfgs: [4]struct { cfg: ?mlx.mlx_fast_metal_kernel_config = null, key: QkvCfgKey = std.mem.zeroes(QkvCfgKey) } = .{ .{}, .{}, .{}, .{} };
var qkv_cfg_next: usize = 0;

const ChunksCfgKey = struct { dt: mlx.mlx_dtype };
var chunks_cfgs: [3]struct { cfg: ?mlx.mlx_fast_metal_kernel_config = null, key: ChunksCfgKey = std.mem.zeroes(ChunksCfgKey) } = .{ .{}, .{}, .{} };
var chunks_cfg_next: usize = 0;

const PickCfgKey = struct { w: c_int };
var pick_cfgs: [4]struct { cfg: ?mlx.mlx_fast_metal_kernel_config = null, key: PickCfgKey = std.mem.zeroes(PickCfgKey) } = .{ .{}, .{}, .{}, .{} };
var pick_cfg_next: usize = 0;

pub const QkvHeads = struct { q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array };
pub const SampleOut = struct { global_tok: mlx.mlx_array, next_hist: mlx.mlx_array };
pub const SampleCfg = struct {
    inv_temp: f32,
    rep_pen: f32,
    top_p: f32,
    u_draw: f32,
    top_k: i32,
    top_p_floor: i32,
    slot: i32,
    end_local: i32,
    mask_end: bool,
    abc_lo: i32,
    abc_hi: i32,
    base_id: i32,
};

/// Precomputed rotate-half inverse frequencies `[64]` f32 for `head_dim = 128` and `theta`.
pub fn makeInvFreq(theta: f32, s: S) !mlx.mlx_array {
    var freqs: [64]f32 = undefined;
    for (0..64) |i| {
        const exp_val = -@as(f64, @floatFromInt(2 * i)) / 128.0;
        freqs[i] = @floatCast(std.math.pow(f64, @as(f64, theta), exp_val));
    }
    const shape = [_]c_int{64};
    const arr = mlx.mlx_array_new_data(&freqs, &shape, 1, .float32);
    errdefer _ = mlx.mlx_array_free(arr);
    try mlx.check(mlx.mlx_array_eval(arr));
    _ = s;
    return arr;
}

/// Fused QKV split + per-head RMSNorm + rotate-half RoPE (with per-batch `offsets [B]` i32) +
/// transpose into heads-major `q [B, H, L, 128]`, `k [B, KV, L, 128]`, `v [B, KV, L, 128]`.
/// `y` is `[B, L, (H + 2*KV) * 128]` in bf16 or f16; `inv_freq` is `[64]` f32. Null if ineligible.
pub fn qkvRope(
    y: mlx.mlx_array,
    qn: mlx.mlx_array,
    kn: mlx.mlx_array,
    inv_freq: mlx.mlx_array,
    offsets: mlx.mlx_array,
    heads: c_int,
    kv_heads: c_int,
    eps: f32,
    s: S,
) !?QkvHeads {
    if (!mlx.streamIsGpu(s)) return null;
    const sh = mlx.getShape(y);
    if (sh.len != 3 or sh[0] <= 0 or sh[1] <= 0 or sh[2] != (heads + 2 * kv_heads) * 128) return null;
    const dt = mlx.mlx_array_dtype(y);
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(qn) != dt or mlx.mlx_array_dtype(kn) != dt) return null;
    if (mlx.mlx_array_dtype(inv_freq) != .float32 or mlx.mlx_array_dtype(offsets) != .int32) return null;
    const osh = mlx.getShape(offsets);
    if (osh.len != 1 or osh[0] != sh[0]) return null;

    if (qkv_rope_kernel == null) {
        const ins = [_][*:0]const u8{ "y", "qn", "kn", "inv_freq", "offsets", "eps" };
        const outs = [_][*:0]const u8{ "q", "k", "vo" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const kk = mlx.mlx_fast_metal_kernel_new("msv_yue2_qkv_rope", iv, ov, QKV_ROPE_SOURCE, "", true, false);
        if (kk.ctx == null) return error.MetalKernelCompileFailed;
        qkv_rope_kernel = kk;
    }

    const b = sh[0];
    const l = sh[1];
    const slots = heads + 2 * kv_heads;
    const key = QkvCfgKey{ .b = b, .l = l, .heads = heads, .kv_heads = kv_heads, .dt = dt };
    const cfg = for (&qkv_cfgs) |*c| {
        if (c.cfg != null and std.meta.eql(c.key, key)) break c.cfg.?;
    } else blk: {
        const slot_c = &qkv_cfgs[qkv_cfg_next];
        qkv_cfg_next = (qkv_cfg_next + 1) % qkv_cfgs.len;
        if (slot_c.cfg) |old| _ = mlx.mlx_fast_metal_kernel_config_free(old);
        slot_c.cfg = null;
        const nc = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(nc);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(nc, &[_]c_int{ b, heads, l, 128 }, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(nc, &[_]c_int{ b, kv_heads, l, 128 }, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(nc, &[_]c_int{ b, kv_heads, l, 128 }, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(nc, 256 * @divTrunc(slots + 7, 8), l, b));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(nc, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(nc, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(nc, "H", heads));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(nc, "KV", kv_heads));
        slot_c.cfg = nc;
        slot_c.key = key;
        break :blk nc;
    };

    const eps_a = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(eps_a);
    const ins = [_]mlx.mlx_array{ y, qn, kn, inv_freq, offsets, eps_a };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, qkv_rope_kernel.?, iv, cfg, s));
    var r: [3]mlx.mlx_array = undefined;
    for (&r, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, ov, i));
    }
    return .{ .q = r[0], .k = r[1], .v = r[2] };
}

/// Two-stage parallel GPU top-k + repetition-penalty + nucleus draw over 1-D `logits [V]`
/// (32 TGs x 256 threads zero-atomic strided chunk top-16 -> 1 TG bitonic sort 512 + draw),
/// returning `global_tok [1]` i32 and updated `next_hist [W]` i32. Null outside `W <= 128`, `top_k <= 128`.
pub fn sample(logits: mlx.mlx_array, hist: mlx.mlx_array, scfg: SampleCfg, s: S) !?SampleOut {
    if (!mlx.streamIsGpu(s)) return null;
    const lsh = mlx.getShape(logits);
    const hsh = mlx.getShape(hist);
    if (lsh.len != 1 or lsh[0] <= 0 or hsh.len != 1 or hsh[0] <= 0 or hsh[0] > 128) return null;
    if (scfg.top_k < 1 or scfg.top_k > 128 or scfg.slot < 0 or scfg.slot >= hsh[0]) return null;
    const dt = mlx.mlx_array_dtype(logits);
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return null;
    if (mlx.mlx_array_dtype(hist) != .int32) return null;

    if (sample_chunks_kernel == null) {
        const ins = [_][*:0]const u8{ "logits", "hist", "fparams", "iparams" };
        const outs = [_][*:0]const u8{ "cand_v", "cand_id" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const kk = mlx.mlx_fast_metal_kernel_new("msv_yue2_sample_chunks", iv, ov, SAMPLE_CHUNKS_SOURCE, "", true, false);
        if (kk.ctx == null) return error.MetalKernelCompileFailed;
        sample_chunks_kernel = kk;
    }
    if (sample_pick_kernel == null) {
        const ins = [_][*:0]const u8{ "cand_v", "cand_id", "hist", "fparams", "iparams" };
        const outs = [_][*:0]const u8{ "global_tok", "next_hist" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const kk = mlx.mlx_fast_metal_kernel_new("msv_yue2_sample_pick", iv, ov, SAMPLE_PICK_SOURCE, "", true, false);
        if (kk.ctx == null) return error.MetalKernelCompileFailed;
        sample_pick_kernel = kk;
    }

    const fdata = [_]f32{ scfg.inv_temp, scfg.rep_pen, scfg.top_p, scfg.u_draw };
    const idata = [_]i32{
        @min(scfg.top_k, @as(i32, @intCast(lsh[0]))),
        scfg.top_p_floor,
        scfg.slot,
        scfg.end_local,
        if (scfg.mask_end) 1 else 0,
        scfg.abc_lo,
        scfg.abc_hi,
        scfg.base_id,
    };
    const fp = mlx.mlx_array_new_data(&fdata, &[_]c_int{4}, 1, .float32);
    defer _ = mlx.mlx_array_free(fp);
    const ip = mlx.mlx_array_new_data(&idata, &[_]c_int{8}, 1, .int32);
    defer _ = mlx.mlx_array_free(ip);

    // Stage 1: 32 threadgroups x 256 threads -> 512 (val, id) candidates.
    const c1_key = ChunksCfgKey{ .dt = dt };
    const cfg1 = for (&chunks_cfgs) |*c| {
        if (c.cfg != null and std.meta.eql(c.key, c1_key)) break c.cfg.?;
    } else blk: {
        const sc = &chunks_cfgs[chunks_cfg_next];
        chunks_cfg_next = (chunks_cfg_next + 1) % chunks_cfgs.len;
        if (sc.cfg) |old| _ = mlx.mlx_fast_metal_kernel_config_free(old);
        sc.cfg = null;
        const nc = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(nc);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(nc, &[_]c_int{512}, 1, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(nc, &[_]c_int{512}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(nc, 256 * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(nc, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(nc, "T", dt));
        sc.cfg = nc;
        sc.key = c1_key;
        break :blk nc;
    };

    const ins1 = [_]mlx.mlx_array{ logits, hist, fp, ip };
    const iv1 = mlx.mlx_vector_array_new_data(&ins1, ins1.len);
    defer _ = mlx.mlx_vector_array_free(iv1);
    var ov1 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov1);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov1, sample_chunks_kernel.?, iv1, cfg1, s));
    var cand_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_v);
    var cand_id = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_id);
    try mlx.check(mlx.mlx_vector_array_get(&cand_v, ov1, 0));
    try mlx.check(mlx.mlx_vector_array_get(&cand_id, ov1, 1));

    // Stage 2: 1 threadgroup sorts 512 candidates, applies softmax+nucleus+draw, updates hist.
    const c2_key = PickCfgKey{ .w = hsh[0] };
    const cfg2 = for (&pick_cfgs) |*c| {
        if (c.cfg != null and std.meta.eql(c.key, c2_key)) break c.cfg.?;
    } else blk: {
        const sc = &pick_cfgs[pick_cfg_next];
        pick_cfg_next = (pick_cfg_next + 1) % pick_cfgs.len;
        if (sc.cfg) |old| _ = mlx.mlx_fast_metal_kernel_config_free(old);
        sc.cfg = null;
        const nc = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(nc);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(nc, &[_]c_int{1}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(nc, &[_]c_int{hsh[0]}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(nc, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(nc, 256, 1, 1));
        sc.cfg = nc;
        sc.key = c2_key;
        break :blk nc;
    };

    const ins2 = [_]mlx.mlx_array{ cand_v, cand_id, hist, fp, ip };
    const iv2 = mlx.mlx_vector_array_new_data(&ins2, ins2.len);
    defer _ = mlx.mlx_vector_array_free(iv2);
    var ov2 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov2);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov2, sample_pick_kernel.?, iv2, cfg2, s));
    var r: [2]mlx.mlx_array = undefined;
    for (&r, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, ov2, i));
    }
    return .{ .global_tok = r[0], .next_hist = r[1] };
}

// ── tests ──

const testing = std.testing;
const ops = @import("../../mlx/ops.zig");

test "yue2 qkvRope: batched offsets (B=2, L=1) and canvas (B=1, L=37, offset=500) match MLX rmsNorm + rope" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = ops.Graph.init(testing.allocator, s);
    defer g.deinit();
    const heads: c_int = 16;
    const kv: c_int = 8;
    const theta: f32 = 1e6;
    const eps: f32 = 1e-6;
    const inv_freq = try g.adopt(try makeInvFreq(theta, s));
    const qn = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{128}, 1, .float32, 1.0, 0.1, try g.call(mlx.mlx_random_key, .{1}) }), .bfloat16);
    const kn = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{128}, 1, .float32, 1.0, 0.1, try g.call(mlx.mlx_random_key, .{2}) }), .bfloat16);

    // Case 1: NAR canvas (B=1, L=37, offset=500).
    const y1 = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, 37, (heads + 2 * kv) * 128 }, 3, .float32, 0, 1.0, try g.call(mlx.mlx_random_key, .{3}) }), .bfloat16);
    const off1 = try g.fromSlice(i32, &.{500}, &.{1});
    const got1 = (try qkvRope(y1, qn, kn, inv_freq, off1, heads, kv, eps, s)).?;
    const gq1 = try g.adopt(got1.q);
    const gk1 = try g.adopt(got1.k);
    const gv1 = try g.adopt(got1.v);

    const q_raw = try g.sliceAxis(y1, 2, 0, heads * 128);
    const k_raw = try g.sliceAxis(y1, 2, heads * 128, (heads + kv) * 128);
    const v_raw = try g.sliceAxis(y1, 2, (heads + kv) * 128, (heads + 2 * kv) * 128);
    const rq1 = try g.rope(try g.rmsNorm(try g.splitHeads(q_raw, heads, 128), qn, eps), 128, theta, 500);
    const rk1 = try g.rope(try g.rmsNorm(try g.splitHeads(k_raw, kv, 128), kn, eps), 128, theta, 500);
    const rv1 = try g.splitHeads(v_raw, kv, 128);
    for ([_]ops.Array{ gq1, gk1, gv1 }, [_]ops.Array{ rq1, rk1, rv1 }) |a, b| {
        const d = try g.call(mlx.mlx_max, .{ try g.abs(try g.sub(try g.astype(a, .float32), try g.astype(b, .float32))), false });
        try ops.eval(d);
        var val: f32 = 0;
        try mlx.check(mlx.mlx_array_item_float32(&val, d));
        try testing.expect(val < 0.05);
    }

    // Case 2: Batched CFG decode (B=2, L=1, offsets=[412, 87]).
    const y2 = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 2, 1, (heads + 2 * kv) * 128 }, 3, .float32, 0, 1.0, try g.call(mlx.mlx_random_key, .{4}) }), .bfloat16);
    const off2 = try g.fromSlice(i32, &.{ 412, 87 }, &.{2});
    const got2 = (try qkvRope(y2, qn, kn, inv_freq, off2, heads, kv, eps, s)).?;
    const gq2 = try g.adopt(got2.q);
    const gk2 = try g.adopt(got2.k);
    _ = try g.adopt(got2.v);
    for ([_]c_int{ 0, 1 }, [_]c_int{ 412, 87 }) |bi, off| {
        const row = try g.sliceAxis(y2, 0, bi, bi + 1);
        const qr = try g.rope(try g.rmsNorm(try g.splitHeads(try g.sliceAxis(row, 2, 0, heads * 128), heads, 128), qn, eps), 128, theta, off);
        const kr = try g.rope(try g.rmsNorm(try g.splitHeads(try g.sliceAxis(row, 2, heads * 128, (heads + kv) * 128), kv, 128), kn, eps), 128, theta, off);
        const dq = try g.call(mlx.mlx_max, .{ try g.abs(try g.sub(try g.astype(try g.sliceAxis(gq2, 0, bi, bi + 1), .float32), try g.astype(qr, .float32))), false });
        const dk = try g.call(mlx.mlx_max, .{ try g.abs(try g.sub(try g.astype(try g.sliceAxis(gk2, 0, bi, bi + 1), .float32), try g.astype(kr, .float32))), false });
        try ops.eval(dq);
        try ops.eval(dk);
        var vq: f32 = 0;
        var vk: f32 = 0;
        try mlx.check(mlx.mlx_array_item_float32(&vq, dq));
        try mlx.check(mlx.mlx_array_item_float32(&vk, dk));
        try testing.expect(vq < 0.05 and vk < 0.05);
    }
}
