//! QSA attention for ONE decode token over dense bf16 KV: the indexer's sorted block picks go
//! straight to a split pass and a merge pass, with no mask, gather or SDPA between them.
//!
//! Split pass: a simdgroup owns one q head and `CH` of the visible keys, eight keys at a time with
//! the head dim spread over the lanes. The eight partial dots reduce in one butterfly that leaves
//! key `lane >> 2` on lanes `4k..4k+3` (9 shuffles, not 8 x 5). More heads per simdgroup lose to
//! register pressure.
const std = @import("std");
const builtin = @import("builtin");
const kernelSource = @import("../../../../mlx/kernels.zig").source;
const mlx = @import("../../../../mlx/ffi.zig");

const CH: c_int = 32; // visible keys per simdgroup, a multiple of 8 and of RATIO
const BD: c_int = 256;
/// Max draft rows past `dead_end` that `attendPlaced` serves; wider placements decline to the mask arm.
pub const MAX_PLACED_PAST_DEAD: c_int = 16;

pub const HEADER = kernelSource("kernels/attention/qsa_decode_header.metal");

pub const PARTS_SOURCE = kernelSource("kernels/attention/qsa_decode_parts.metal");

pub const PARTS_PAGED_SOURCE = kernelSource("kernels/attention/qsa_decode_parts_paged.metal");
// One threadgroup a head. An empty split writes l = 0, the skip flag.
pub const MERGE_SOURCE = kernelSource("kernels/attention/qsa_decode_merge.metal");

var parts_kernel: ?mlx.mlx_fast_metal_kernel = null;
var merge_kernel: ?mlx.mlx_fast_metal_kernel = null;
var zero_place_arr: ?mlx.mlx_array = null;
var parts_paged_kernel: ?mlx.mlx_fast_metal_kernel = null;

const PagedKey = struct { hq: c_int, hk: c_int, q_len: c_int, kb: c_int, ratio: c_int, ns: c_int, use_lut: c_int, has_recent: c_int };
const PagedCfgs = struct { key: PagedKey, parts: mlx.mlx_fast_metal_kernel_config, merge: mlx.mlx_fast_metal_kernel_config };
var paged_cfgs: [64]?PagedCfgs = @splat(null);
var paged_cfgs_next: usize = 0;

const Key = struct { hq: c_int, hk: c_int, kb: c_int, ratio: c_int, ns: c_int, placed: c_int };
const Cfgs = struct { key: Key, parts: mlx.mlx_fast_metal_kernel_config, merge: mlx.mlx_fast_metal_kernel_config };
var decode_cfgs: [8]?Cfgs = @splat(null);
var decode_cfgs_next: usize = 0;

fn newKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    // K/V are cache views: the kernel reads their strides.
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, HEADER, false, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn configsFor(key: Key) !Cfgs {
    for (decode_cfgs) |slot| if (slot) |c| {
        if (std.meta.eql(c.key, key)) return c;
    };
    const ns = key.ns;
    const gqa = @divExact(key.hq, key.hk);
    const parts = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(parts);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(parts, &[_]c_int{ key.hq, key.ns, BD }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(parts, &[_]c_int{ key.hq, key.ns, 2 }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(parts, key.ns * gqa * 32, key.hk, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(parts, gqa * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(parts, "T", .bfloat16));
    inline for (.{ .{ "GQA", gqa }, .{ "KB", key.kb }, .{ "RATIO", key.ratio }, .{ "CH", CH }, .{ "NS", ns }, .{ "PLACED", key.placed } }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(parts, kv[0], kv[1]));
    }
    const merge = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(merge);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(merge, &[_]c_int{ 1, key.hq, 1, BD }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(merge, BD * key.hq, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(merge, BD, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(merge, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(merge, "NS", ns));
    const idx = decode_cfgs_next % decode_cfgs.len;
    decode_cfgs_next +%= 1;
    if (decode_cfgs[idx]) |old| {
        _ = mlx.mlx_fast_metal_kernel_config_free(old.parts);
        _ = mlx.mlx_fast_metal_kernel_config_free(old.merge);
    }
    const built: Cfgs = .{ .key = key, .parts = parts, .merge = merge };
    decode_cfgs[idx] = built;
    return built;
}

fn pagedConfigsFor(key: PagedKey) !PagedCfgs {
    for (paged_cfgs) |maybe_c| {
        if (maybe_c) |c| {
            if (std.meta.eql(c.key, key)) return c;
        }
    }
    const gqa = @divExact(key.hq, key.hk);
    const parts = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(parts);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(parts, &[_]c_int{ key.hq * key.q_len, key.ns, BD }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(parts, &[_]c_int{ key.hq * key.q_len, key.ns, 2 }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(parts, key.ns * gqa * 32, key.hk, key.q_len));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(parts, gqa * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(parts, "T", .bfloat16));
    inline for (.{
        .{ "GQA", gqa },
        .{ "KB", key.kb },
        .{ "RATIO", key.ratio },
        .{ "CH", CH },
        .{ "NS", key.ns },
        .{ "USE_LUT", key.use_lut },
        .{ "HAS_RECENT", key.has_recent },
    }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(parts, kv[0], kv[1]));
    }
    const merge = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(merge);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(merge, &[_]c_int{ 1, key.hq, key.q_len, BD }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(merge, BD * key.hq * key.q_len, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(merge, BD, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(merge, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(merge, "NS", key.ns));
    const slot = paged_cfgs_next;
    paged_cfgs_next = (paged_cfgs_next + 1) % paged_cfgs.len;
    if (paged_cfgs[slot]) |old| {
        _ = mlx.mlx_fast_metal_kernel_config_free(old.parts);
        _ = mlx.mlx_fast_metal_kernel_config_free(old.merge);
    }
    paged_cfgs[slot] = .{ .key = key, .parts = parts, .merge = merge };
    return paged_cfgs[slot].?;
}

/// `[1, Hq, 1, 256]` bf16 attention of one query row `q` over the keys `blocks` `[1, 1, kb]` int32
/// selects (RATIO tokens each) plus the incomplete tail; `k`/`v` are the dense cache views
/// `[1, Hk, kv, 256]`. Null when the geometry is outside the kernel's set (the caller keeps its arm).
pub fn attend(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, blocks: mlx.mlx_array, ratio: c_int, attn_scale: f32) !?mlx.mlx_array {
    return attendInner(s, q, k, v, blocks, ratio, attn_scale, null, 0, 0);
}

/// Placed MTP-head twin of `attend`: excludes dead history rows `[live_end, dead_end)` from the
/// tail while attending the `blocks` picked below `floor(live_end / ratio)` plus live tail rows.
/// `max_dead` bounds `dead_end - live_end` (e.g. `mtp.MAX_DEPTH`) so the split count covers the
/// full tail `(ratio - 1) + max_dead + (kv - dead_end)` for any supported `ratio`.
pub fn attendPlaced(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, blocks: mlx.mlx_array, ratio: c_int, attn_scale: f32, live_end: mlx.mlx_array, dead_end: c_int, max_dead: c_int) !?mlx.mlx_array {
    return attendInner(s, q, k, v, blocks, ratio, attn_scale, live_end, dead_end, max_dead);
}

/// Split count for placed decode with `kb` picks of `ratio` keys and up to `max_dead` dead rows.
pub fn placedSplits(kb: c_int, ratio: c_int, max_dead: c_int) c_int {
    const max_tail = (ratio - 1) + max_dead + MAX_PLACED_PAST_DEAD;
    return @divTrunc(kb * ratio + max_tail + CH - 1, CH);
}

fn attendInner(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, blocks: mlx.mlx_array, ratio: c_int, attn_scale: f32, live_end_opt: ?mlx.mlx_array, dead_end: c_int, max_dead: c_int) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or q.ctx == null or k.ctx == null or v.ctx == null or blocks.ctx == null) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(blocks) != 3) return null;
    if (mlx.mlx_array_dtype(q) != .bfloat16 or mlx.mlx_array_dtype(k) != .bfloat16 or mlx.mlx_array_dtype(v) != .bfloat16) return null;
    if (mlx.mlx_array_dtype(blocks) != .int32) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const bs = mlx.getShape(blocks);
    if (!std.mem.eql(c_int, ks, mlx.getShape(v))) return null;
    if (qs[0] != 1 or qs[2] != 1 or qs[3] != BD or ks[0] != 1 or ks[3] != BD or bs[0] != 1 or bs[1] != 1) return null;
    const hq = qs[1];
    const hk = ks[1];
    // An input under 8 elements binds in `constant` space, where the kernel's `device int*` fails to compile.
    if (hk <= 0 or ratio <= 0 or bs[2] < 8 or @rem(hq, hk) != 0 or @divTrunc(hq, hk) > 32 or @rem(CH, ratio) != 0) return null;

    var owned_place: ?mlx.mlx_array = null;
    defer if (owned_place) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    const placed: c_int = if (live_end_opt != null) 1 else 0;
    var ns: c_int = @divTrunc(bs[2] * ratio + ratio - 1 + CH - 1, CH);
    var place_arg: mlx.mlx_array = undefined;
    if (live_end_opt) |le| {
        if (le.ctx == null or dead_end <= 0 or dead_end > ks[2] or max_dead < 0) return null;
        if (ks[2] - dead_end > MAX_PLACED_PAST_DEAD) return null;
        ns = placedSplits(bs[2], ratio, max_dead);
        var le1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(le1);
        try mlx.check(mlx.mlx_reshape(&le1, le, &[_]c_int{1}, 1, s));
        var le_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(le_i32);
        try mlx.check(mlx.mlx_astype(&le_i32, le1, .int32, s));
        const de_data = [_]i32{@intCast(dead_end)};
        const de1 = mlx.mlx_array_new_data(&de_data, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(de1);
        const parts_p = [_]mlx.mlx_array{ le_i32, de1 };
        const pvec = mlx.mlx_vector_array_new_data(&parts_p, 2);
        defer _ = mlx.mlx_vector_array_free(pvec);
        var cat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, pvec, 0, s));
        owned_place = cat;
        place_arg = cat;
    } else {
        if (zero_place_arr == null) {
            const z = [_]i32{ 0, 0 };
            zero_place_arr = mlx.mlx_array_new_data(&z, &[_]c_int{2}, 1, .int32);
        }
        place_arg = zero_place_arr.?;
    }

    var q_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_c);
    try mlx.check(mlx.mlx_contiguous(&q_c, q, false, s));
    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    try mlx.check(mlx.mlx_contiguous(&b_c, blocks, false, s));

    if (parts_kernel == null) {
        parts_kernel = try newKernel("msv_qsa_dec_parts", &.{ "q", "scl", "blocks", "k", "v", "place" }, &.{ "pacc", "pml" }, PARTS_SOURCE);
        merge_kernel = try newKernel("msv_qsa_dec_merge", &.{ "pacc", "pml" }, &.{"out"}, MERGE_SOURCE);
    }
    const c = try configsFor(.{ .hq = hq, .hk = hk, .kb = bs[2], .ratio = ratio, .ns = ns, .placed = placed });

    const scl_data = [_]f32{attn_scale};
    const scl = mlx.mlx_array_new_data(&scl_data, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);
    const ins = [_]mlx.mlx_array{ q_c, scl, b_c, k, v, place_arg };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&parts, parts_kernel.?, in_vec, c.parts, s));
    if (mlx.mlx_vector_array_size(parts) != 2) return error.MetalKernelBadOutputCount;
    var pacc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pacc);
    var pml = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pml);
    try mlx.check(mlx.mlx_vector_array_get(&pacc, parts, 0));
    try mlx.check(mlx.mlx_vector_array_get(&pml, parts, 1));

    const merge_in = [_]mlx.mlx_array{ pacc, pml };
    const merge_vec = mlx.mlx_vector_array_new_data(&merge_in, merge_in.len);
    defer _ = mlx.mlx_vector_array_free(merge_vec);
    var o = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o, merge_kernel.?, merge_vec, c.merge, s));
    if (mlx.mlx_vector_array_size(o) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, o, 0));
    return out;
}

/// Zero-copy split-tail variant of `attend`: attends `q [1, Hq, 1, 256]` over `blocks [1, 1, kb]`
/// indexed inside a persistent block-only `slab_k`/`slab_v` (`kL % ratio == 0`, `kL / ratio >= kb`),
/// plus an optional separate incomplete tail `tail_k`/`tail_v [1, Hk, tail_len, 256]` (`0 < tail_len < ratio`).
/// Fused 2-dispatch paged-slab + optional GPU-LUT + optional recent-window/tail attention:
///   - `blocks [1, 1, kb]` int32: logical block IDs (when `lut_opt != null`) or direct slab slot IDs
///     (`>= 0` in `slab_k`/`slab_v`, `< 0` encoding `-(recent_block + 1)` in `recent_k`/`recent_v`).
///   - `lut_opt`: optional 1-D `[spilled_blocks]` int32 GPU LUT (`len >= 8` for `device int*`).
///     When non-null, logical IDs `< lut.len` map via `lut[bid]` into `slab_k`/`slab_v` and IDs
///     `>= lut.len` read directly from `recent_k`/`recent_v` at `(bid - lut.len) * ratio`.
///   - `recent_k`/`recent_v`: optional `[1, Hk, rL, 256]` bf16 zero-copy slice holding unspilled
///     complete blocks `[0 .. (rL/ratio)*ratio)` plus any incomplete tail `[(rL/ratio)*ratio .. rL)`.
///
/// Always executes in 2 Metal dispatches (`parts_paged` + `merge`), matching stock `attend` 1:1
/// (0.000e0 bit-exact) with zero `clip`, zero `take_axis`, zero `concat`, and zero KV copy.
pub fn attendPaged(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    slab_k: mlx.mlx_array,
    slab_v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    lut_opt: ?mlx.mlx_array,
    recent_k: ?mlx.mlx_array,
    recent_v: ?mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
) !?mlx.mlx_array {
    if (comptime builtin.os.tag != .macos) return null;
    if (!mlx.streamIsGpu(s) or q.ctx == null or slab_k.ctx == null or slab_v.ctx == null or blocks.ctx == null) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(slab_k) != 4 or mlx.mlx_array_ndim(blocks) != 3) return null;
    if (mlx.mlx_array_dtype(q) != .bfloat16 or mlx.mlx_array_dtype(slab_k) != .bfloat16 or mlx.mlx_array_dtype(slab_v) != .bfloat16) return null;
    if (mlx.mlx_array_dtype(blocks) != .int32) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(slab_k);
    const bs = mlx.getShape(blocks);
    if (!std.mem.eql(c_int, ks, mlx.getShape(slab_v))) return null;
    if (qs[0] != 1 or qs[2] < 1 or qs[2] >= 16 or qs[3] != BD or ks[0] != 1 or ks[3] != BD or bs[0] != 1 or bs[1] != qs[2]) return null;
    const hq = qs[1];
    const hk = ks[1];
    const q_len = qs[2];
    if (hk <= 0 or ratio <= 0 or bs[2] < 8 or @rem(hq, hk) != 0 or @divTrunc(hq, hk) > 32 or @rem(CH, ratio) != 0) return null;
    if (@rem(ks[2], ratio) != 0 or ks[2] < ratio) return null;

    var use_lut: c_int = 0;
    if (lut_opt) |lut| {
        if (lut.ctx == null or mlx.mlx_array_ndim(lut) != 1 or mlx.mlx_array_dtype(lut) != .int32) return null;
        if (mlx.getShape(lut)[0] < 8) return null;
        use_lut = 1;
    }

    var has_recent: c_int = 0;
    if (recent_k) |rk| {
        if (rk.ctx != null) {
            const rv = recent_v orelse return null;
            if (rv.ctx == null) return null;
            if (mlx.mlx_array_ndim(rk) != 4 or mlx.mlx_array_ndim(rv) != 4) return null;
            if (mlx.mlx_array_dtype(rk) != .bfloat16 or mlx.mlx_array_dtype(rv) != .bfloat16) return null;
            const rs = mlx.getShape(rk);
            if (!std.mem.eql(c_int, rs, mlx.getShape(rv))) return null;
            if (rs[0] != 1 or rs[1] != hk or rs[3] != BD) return null;
            if (rs[2] > 0) has_recent = 1;
        }
    }

    var q_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_c);
    try mlx.check(mlx.mlx_contiguous(&q_c, q, false, s));
    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    try mlx.check(mlx.mlx_contiguous(&b_c, blocks, false, s));

    if (parts_paged_kernel == null) {
        parts_paged_kernel = try newKernel(
            "msv_qsa_dec_parts_paged",
            &.{ "q", "scl", "blocks", "lut", "k", "v", "rk", "rv" },
            &.{ "pacc", "pml" },
            PARTS_PAGED_SOURCE,
        );
    }
    if (merge_kernel == null) {
        merge_kernel = try newKernel("msv_qsa_dec_merge", &.{ "pacc", "pml" }, &.{"out"}, MERGE_SOURCE);
    }

    const scl_data = [_]f32{attn_scale};
    const scl = mlx.mlx_array_new_data(&scl_data, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);

    const ns = @divTrunc(bs[2] * ratio + (if (has_recent != 0) ratio - 1 else 0) + CH - 1, CH);
    const c = try pagedConfigsFor(.{
        .hq = hq,
        .hk = hk,
        .q_len = q_len,
        .kb = bs[2],
        .ratio = ratio,
        .ns = ns,
        .use_lut = use_lut,
        .has_recent = has_recent,
    });

    const lut_in = if (use_lut != 0) lut_opt.? else b_c;
    const rk_in = if (has_recent != 0) recent_k.? else slab_k;
    const rv_in = if (has_recent != 0) recent_v.? else slab_v;
    const ins = [_]mlx.mlx_array{ q_c, scl, b_c, lut_in, slab_k, slab_v, rk_in, rv_in };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&parts, parts_paged_kernel.?, in_vec, c.parts, s));
    if (mlx.mlx_vector_array_size(parts) != 2) return error.MetalKernelBadOutputCount;
    var pacc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pacc);
    var pml = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pml);
    try mlx.check(mlx.mlx_vector_array_get(&pacc, parts, 0));
    try mlx.check(mlx.mlx_vector_array_get(&pml, parts, 1));

    const merge_in = [_]mlx.mlx_array{ pacc, pml };
    const merge_vec = mlx.mlx_vector_array_new_data(&merge_in, merge_in.len);
    defer _ = mlx.mlx_vector_array_free(merge_vec);
    var o = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o, merge_kernel.?, merge_vec, c.merge, s));
    if (mlx.mlx_vector_array_size(o) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, o, 0));
    return out;
}

/// Zero-copy split-tail variant of `attend`: attends `q [1, Hq, 1, 256]` over `blocks [1, 1, kb]`
/// indexed inside a persistent block-only `slab_k`/`slab_v` (`kL % ratio == 0`, `kL / ratio >= kb`),
/// plus an optional separate incomplete tail `tail_k`/`tail_v [1, Hk, tail_len, 256]` (`0 < tail_len < ratio`).
/// Delegates to the fused 2-dispatch `attendPaged` kernel (0.000e0 bit-exact to `attend`).
pub fn attendSplitTail(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    slab_k: mlx.mlx_array,
    slab_v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    tail_k: ?mlx.mlx_array,
    tail_v: ?mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
) !?mlx.mlx_array {
    if (tail_k) |tk| {
        if (tk.ctx != null and mlx.mlx_array_ndim(tk) == 4 and mlx.getShape(tk)[2] >= ratio) return null;
    }
    return attendPaged(s, q, slab_k, slab_v, blocks, null, tail_k, tail_v, ratio, attn_scale);
}

const testing = std.testing;

fn randomBf16(s: mlx.mlx_stream, shape: []const c_int, seed: u64) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_random_normal(&f, shape.ptr, shape.len, .float32, 0.0, 1.0, key, s));
    var b = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.mlx_astype(&b, f, .bfloat16, s));
    return b;
}

fn hostF32(s: mlx.mlx_stream, a: mlx.mlx_array) !struct { arr: mlx.mlx_array, data: []const f32 } {
    var f = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, a, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const p = mlx.mlx_array_data_float32(f) orelse return error.Unreadable;
    return .{ .arr = f, .data = p[0..mlx.mlx_array_size(f)] };
}

test "qsa decode: the one-token kernel is no worse than the masked SDPA against the f64 truth" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const mask_mod = @import("mask.zig");
    const s = mlx.gpuStream();
    const hq: usize = 24;
    const hk: usize = 2;
    const gqa = hq / hk;
    const kb: usize = 512;
    const ratio: usize = 4;
    const cap: usize = 12288;
    const scale: f32 = 1.0 / 16.0;
    var prng = std.Random.DefaultPrng.init(0xDEC0DE);
    const rnd = prng.random();
    const kvs = [_]usize{ 2052, 2055, 4099, 8076, 8103, 11000 };
    for (kvs, 0..) |kv, case| {
        const q = try randomBf16(s, &[_]c_int{ 1, @intCast(hq), 1, BD }, 100 + case);
        defer _ = mlx.mlx_array_free(q);
        const kfull = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(cap), BD }, 200 + case);
        defer _ = mlx.mlx_array_free(kfull);
        const vfull = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(cap), BD }, 300 + case);
        defer _ = mlx.mlx_array_free(vfull);
        // The cache views a decode step sees: a leading slice of a larger buffer.
        var kview = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kview);
        var vview = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(vview);
        const lo = [_]c_int{ 0, 0, 0, 0 };
        const hi = [_]c_int{ 1, @intCast(hk), @intCast(kv), BD };
        const st = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&kview, kfull, &lo, 4, &hi, 4, &st, 4, s));
        try mlx.check(mlx.mlx_slice(&vview, vfull, &lo, 4, &hi, 4, &st, 4, s));

        const nb = kv / ratio;
        const pool = try testing.allocator.alloc(i32, nb);
        defer testing.allocator.free(pool);
        for (pool, 0..) |*p, i| p.* = @intCast(i);
        rnd.shuffle(i32, pool);
        const sel = try testing.allocator.dupe(i32, pool[0..kb]);
        defer testing.allocator.free(sel);
        std.mem.sort(i32, sel, {}, std.sort.asc(i32));
        const blocks = mlx.mlx_array_new_data(sel.ptr, &[_]c_int{ 1, 1, @intCast(kb) }, 3, .int32);
        defer _ = mlx.mlx_array_free(blocks);

        // f64 truth over the same bf16 values.
        const qh = try hostF32(s, q);
        defer _ = mlx.mlx_array_free(qh.arr);
        const kh = try hostF32(s, kview);
        defer _ = mlx.mlx_array_free(kh.arr);
        const vh = try hostF32(s, vview);
        defer _ = mlx.mlx_array_free(vh.arr);
        var pos_list: std.ArrayList(usize) = .empty;
        defer pos_list.deinit(testing.allocator);
        for (sel) |b| for (0..ratio) |r| try pos_list.append(testing.allocator, @as(usize, @intCast(b)) * ratio + r);
        var t = nb * ratio;
        while (t < kv) : (t += 1) try pos_list.append(testing.allocator, t);
        const truth = try testing.allocator.alloc(f64, hq * BD);
        defer testing.allocator.free(truth);
        const sc = try testing.allocator.alloc(f64, pos_list.items.len);
        defer testing.allocator.free(sc);
        for (0..hq) |h| {
            const g = h / gqa;
            var mx: f64 = -std.math.inf(f64);
            for (pos_list.items, 0..) |pos, i| {
                var dot: f64 = 0;
                for (0..BD) |d| dot += @as(f64, qh.data[h * BD + d]) * @as(f64, kh.data[(g * kv + pos) * BD + d]);
                sc[i] = dot * scale;
                mx = @max(mx, sc[i]);
            }
            var z: f64 = 0;
            for (sc) |*x| {
                x.* = @exp(x.* - mx);
                z += x.*;
            }
            for (0..BD) |d| {
                var o: f64 = 0;
                for (pos_list.items, 0..) |pos, i| o += sc[i] * @as(f64, vh.data[(g * kv + pos) * BD + d]);
                truth[h * BD + d] = o / z;
            }
        }

        const got = (try attend(s, q, kview, vview, blocks, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(got);
        const mask = try mask_mod.qsaMaskFromBlocks(s, blocks, @intCast(kv), @intCast(ratio));
        defer _ = mlx.mlx_array_free(mask);
        const stock = try mask_mod.qsaMaskArm(s, q, kview, vview, scale, mask);
        defer _ = mlx.mlx_array_free(stock);
        const gh = try hostF32(s, got);
        defer _ = mlx.mlx_array_free(gh.arr);
        const sh = try hostF32(s, stock);
        defer _ = mlx.mlx_array_free(sh.arr);
        try testing.expectEqual(hq * BD, gh.data.len);
        var e_got: f64 = 0;
        var e_stock: f64 = 0;
        var n_truth: f64 = 0;
        for (truth, 0..) |tv, i| {
            try testing.expect(std.math.isFinite(gh.data[i]));
            e_got += (@as(f64, gh.data[i]) - tv) * (@as(f64, gh.data[i]) - tv);
            e_stock += (@as(f64, sh.data[i]) - tv) * (@as(f64, sh.data[i]) - tv);
            n_truth += tv * tv;
        }
        const rms_got = @sqrt(e_got / @as(f64, @floatFromInt(truth.len)));
        const rms_stock = @sqrt(e_stock / @as(f64, @floatFromInt(truth.len)));
        const rms_truth = @sqrt(n_truth / @as(f64, @floatFromInt(truth.len)));
        std.debug.print("[qsa-dec parity] kv={d} rms_err kernel={e:.3} stock={e:.3} (truth rms {e:.3})\n", .{ kv, rms_got, rms_stock, rms_truth });
        try testing.expect(rms_got <= rms_stock * 1.15);
        try testing.expect(rms_got < rms_truth * 0.02);
    }
}

test "qsa decode: attendPaged S=4 verify (USE_LUT=1 and USE_LUT=0) matches f64 truth per row" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const hq: usize = 16;
    const hk: usize = 2;
    const gqa = hq / hk;
    const ratio: usize = 4;
    const spilled_nb: usize = 32;
    const recent_nb: usize = 2;
    const tail: usize = 3;
    const rL: usize = recent_nb * ratio + tail; // 11
    const kv: usize = spilled_nb * ratio + rL; // 139
    const qL: usize = 4;
    const kb: usize = 16;
    const scale: f32 = 1.0 / 16.0;

    var rnd = std.Random.DefaultPrng.init(0x5A17_9904);
    const q = try randomBf16(s, &[_]c_int{ 1, @intCast(hq), @intCast(qL), BD }, 501);
    defer _ = mlx.mlx_array_free(q);
    const kfull = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 502);
    defer _ = mlx.mlx_array_free(kfull);
    const vfull = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 503);
    defer _ = mlx.mlx_array_free(vfull);

    // Slice slab = [0 .. spilled_nb*ratio), recent = [spilled_nb*ratio .. kv)
    var slab_k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(slab_k);
    var slab_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(slab_v);
    var rk = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rk);
    var rv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rv);
    const st = [_]c_int{ 1, 1, 1, 1 };
    const sp_tok: c_int = @intCast(spilled_nb * ratio);
    try mlx.check(mlx.mlx_slice(&slab_k, kfull, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, @intCast(hk), sp_tok, BD }, 4, &st, 4, s));
    try mlx.check(mlx.mlx_slice(&slab_v, vfull, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, @intCast(hk), sp_tok, BD }, 4, &st, 4, s));
    try mlx.check(mlx.mlx_slice(&rk, kfull, &[_]c_int{ 0, 0, sp_tok, 0 }, 4, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 4, &st, 4, s));
    try mlx.check(mlx.mlx_slice(&rv, vfull, &[_]c_int{ 0, 0, sp_tok, 0 }, 4, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 4, &st, 4, s));

    // Identity LUT [0..spilled_nb)
    var lut_host: [spilled_nb]i32 = undefined;
    for (&lut_host, 0..) |*v, i| v.* = @intCast(i);
    const lut = mlx.mlx_array_new_data(&lut_host, &[_]c_int{@intCast(spilled_nb)}, 1, .int32);
    defer _ = mlx.mlx_array_free(lut);

    // Distinct per-row ascending picks including both spilled (<32) and recent (32, 33)
    var sel_logical: [qL * kb]i32 = undefined;
    var sel_slots: [qL * kb]i32 = undefined;
    for (0..qL) |r| {
        const p_r = kv - qL + r;
        const c_r = (p_r + 1) / ratio; // complete blocks visible to row r
        var pool: [spilled_nb + recent_nb]i32 = undefined;
        for (0..c_r) |i| pool[i] = @intCast(i);
        rnd.random().shuffle(i32, pool[0..c_r]);
        std.mem.sort(i32, pool[0..kb], {}, std.sort.asc(i32));
        for (0..kb) |j| {
            const bid = pool[j];
            sel_logical[r * kb + j] = bid;
            sel_slots[r * kb + j] = if (bid < @as(i32, @intCast(spilled_nb))) bid else -((bid - @as(i32, @intCast(spilled_nb))) + 1);
        }
    }
    const b_log = mlx.mlx_array_new_data(&sel_logical, &[_]c_int{ 1, @intCast(qL), @intCast(kb) }, 3, .int32);
    defer _ = mlx.mlx_array_free(b_log);
    const b_sl = mlx.mlx_array_new_data(&sel_slots, &[_]c_int{ 1, @intCast(qL), @intCast(kb) }, 3, .int32);
    defer _ = mlx.mlx_array_free(b_sl);

    const out_lut = (try attendPaged(s, q, slab_k, slab_v, b_log, lut, rk, rv, @intCast(ratio), scale)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(out_lut);
    const out_sl = (try attendPaged(s, q, slab_k, slab_v, b_sl, null, rk, rv, @intCast(ratio), scale)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(out_sl);

    const qh = try hostF32(s, q);
    defer _ = mlx.mlx_array_free(qh.arr);
    const kh = try hostF32(s, kfull);
    defer _ = mlx.mlx_array_free(kh.arr);
    const vh = try hostF32(s, vfull);
    defer _ = mlx.mlx_array_free(vh.arr);
    const olh = try hostF32(s, out_lut);
    defer _ = mlx.mlx_array_free(olh.arr);
    const osh = try hostF32(s, out_sl);
    defer _ = mlx.mlx_array_free(osh.arr);

    // 1. LUT vs direct-slots must be bit-identical
    for (olh.data, osh.data) |a_v, b_v| try testing.expectEqual(a_v, b_v);

    // 2. Match f64 truth for every (head, row, d)
    var max_err: f64 = 0;
    for (0..qL) |r| {
        const p_r = kv - qL + r;
        const c_r = (p_r + 1) / ratio;
        var pos_list: std.ArrayList(usize) = .empty;
        defer pos_list.deinit(testing.allocator);
        for (0..kb) |j| {
            const b: usize = @intCast(sel_logical[r * kb + j]);
            for (0..ratio) |dt| try pos_list.append(testing.allocator, b * ratio + dt);
        }
        var t = c_r * ratio;
        while (t <= p_r) : (t += 1) try pos_list.append(testing.allocator, t);
        const sc = try testing.allocator.alloc(f64, pos_list.items.len);
        defer testing.allocator.free(sc);
        for (0..hq) |h| {
            const g = h / gqa;
            var mx: f64 = -std.math.inf(f64);
            for (pos_list.items, 0..) |pos, i| {
                var dot: f64 = 0;
                for (0..BD) |d| dot += @as(f64, qh.data[((h * qL + r) * BD) + d]) * @as(f64, kh.data[(g * kv + pos) * BD + d]);
                sc[i] = dot * scale;
                mx = @max(mx, sc[i]);
            }
            var z: f64 = 0;
            for (sc) |*x| {
                x.* = @exp(x.* - mx);
                z += x.*;
            }
            for (0..BD) |d| {
                var o: f64 = 0;
                for (pos_list.items, 0..) |pos, i| o += sc[i] * @as(f64, vh.data[(g * kv + pos) * BD + d]);
                const got_v = @as(f64, olh.data[((h * qL + r) * BD) + d]);
                max_err = @max(max_err, @abs(got_v - o / z));
            }
        }
    }
    std.debug.print("[attendPaged S=4] max_err={e:.3}\n", .{max_err});
    try testing.expect(max_err < 0.02);
}

test "qsa decode: lazy strided q and blocks views match contiguous reference" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const hq: usize = 24;
    const hk: usize = 2;
    const kv: usize = 128;
    const ratio: usize = 4;
    const kb: usize = 16;
    const scale: f32 = 1.0 / 16.0;

    // Transposed q [1, hq, 256, 1] -> [1, hq, 1, 256] (unevaluated: strides[-1] != 1 after eval)
    // and strided blocks [1, 1, kb * 2] :: 2 -> [1, 1, kb] (unevaluated).
    const q_src = try randomBf16(s, &[_]c_int{ 1, @intCast(hq), BD, 1 }, 101);
    defer _ = mlx.mlx_array_free(q_src);
    var q_lazy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_lazy);
    try mlx.check(mlx.mlx_transpose_axes(&q_lazy, q_src, &[_]c_int{ 0, 1, 3, 2 }, 4, s));

    const k = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 202);
    defer _ = mlx.mlx_array_free(k);
    const v = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 303);
    defer _ = mlx.mlx_array_free(v);

    var b_raw: [kb * 2]i32 = undefined;
    for (0..kb) |i| {
        b_raw[2 * i] = @intCast(i * 2);
        b_raw[2 * i + 1] = 9999;
    }
    const b_src = mlx.mlx_array_new_data(&b_raw, &[_]c_int{ 1, 1, @intCast(kb * 2) }, 3, .int32);
    defer _ = mlx.mlx_array_free(b_src);
    var b_lazy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_lazy);
    try mlx.check(mlx.mlx_slice(&b_lazy, b_src, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 1, @intCast(kb * 2) }, 3, &[_]c_int{ 1, 1, 2 }, 3, s));

    const got = (try attend(s, q_lazy, k, v, b_lazy, @intCast(ratio), scale)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(got);
    var q_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_c);
    try mlx.check(mlx.mlx_contiguous(&q_c, q_lazy, false, s));
    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    try mlx.check(mlx.mlx_contiguous(&b_c, b_lazy, false, s));
    const want = (try attend(s, q_c, k, v, b_c, @intCast(ratio), scale)) orelse return error.KernelDeclined;
    defer _ = mlx.mlx_array_free(want);

    const gh = try hostF32(s, got);
    defer _ = mlx.mlx_array_free(gh.arr);
    const wh = try hostF32(s, want);
    defer _ = mlx.mlx_array_free(wh.arr);
    for (gh.data, wh.data) |g_val, w_val| try testing.expectEqual(w_val, g_val);
}

test "qsa decode placed: matches float64 truth over live blocks and live tail, excluding dead range" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const hq: usize = 16;
    const hk: usize = 2;
    const gqa = hq / hk;
    const kb: usize = 16;
    const scale: f32 = 1.0 / 16.0;
    const Case = struct { ratio: usize, kv: usize, live_end: usize, dead_end: usize, max_dead: c_int };
    for ([_]Case{
        .{ .ratio = 4, .kv = 130, .live_end = 121, .dead_end = 124, .max_dead = 8 },
        .{ .ratio = 4, .kv = 132, .live_end = 120, .dead_end = 126, .max_dead = 8 },
        .{ .ratio = 4, .kv = 129, .live_end = 124, .dead_end = 124, .max_dead = 8 },
        // Ratio 16 with full dead range (8) + max past dead (16): tail is 39 rows (> 32, crosses into an extra split).
        .{ .ratio = 16, .kv = 551, .live_end = 527, .dead_end = 535, .max_dead = 8 },
    }, 0..) |cs, ci| {
        const ratio = cs.ratio;
        const q = try randomBf16(s, &[_]c_int{ 1, @intCast(hq), 1, BD }, 300 + ci);
        defer _ = mlx.mlx_array_free(q);
        const k = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(cs.kv), BD }, 400 + ci);
        defer _ = mlx.mlx_array_free(k);
        const v = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(cs.kv), BD }, 500 + ci);
        defer _ = mlx.mlx_array_free(v);
        const nb = cs.live_end / ratio;
        var sel: [kb]i32 = undefined;
        for (&sel, 0..) |*b, idx| b.* = @intCast((idx * nb) / kb);
        const blocks = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, @intCast(kb) }, 3, .int32);
        defer _ = mlx.mlx_array_free(blocks);
        const le_arr = mlx.mlx_array_new_int(@intCast(cs.live_end));
        defer _ = mlx.mlx_array_free(le_arr);

        const qh = try hostF32(s, q);
        defer _ = mlx.mlx_array_free(qh.arr);
        const kh = try hostF32(s, k);
        defer _ = mlx.mlx_array_free(kh.arr);
        const vh = try hostF32(s, v);
        defer _ = mlx.mlx_array_free(vh.arr);

        var pos_list: std.ArrayList(usize) = .empty;
        defer pos_list.deinit(testing.allocator);
        for (sel) |b| for (0..ratio) |r| try pos_list.append(testing.allocator, @as(usize, @intCast(b)) * ratio + r);
        var t = nb * ratio;
        while (t < cs.kv) : (t += 1) {
            if (t >= cs.live_end and t < cs.dead_end) continue;
            try pos_list.append(testing.allocator, t);
        }
        const truth = try testing.allocator.alloc(f64, hq * BD);
        defer testing.allocator.free(truth);
        const sc = try testing.allocator.alloc(f64, pos_list.items.len);
        defer testing.allocator.free(sc);
        for (0..hq) |h| {
            const g = h / gqa;
            var mx: f64 = -std.math.inf(f64);
            for (pos_list.items, 0..) |pos, i| {
                var dot: f64 = 0;
                for (0..BD) |d| dot += @as(f64, qh.data[h * BD + d]) * @as(f64, kh.data[(g * cs.kv + pos) * BD + d]);
                sc[i] = dot * scale;
                mx = @max(mx, sc[i]);
            }
            var z: f64 = 0;
            for (sc) |*x| {
                x.* = @exp(x.* - mx);
                z += x.*;
            }
            for (0..BD) |d| {
                var o: f64 = 0;
                for (pos_list.items, 0..) |pos, i| o += sc[i] * @as(f64, vh.data[(g * cs.kv + pos) * BD + d]);
                truth[h * BD + d] = o / z;
            }
        }
        const got = (try attendPlaced(s, q, k, v, blocks, @intCast(ratio), scale, le_arr, @intCast(cs.dead_end), cs.max_dead)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(got);
        const gh = try hostF32(s, got);
        defer _ = mlx.mlx_array_free(gh.arr);
        var e_got: f64 = 0;
        var n_truth: f64 = 0;
        for (truth, 0..) |tv, i| {
            try testing.expect(std.math.isFinite(gh.data[i]));
            e_got += (@as(f64, gh.data[i]) - tv) * (@as(f64, gh.data[i]) - tv);
            n_truth += tv * tv;
        }
        const rms_got = @sqrt(e_got / @as(f64, @floatFromInt(truth.len)));
        const rms_truth = @sqrt(n_truth / @as(f64, @floatFromInt(truth.len)));
        std.debug.print("[qsa-dec placed] ratio={d} kv={d} live={d} dead={d} rms_err={e:.3} (truth {e:.3})\n", .{ ratio, cs.kv, cs.live_end, cs.dead_end, rms_got, rms_truth });
        try testing.expect(rms_got < rms_truth * 0.02);
    }
}

test "qsa decode: attendSplitTail matches full attend bit-for-bit across zero and nonzero tails" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const hq: usize = 16;
    const hk: usize = 2;
    const ratio: usize = 4;
    const kb: usize = 16;
    const nb: usize = 64;
    const scale: f32 = 1.0 / 16.0;

    for ([_]usize{ 0, 1, 2, 3 }) |tail_len| {
        const kv = nb * ratio + tail_len;
        const q = try randomBf16(s, &[_]c_int{ 1, @intCast(hq), 1, BD }, 400 + tail_len);
        defer _ = mlx.mlx_array_free(q);
        const kfull = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 500 + tail_len);
        defer _ = mlx.mlx_array_free(kfull);
        const vfull = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 600 + tail_len);
        defer _ = mlx.mlx_array_free(vfull);

        var sel: [kb]i32 = undefined;
        for (0..kb) |i| sel[i] = @intCast(i * 3 + 1);
        const blocks = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, @intCast(kb) }, 3, .int32);
        defer _ = mlx.mlx_array_free(blocks);

        const want = (try attend(s, q, kfull, vfull, blocks, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(want);

        var slab_k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(slab_k);
        var slab_v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(slab_v);
        const st = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&slab_k, kfull, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, @intCast(hk), @intCast(nb * ratio), BD }, 4, &st, 4, s));
        try mlx.check(mlx.mlx_slice(&slab_v, vfull, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, @intCast(hk), @intCast(nb * ratio), BD }, 4, &st, 4, s));

        var tk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tk);
        var tv = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tv);
        if (tail_len > 0) {
            try mlx.check(mlx.mlx_slice(&tk, kfull, &[_]c_int{ 0, 0, @intCast(nb * ratio), 0 }, 4, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 4, &st, 4, s));
            try mlx.check(mlx.mlx_slice(&tv, vfull, &[_]c_int{ 0, 0, @intCast(nb * ratio), 0 }, 4, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 4, &st, 4, s));
        }

        const got = (try attendSplitTail(
            s,
            q,
            slab_k,
            slab_v,
            blocks,
            if (tail_len > 0) tk else null,
            if (tail_len > 0) tv else null,
            @intCast(ratio),
            scale,
        )) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(got);

        const gh = try hostF32(s, got);
        defer _ = mlx.mlx_array_free(gh.arr);
        const wh = try hostF32(s, want);
        defer _ = mlx.mlx_array_free(wh.arr);
        for (gh.data, wh.data) |gv, wv| try testing.expectEqual(wv, gv);
    }
}

test "qsa decode: attendPaged fused GPU-LUT + recent unspilled blocks + tail matches full attend bit-for-bit (ratio=4 & block=16)" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const hq: usize = 16;
    const hk: usize = 2;
    const scale: f32 = 1.0 / 16.0;

    inline for (.{ .{ @as(usize, 4), @as(usize, 16) }, .{ @as(usize, 16), @as(usize, 16) } }) |cfg| {
        const ratio = cfg[0];
        const kb = cfg[1];
        const spilled_nb: usize = 32;
        const recent_nb: usize = 4;
        const tail_len: usize = if (ratio == 4) 3 else 7;
        const total_nb = spilled_nb + recent_nb;
        const kv = total_nb * ratio + tail_len;

        const q = try randomBf16(s, &[_]c_int{ 1, @intCast(hq), 1, BD }, 700 + ratio);
        defer _ = mlx.mlx_array_free(q);
        const kfull = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 800 + ratio);
        defer _ = mlx.mlx_array_free(kfull);
        const vfull = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 900 + ratio);
        defer _ = mlx.mlx_array_free(vfull);

        // Permute spilled blocks into reverse slots in slab_k/slab_v to verify LUT indirection!
        var lut_host: [spilled_nb]i32 = undefined;
        var inv_perm: [spilled_nb * ratio]i32 = undefined;
        for (0..spilled_nb) |b| {
            const slot = spilled_nb - 1 - b;
            lut_host[b] = @intCast(slot);
            for (0..ratio) |r| inv_perm[slot * ratio + r] = @intCast(b * ratio + r);
        }
        const perm_arr = mlx.mlx_array_new_data(&inv_perm, &[_]c_int{@intCast(spilled_nb * ratio)}, 1, .int32);
        defer _ = mlx.mlx_array_free(perm_arr);
        var slab_k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(slab_k);
        var slab_v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(slab_v);
        try mlx.check(mlx.mlx_take_axis(&slab_k, kfull, perm_arr, 2, s));
        try mlx.check(mlx.mlx_take_axis(&slab_v, vfull, perm_arr, 2, s));

        const st = [_]c_int{ 1, 1, 1, 1 };
        var rec_k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rec_k);
        var rec_v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rec_v);
        try mlx.check(mlx.mlx_slice(&rec_k, kfull, &[_]c_int{ 0, 0, @intCast(spilled_nb * ratio), 0 }, 4, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 4, &st, 4, s));
        try mlx.check(mlx.mlx_slice(&rec_v, vfull, &[_]c_int{ 0, 0, @intCast(spilled_nb * ratio), 0 }, 4, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 4, &st, 4, s));

        // Mix spilled blocks [0..31] AND unspilled recent blocks [32..35]!
        var sel: [kb]i32 = undefined;
        var direct_slots: [kb]i32 = undefined;
        for (0..kb - 3) |i| {
            sel[i] = @intCast(i * 2 + 1);
            direct_slots[i] = lut_host[@intCast(sel[i])];
        }
        sel[kb - 3] = @intCast(spilled_nb);
        sel[kb - 2] = @intCast(spilled_nb + 2);
        sel[kb - 1] = @intCast(spilled_nb + 3);
        direct_slots[kb - 3] = -1;
        direct_slots[kb - 2] = -3;
        direct_slots[kb - 1] = -4;

        const blocks_arr = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, @intCast(kb) }, 3, .int32);
        defer _ = mlx.mlx_array_free(blocks_arr);
        const lut_arr = mlx.mlx_array_new_data(&lut_host, &[_]c_int{@intCast(spilled_nb)}, 1, .int32);
        defer _ = mlx.mlx_array_free(lut_arr);
        const slots_arr = mlx.mlx_array_new_data(&direct_slots, &[_]c_int{ 1, 1, @intCast(kb) }, 3, .int32);
        defer _ = mlx.mlx_array_free(slots_arr);

        const want = (try attend(s, q, kfull, vfull, blocks_arr, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(want);
        const got_lut = (try attendPaged(s, q, slab_k, slab_v, blocks_arr, lut_arr, rec_k, rec_v, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(got_lut);
        const got_direct = (try attendPaged(s, q, slab_k, slab_v, slots_arr, null, rec_k, rec_v, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(got_direct);

        const wh = try hostF32(s, want);
        defer _ = mlx.mlx_array_free(wh.arr);
        const lh = try hostF32(s, got_lut);
        defer _ = mlx.mlx_array_free(lh.arr);
        const dh = try hostF32(s, got_direct);
        defer _ = mlx.mlx_array_free(dh.arr);
        for (wh.data, lh.data, dh.data) |wv, lv, dv| {
            try testing.expectEqual(wv, lv);
            try testing.expectEqual(wv, dv);
        }
    }
}

test "qsa decode: attendPaged direct-slot contract (scrambled slots, recent window, zero/nonzero tails) matches attend bit-for-bit" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const hq: usize = 16;
    const hk: usize = 2;
    const ratio: usize = 4;
    const spilled_nb: usize = 24;
    const recent_nb: usize = 4;
    const kb: usize = 16;
    const scale: f32 = 1.0 / 16.0;

    inline for (.{ @as(usize, 0), @as(usize, 1), @as(usize, 3) }) |tail_len| {
        const total_nb = spilled_nb + recent_nb;
        const kv = total_nb * ratio + tail_len;
        const q = try randomBf16(s, &[_]c_int{ 1, @intCast(hq), 1, BD }, 1200 + tail_len);
        defer _ = mlx.mlx_array_free(q);
        const kfull = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 1300 + tail_len);
        defer _ = mlx.mlx_array_free(kfull);
        const vfull = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 1400 + tail_len);
        defer _ = mlx.mlx_array_free(vfull);

        // Non-monotonic permutation (prime stride mod spilled_nb) into slab_k/slab_v.
        var slot_of: [spilled_nb]i32 = undefined;
        var inv_perm: [spilled_nb * ratio]i32 = undefined;
        for (0..spilled_nb) |b| {
            const slot = (b * 7 + 5) % spilled_nb;
            slot_of[b] = @intCast(slot);
            for (0..ratio) |r| inv_perm[slot * ratio + r] = @intCast(b * ratio + r);
        }
        const perm_arr = mlx.mlx_array_new_data(&inv_perm, &[_]c_int{@intCast(spilled_nb * ratio)}, 1, .int32);
        defer _ = mlx.mlx_array_free(perm_arr);
        var slab_k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(slab_k);
        var slab_v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(slab_v);
        try mlx.check(mlx.mlx_take_axis(&slab_k, kfull, perm_arr, 2, s));
        try mlx.check(mlx.mlx_take_axis(&slab_v, vfull, perm_arr, 2, s));

        const st = [_]c_int{ 1, 1, 1, 1 };
        var rec_k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rec_k);
        var rec_v = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rec_v);
        try mlx.check(mlx.mlx_slice(&rec_k, kfull, &[_]c_int{ 0, 0, @intCast(spilled_nb * ratio), 0 }, 4, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 4, &st, 4, s));
        try mlx.check(mlx.mlx_slice(&rec_v, vfull, &[_]c_int{ 0, 0, @intCast(spilled_nb * ratio), 0 }, 4, &[_]c_int{ 1, @intCast(hk), @intCast(kv), BD }, 4, &st, 4, s));

        // Mix scrambled slab slots and negative recent-window slots (`-(r_blk + 1)`).
        var logical_sel: [kb]i32 = undefined;
        var direct_slots: [kb]i32 = undefined;
        for (0..12) |i| {
            const lb = (i * 2) % spilled_nb;
            logical_sel[i] = @intCast(lb);
            direct_slots[i] = slot_of[lb];
        }
        for (0..4) |ri| {
            logical_sel[12 + ri] = @intCast(spilled_nb + ri);
            direct_slots[12 + ri] = -(@as(i32, @intCast(ri)) + 1);
        }
        const lb_arr = mlx.mlx_array_new_data(&logical_sel, &[_]c_int{ 1, 1, @intCast(kb) }, 3, .int32);
        defer _ = mlx.mlx_array_free(lb_arr);
        const ds_arr = mlx.mlx_array_new_data(&direct_slots, &[_]c_int{ 1, 1, @intCast(kb) }, 3, .int32);
        defer _ = mlx.mlx_array_free(ds_arr);

        const want = (try attend(s, q, kfull, vfull, lb_arr, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(want);
        const got = (try attendPaged(s, q, slab_k, slab_v, ds_arr, null, rec_k, rec_v, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(got);

        const wh = try hostF32(s, want);
        defer _ = mlx.mlx_array_free(wh.arr);
        const gh = try hostF32(s, got);
        defer _ = mlx.mlx_array_free(gh.arr);
        for (wh.data, gh.data) |wv, gv| try testing.expectEqual(wv, gv);
    }
}
