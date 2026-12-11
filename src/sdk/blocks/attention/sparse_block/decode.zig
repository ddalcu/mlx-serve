//! QSA attention for ONE decode token over dense bf16 KV: the indexer's sorted block picks go
//! straight to a split pass and a merge pass, with no mask, gather or SDPA between them.
//!
//! Split pass: a simdgroup owns one q head and `CH` of the visible keys, eight keys at a time with
//! the head dim spread over the lanes. The eight partial dots reduce in one butterfly that leaves
//! key `lane >> 2` on lanes `4k..4k+3` (9 shuffles, not 8 x 5). More heads per simdgroup lose to
//! register pressure.
const std = @import("std");
const kernelSource = @import("../../../../mlx/kernels.zig").source;
const mlx = @import("../../../../mlx/ffi.zig");
const DenseKVView = @import("../kv_view.zig").DenseKVView;
const attn256Base16Aligned = @import("../attn256.zig").attn256Base16Aligned;

const CH: c_int = 32; // visible keys per simdgroup, a multiple of 8 and of RATIO
const BD: c_int = 256;
/// Max draft rows past `dead_end` that `attendPlaced` serves; wider placements decline to the mask arm.
pub const MAX_PLACED_PAST_DEAD: c_int = 16;
/// Max slots per shared-prefix batched launch: 6 shared + 22 tail inputs + 2 outputs = 30 <= 31 Metal limit.
pub const MAX_SHARED_SLOTS: usize = 11;

pub const HEADER = kernelSource("kernels/attention/qsa_decode_header.metal");
pub const TWO_SEG_HEADER = "#define QSA_TWO_SEG 1\n" ++ HEADER;

pub const PARTS_SOURCE = kernelSource("kernels/attention/qsa_decode_parts.metal");
pub const SHARED_SLOTS_SOURCE = kernelSource("kernels/attention/qsa_decode_parts_shared_slots.metal");

// One threadgroup a head. An empty split writes l = 0, the skip flag.
pub const MERGE_SOURCE = kernelSource("kernels/attention/qsa_decode_merge.metal");

var parts_kernel: ?mlx.mlx_fast_metal_kernel = null;
var parts_2seg_kernel: ?mlx.mlx_fast_metal_kernel = null;
var shared_slots_kernel: ?mlx.mlx_fast_metal_kernel = null;
var merge_kernel: ?mlx.mlx_fast_metal_kernel = null;
var zero_place_arr: ?mlx.mlx_array = null;

const Key = struct { n: c_int, hq: c_int, hk: c_int, kb: c_int, ratio: c_int, ns: c_int, placed: c_int };
const Cfgs = struct { key: Key, parts: mlx.mlx_fast_metal_kernel_config, merge: mlx.mlx_fast_metal_kernel_config };
var decode_cfgs: [8]?Cfgs = @splat(null);
var decode_cfgs_next: usize = 0;

fn newKernelWithHeader(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [*:0]const u8, header: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    // K/V are cache views: the kernel reads their strides.
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, false, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn newKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    return newKernelWithHeader(name, ins, outs, source, HEADER);
}

pub fn sharedSlotInputNames() [6 + 2 * MAX_SHARED_SLOTS][*:0]const u8 {
    var nm: [6 + 2 * MAX_SHARED_SLOTS][*:0]const u8 = undefined;
    nm[0..5].* = .{ "q", "scl", "blocks", "pk", "pv" };
    for (0..MAX_SHARED_SLOTS) |i| {
        nm[5 + 2 * i] = std.fmt.comptimePrint("tk{d}", .{i});
        nm[5 + 2 * i + 1] = std.fmt.comptimePrint("tv{d}", .{i});
    }
    nm[5 + 2 * MAX_SHARED_SLOTS] = "meta";
    return nm;
}

fn configsFor(key: Key) !Cfgs {
    for (decode_cfgs) |slot| if (slot) |c| {
        if (std.meta.eql(c.key, key)) return c;
    };
    const ns = key.ns;
    const gqa = @divExact(key.hq, key.hk);
    const total_hq = key.n * key.hq;
    const parts = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(parts);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(parts, &[_]c_int{ total_hq, ns, BD }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(parts, &[_]c_int{ total_hq, ns, 2 }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(parts, ns * gqa * 32, key.hk, key.n));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(parts, gqa * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(parts, "T", .bfloat16));
    inline for (.{ .{ "GQA", gqa }, .{ "KB", key.kb }, .{ "RATIO", key.ratio }, .{ "CH", CH }, .{ "NS", ns } }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(parts, kv[0], kv[1]));
    }
    if (key.n == 1) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(parts, "PLACED", key.placed));
    }
    const merge = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(merge);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(merge, &[_]c_int{ key.n, key.hq, 1, BD }, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(merge, BD * total_hq, 1, 1));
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

/// `[1, Hq, 1, 256]` bf16 attention of one query row `q` over the keys `blocks` `[1, 1, kb]` int32
/// selects (RATIO tokens each) plus the incomplete tail; `k`/`v` are the dense cache views
/// `[1, Hk, kv, 256]`. Null when the geometry is outside the kernel's set (the caller keeps its arm).
pub fn attend(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, blocks: mlx.mlx_array, ratio: c_int, attn_scale: f32) !?mlx.mlx_array {
    return attendInner(s, q, null, null, k, v, null, null, blocks, ratio, attn_scale, null, 0, 0);
}

/// Two-segment twin of `attend`: reads `[0, pL)` from `pk`/`pv` and `[pL, pL + tL)` from `k`/`v`.
pub fn attendTwoSeg(s: mlx.mlx_stream, q: mlx.mlx_array, pk: mlx.mlx_array, pv: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, blocks: mlx.mlx_array, ratio: c_int, attn_scale: f32) !?mlx.mlx_array {
    return attendInner(s, q, pk, pv, k, v, null, null, blocks, ratio, attn_scale, null, 0, 0);
}

/// Placed MTP-head twin of `attend`: excludes dead history rows `[live_end, dead_end)` from the
/// tail while attending the `blocks` picked below `floor(live_end / ratio)` plus live tail rows.
/// `max_dead` bounds `dead_end - live_end` (e.g. `mtp.MAX_DEPTH`) so the split count covers the
/// full tail `(ratio - 1) + max_dead + (kv - dead_end)` for any supported `ratio`.
pub fn attendPlaced(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, blocks: mlx.mlx_array, ratio: c_int, attn_scale: f32, live_end: mlx.mlx_array, dead_end: c_int, max_dead: c_int) !?mlx.mlx_array {
    return attendInner(s, q, null, null, k, v, null, null, blocks, ratio, attn_scale, live_end, dead_end, max_dead);
}

/// Two-segment placed MTP-head twin of `attendPlaced`.
pub fn attendPlacedTwoSeg(s: mlx.mlx_stream, q: mlx.mlx_array, pk: mlx.mlx_array, pv: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, blocks: mlx.mlx_array, ratio: c_int, attn_scale: f32, live_end: mlx.mlx_array, dead_end: c_int, max_dead: c_int) !?mlx.mlx_array {
    return attendInner(s, q, pk, pv, k, v, null, null, blocks, ratio, attn_scale, live_end, dead_end, max_dead);
}

/// Zero-copy draft-scratch placed twin: `k`/`v` stay read-only at `[0..dead_end)` (never copied
/// by `mlx_slice_update` across draft steps), while the `1..MAX_PLACED_PAST_DEAD` draft K/V rows
/// come from the tiny `dk`/`dv` scratch tensors `[1, hk, dL, 256]`.
pub fn attendPlacedDraft(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, dk: mlx.mlx_array, dv: mlx.mlx_array, blocks: mlx.mlx_array, ratio: c_int, attn_scale: f32, live_end: mlx.mlx_array) !?mlx.mlx_array {
    return attendInner(s, q, null, null, k, v, dk, dv, blocks, ratio, attn_scale, live_end, 0, 0);
}

/// Two-segment zero-copy draft-scratch placed twin.
pub fn attendPlacedDraftTwoSeg(s: mlx.mlx_stream, q: mlx.mlx_array, pk: mlx.mlx_array, pv: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, dk: mlx.mlx_array, dv: mlx.mlx_array, blocks: mlx.mlx_array, ratio: c_int, attn_scale: f32, live_end: mlx.mlx_array) !?mlx.mlx_array {
    return attendInner(s, q, pk, pv, k, v, dk, dv, blocks, ratio, attn_scale, live_end, 0, 0);
}

/// Split count for placed decode with `kb` picks of `ratio` keys and up to `max_dead` dead rows.
pub fn placedSplits(kb: c_int, ratio: c_int, max_dead: c_int) c_int {
    const max_tail = (ratio - 1) + max_dead + MAX_PLACED_PAST_DEAD;
    return @divTrunc(kb * ratio + max_tail + CH - 1, CH);
}

fn attendInner(s: mlx.mlx_stream, q: mlx.mlx_array, pk_opt: ?mlx.mlx_array, pv_opt: ?mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, dk_opt: ?mlx.mlx_array, dv_opt: ?mlx.mlx_array, blocks: mlx.mlx_array, ratio: c_int, attn_scale: f32, live_end_opt: ?mlx.mlx_array, dead_end: c_int, max_dead: c_int) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or q.ctx == null or k.ctx == null or v.ctx == null or blocks.ctx == null) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(blocks) != 3) return null;
    if (mlx.mlx_array_dtype(q) != .bfloat16 or mlx.mlx_array_dtype(k) != .bfloat16 or mlx.mlx_array_dtype(v) != .bfloat16) return null;
    if (mlx.mlx_array_dtype(blocks) != .int32) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const bs = mlx.getShape(blocks);
    if (!std.mem.eql(c_int, ks, mlx.getShape(v))) return null;
    if (qs[0] != 1 or qs[2] != 1 or qs[3] != BD or ks[0] != 1 or ks[3] != BD or bs[0] != 1 or bs[1] != 1) return null;
    if (!attn256Base16Aligned(k) or !attn256Base16Aligned(v)) return null;
    const hq = qs[1];
    const hk = ks[1];
    var total_kv: c_int = ks[2];
    const two_seg = pk_opt != null;
    if (two_seg) {
        const pk = pk_opt.?;
        const pv = pv_opt orelse return null;
        if (pk.ctx == null or pv.ctx == null) return null;
        if (mlx.mlx_array_ndim(pk) != 4 or mlx.mlx_array_ndim(pv) != 4) return null;
        if (mlx.mlx_array_dtype(pk) != .bfloat16 or mlx.mlx_array_dtype(pv) != .bfloat16) return null;
        const pks = mlx.getShape(pk);
        if (!std.mem.eql(c_int, pks, mlx.getShape(pv))) return null;
        if (pks[0] != 1 or pks[1] != hk or pks[2] <= 0 or pks[3] != BD) return null;
        if (ks[2] <= 0) return null;
        if (!attn256Base16Aligned(pk) or !attn256Base16Aligned(pv)) return null;
        total_kv += pks[2];
    }
    // An input under 8 elements binds in `constant` space, where the kernel's `device int*` fails to compile.
    if (hk <= 0 or ratio <= 0 or bs[2] < 8 or @rem(hq, hk) != 0 or @divTrunc(hq, hk) > 32 or @rem(CH, ratio) != 0) return null;

    const use_draft = dk_opt != null;
    var dk_arg: mlx.mlx_array = k;
    var dv_arg: mlx.mlx_array = v;
    if (use_draft) {
        const dk = dk_opt.?;
        const dv = dv_opt orelse return null;
        if (dk.ctx == null or dv.ctx == null or mlx.mlx_array_ndim(dk) != 4 or mlx.mlx_array_ndim(dv) != 4) return null;
        if (mlx.mlx_array_dtype(dk) != .bfloat16 or mlx.mlx_array_dtype(dv) != .bfloat16) return null;
        const dks = mlx.getShape(dk);
        if (!std.mem.eql(c_int, dks, mlx.getShape(dv))) return null;
        if (dks[0] != 1 or dks[1] != hk or dks[2] <= 0 or dks[2] > MAX_PLACED_PAST_DEAD or dks[3] != BD) return null;
        dk_arg = dk;
        dv_arg = dv;
    }

    var owned_place: ?mlx.mlx_array = null;
    defer if (owned_place) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    const placed: c_int = if (live_end_opt != null) 1 else 0;
    var ns: c_int = @divTrunc(bs[2] * ratio + ratio - 1 + CH - 1, CH);
    var place_arg: mlx.mlx_array = undefined;
    if (live_end_opt) |le| {
        if (le.ctx == null or max_dead < 0) return null;
        if (use_draft) {
            ns = placedSplits(bs[2], ratio, 0);
        } else {
            if (dead_end <= 0 or dead_end > total_kv) return null;
            if (total_kv - dead_end > MAX_PLACED_PAST_DEAD) return null;
            ns = placedSplits(bs[2], ratio, max_dead);
        }
        var le1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(le1);
        try mlx.check(mlx.mlx_reshape(&le1, le, &[_]c_int{1}, 1, s));
        var le_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(le_i32);
        try mlx.check(mlx.mlx_astype(&le_i32, le1, .int32, s));
        const de_data = [_]i32{if (use_draft) 0 else @intCast(dead_end)};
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

    if (merge_kernel == null) {
        merge_kernel = try newKernel("msv_qsa_dec_merge", &.{ "pacc", "pml" }, &.{"out"}, MERGE_SOURCE);
    }
    const pk_kern = if (two_seg) blk: {
        if (parts_2seg_kernel == null) {
            parts_2seg_kernel = try newKernelWithHeader("msv_qsa_dec_parts_2seg", &.{ "q", "scl", "blocks", "pk", "pv", "k", "v", "dk", "dv", "place" }, &.{ "pacc", "pml" }, PARTS_SOURCE, TWO_SEG_HEADER);
        }
        break :blk parts_2seg_kernel.?;
    } else blk: {
        if (parts_kernel == null) {
            parts_kernel = try newKernel("msv_qsa_dec_parts", &.{ "q", "scl", "blocks", "k", "v", "dk", "dv", "place" }, &.{ "pacc", "pml" }, PARTS_SOURCE);
        }
        break :blk parts_kernel.?;
    };
    const c = try configsFor(.{ .n = 1, .hq = hq, .hk = hk, .kb = bs[2], .ratio = ratio, .ns = ns, .placed = placed });

    const scl_data = [_]f32{attn_scale};
    const scl = mlx.mlx_array_new_data(&scl_data, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);
    var ins_buf: [10]mlx.mlx_array = undefined;
    const n_ins: usize = if (two_seg) blk: {
        ins_buf = .{ q_c, scl, b_c, pk_opt.?, pv_opt.?, k, v, dk_arg, dv_arg, place_arg };
        break :blk 10;
    } else blk: {
        ins_buf[0..8].* = .{ q_c, scl, b_c, k, v, dk_arg, dv_arg, place_arg };
        break :blk 8;
    };
    const in_vec = mlx.mlx_vector_array_new_data(&ins_buf, n_ins);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&parts, pk_kern, in_vec, c.parts, s));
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

fn sameEvaluatedBuffer(a: mlx.mlx_array, b: mlx.mlx_array) bool {
    var avail_a = false;
    var avail_b = false;
    if (mlx._mlx_array_is_available(&avail_a, a) != 0 or !avail_a) return false;
    if (mlx._mlx_array_is_available(&avail_b, b) != 0 or !avail_b) return false;
    const pa = mlx.mlx_array_data_bfloat16(a) orelse return false;
    const pb = mlx.mlx_array_data_bfloat16(b) orelse return false;
    return @intFromPtr(pa) == @intFromPtr(pb);
}

fn samePrefixBuffer(a: *const DenseKVView, b: *const DenseKVView) bool {
    const same_k = (a.prefix_k_ptr != 0 and a.prefix_k_ptr == b.prefix_k_ptr) or sameEvaluatedBuffer(a.prefix_k, b.prefix_k);
    const same_v = (a.prefix_v_ptr != 0 and a.prefix_v_ptr == b.prefix_v_ptr) or sameEvaluatedBuffer(a.prefix_v, b.prefix_v);
    return same_k and same_v;
}

fn rowContigCapOk(a: mlx.mlx_array, cap: c_int) bool {
    if (!attn256Base16Aligned(a)) return false;
    if (mlx.arrayStridesIfAvailable(a)) |st| {
        if (st[3] != 1 or st[2] != BD or st[1] != @as(i64, cap) * BD) return false;
    }
    return true;
}

/// Batched `[N, Hq, 1, 256]` bf16 decode over `N >= 2` split-prefix slots that share one
/// immutable `(prefix_k, prefix_v)` buffer and hold private `(tail_k, tail_v)` tails.
/// Chunks into launches of up to `MAX_SHARED_SLOTS` (11) slots each so all slots hit the
/// same shared prefix lines in L2/SLC without exceeding Metal's 31-buffer limit.
pub fn attendSharedSlots(
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    views: []const DenseKVView,
    blocks: []const mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
) !?mlx.mlx_array {
    const n = views.len;
    if (n < 2 or blocks.len != n or !mlx.streamIsGpu(s)) return null;
    if (q.ctx == null or mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_dtype(q) != .bfloat16) return null;
    const qs = mlx.getShape(q);
    if (qs[0] != @as(c_int, @intCast(n)) or qs[2] != 1 or qs[3] != BD) return null;
    const hq = qs[1];
    const v0 = &views[0];
    if (!v0.has_split_prefix or v0.has_quant_triple) return null;
    if (v0.prefix_k.ctx == null or v0.prefix_v.ctx == null) return null;
    if (mlx.mlx_array_ndim(v0.prefix_k) != 4 or mlx.mlx_array_ndim(v0.prefix_v) != 4) return null;
    if (mlx.mlx_array_dtype(v0.prefix_k) != .bfloat16 or mlx.mlx_array_dtype(v0.prefix_v) != .bfloat16) return null;
    const pks = mlx.getShape(v0.prefix_k);
    if (!std.mem.eql(c_int, pks, mlx.getShape(v0.prefix_v))) return null;
    const hk = pks[1];
    const pL = pks[2];
    const pCap = v0.prefix_cap;
    if (pks[0] != 1 or hk <= 0 or pL <= 0 or pks[3] != BD or pCap < pL) return null;
    if (ratio <= 0 or @rem(hq, hk) != 0 or @divTrunc(hq, hk) > 32 or @rem(CH, ratio) != 0) return null;
    if (!rowContigCapOk(v0.prefix_k, pCap) or !rowContigCapOk(v0.prefix_v, pCap)) return null;

    if (blocks[0].ctx == null or mlx.mlx_array_ndim(blocks[0]) != 3 or mlx.mlx_array_dtype(blocks[0]) != .int32) return null;
    const bs = mlx.getShape(blocks[0]);
    if (bs[0] != 1 or bs[1] != 1 or bs[2] < 8) return null;

    for (views, blocks, 0..) |*vw, blk, i| {
        if (!vw.has_split_prefix or vw.has_quant_triple) return null;
        if (vw.prefix_k.ctx == null or vw.prefix_v.ctx == null or vw.tail_k.ctx == null or vw.tail_v.ctx == null) return null;
        if (vw.prefix_cap != pCap or !std.mem.eql(c_int, mlx.getShape(vw.prefix_k), pks) or !std.mem.eql(c_int, mlx.getShape(vw.prefix_v), pks)) return null;
        if (i > 0 and !samePrefixBuffer(vw, v0)) return null;
        if (mlx.mlx_array_ndim(vw.tail_k) != 4 or mlx.mlx_array_ndim(vw.tail_v) != 4) return null;
        if (mlx.mlx_array_dtype(vw.tail_k) != .bfloat16 or mlx.mlx_array_dtype(vw.tail_v) != .bfloat16) return null;
        const tks = mlx.getShape(vw.tail_k);
        if (!std.mem.eql(c_int, tks, mlx.getShape(vw.tail_v))) return null;
        if (tks[0] != 1 or tks[1] != hk or tks[2] <= 0 or tks[3] != BD or vw.kv_cap < tks[2]) return null;
        if (!rowContigCapOk(vw.tail_k, vw.kv_cap) or !rowContigCapOk(vw.tail_v, vw.kv_cap)) return null;
        if (blk.ctx == null or mlx.mlx_array_ndim(blk) != 3 or mlx.mlx_array_dtype(blk) != .int32) return null;
        if (!std.mem.eql(c_int, mlx.getShape(blk), bs)) return null;
    }

    if (n <= MAX_SHARED_SLOTS) {
        return try attendSharedSlotsChunk(s, q, views, blocks, hq, hk, bs[2], pL, pCap, ratio, attn_scale);
    }

    const max_chunks = (n + MAX_SHARED_SLOTS - 2) / (MAX_SHARED_SLOTS - 1) + 1;
    var chunks = try allocator.alloc(mlx.mlx_array, max_chunks);
    defer allocator.free(chunks);
    var built: usize = 0;
    errdefer for (chunks[0..built]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var off: usize = 0;
    while (off < n) {
        const left = n - off;
        const cn: usize = if (left == MAX_SHARED_SLOTS + 1) MAX_SHARED_SLOTS - 1 else @min(left, MAX_SHARED_SLOTS);
        var q_sub = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_sub);
        try mlx.check(mlx.mlx_slice(
            &q_sub,
            q,
            &[_]c_int{ @intCast(off), 0, 0, 0 },
            4,
            &[_]c_int{ @intCast(off + cn), hq, 1, BD },
            4,
            &[_]c_int{ 1, 1, 1, 1 },
            4,
            s,
        ));
        chunks[built] = try attendSharedSlotsChunk(s, q_sub, views[off..][0..cn], blocks[off..][0..cn], hq, hk, bs[2], pL, pCap, ratio, attn_scale);
        built += 1;
        off += cn;
    }
    const out_vec = mlx.mlx_vector_array_new_data(chunks.ptr, built);
    defer _ = mlx.mlx_vector_array_free(out_vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, out_vec, 0, s));
    for (chunks[0..built]) |a| _ = mlx.mlx_array_free(a);
    return out;
}

fn attendSharedSlotsChunk(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    views: []const DenseKVView,
    blocks: []const mlx.mlx_array,
    hq: c_int,
    hk: c_int,
    kb: c_int,
    pL: c_int,
    pCap: c_int,
    ratio: c_int,
    attn_scale: f32,
) !mlx.mlx_array {
    const n = views.len;
    std.debug.assert(n >= 2 and n <= MAX_SHARED_SLOTS);
    if (merge_kernel == null) {
        merge_kernel = try newKernel("msv_qsa_dec_merge", &.{ "pacc", "pml" }, &.{"out"}, MERGE_SOURCE);
    }
    if (shared_slots_kernel == null) {
        const names = comptime sharedSlotInputNames();
        shared_slots_kernel = try newKernel("msv_qsa_dec_parts_shared_slots", &names, &.{ "pacc", "pml" }, SHARED_SLOTS_SOURCE);
    }
    const ns: c_int = @divTrunc(kb * ratio + ratio - 1 + CH - 1, CH);
    const c = try configsFor(.{ .n = @intCast(n), .hq = hq, .hk = hk, .kb = kb, .ratio = ratio, .ns = ns, .placed = 0 });

    var q_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_c);
    try mlx.check(mlx.mlx_contiguous(&q_c, q, false, s));

    const bvec = mlx.mlx_vector_array_new_data(blocks.ptr, n);
    defer _ = mlx.mlx_vector_array_free(bvec);
    var b_cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_cat);
    try mlx.check(mlx.mlx_concatenate_axis(&b_cat, bvec, 0, s));
    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    try mlx.check(mlx.mlx_contiguous(&b_c, b_cat, false, s));

    const scl_data = [_]f32{attn_scale};
    const scl = mlx.mlx_array_new_data(&scl_data, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(scl);

    var meta: [5 + 2 * MAX_SHARED_SLOTS]i32 = @splat(0);
    meta[0] = hq;
    meta[1] = hk;
    meta[2] = pL;
    meta[3] = pCap;
    meta[4] = @intCast(n);
    var ins: [6 + 2 * MAX_SHARED_SLOTS]mlx.mlx_array = undefined;
    ins[0] = q_c;
    ins[1] = scl;
    ins[2] = b_c;
    ins[3] = views[0].prefix_k;
    ins[4] = views[0].prefix_v;
    for (0..MAX_SHARED_SLOTS) |i| {
        const src = if (i < n) &views[i] else &views[0];
        meta[5 + 2 * i] = mlx.getShape(src.tail_k)[2];
        meta[6 + 2 * i] = src.kv_cap;
        ins[5 + 2 * i] = src.tail_k;
        ins[5 + 2 * i + 1] = src.tail_v;
    }
    const meta_arr = mlx.mlx_array_new_data(&meta, &[_]c_int{meta.len}, 1, .int32);
    defer _ = mlx.mlx_array_free(meta_arr);
    ins[5 + 2 * MAX_SHARED_SLOTS] = meta_arr;

    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&parts, shared_slots_kernel.?, in_vec, c.parts, s));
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

// Bar: two-segment single-slot decode, placed decode, and shared-prefix batched decode (including N > 11 chunking)
// are bit-identical to contiguous single-buffer decode across non-aligned prefix/tail boundaries.
test "qsa decode: two-segment and shared-prefix batched slots are bit-identical to contiguous attend" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const hq: usize = 16;
    const hk: usize = 2;
    const kb: usize = 32;
    const ratio: usize = 4;
    const scale: f32 = 1.0 / 16.0;
    const pL: usize = 163; // intentionally not a multiple of RATIO
    const pCap: usize = 256;

    const pk_full = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(pCap), BD }, 7001);
    defer _ = mlx.mlx_array_free(pk_full);
    const pv_full = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(pCap), BD }, 7002);
    defer _ = mlx.mlx_array_free(pv_full);
    try mlx.check(mlx.mlx_array_eval(pk_full));
    try mlx.check(mlx.mlx_array_eval(pv_full));
    const pk_ptr = @intFromPtr(mlx.mlx_array_data_bfloat16(pk_full).?);
    const pv_ptr = @intFromPtr(mlx.mlx_array_data_bfloat16(pv_full).?);

    var pk_view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pk_view);
    var pv_view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pv_view);
    try mlx.check(mlx.mlx_slice(&pk_view, pk_full, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, @intCast(hk), @intCast(pL), BD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
    try mlx.check(mlx.mlx_slice(&pv_view, pv_full, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, @intCast(hk), @intCast(pL), BD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));

    // Exercise N = 16 (> MAX_SHARED_SLOTS = 11) so chunking + single-slot parity are both verified.
    const N: usize = 16;
    var tk_fulls: [N]mlx.mlx_array = undefined;
    var tv_fulls: [N]mlx.mlx_array = undefined;
    var tk_views: [N]mlx.mlx_array = undefined;
    var tv_views: [N]mlx.mlx_array = undefined;
    var views: [N]DenseKVView = undefined;
    var blks: [N]mlx.mlx_array = undefined;
    var qs: [N]mlx.mlx_array = undefined;
    var refs: [N]mlx.mlx_array = undefined;
    var built: usize = 0;
    defer for (0..built) |i| {
        _ = mlx.mlx_array_free(tk_fulls[i]);
        _ = mlx.mlx_array_free(tv_fulls[i]);
        _ = mlx.mlx_array_free(tk_views[i]);
        _ = mlx.mlx_array_free(tv_views[i]);
        _ = mlx.mlx_array_free(blks[i]);
        _ = mlx.mlx_array_free(qs[i]);
        _ = mlx.mlx_array_free(refs[i]);
    };

    var prng = std.Random.DefaultPrng.init(0x5A1725E6);
    const rnd = prng.random();
    for (0..N) |i| {
        const tL: usize = 17 + i * 5;
        const tCap: usize = 128;
        tk_fulls[i] = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(tCap), BD }, 7100 + i);
        tv_fulls[i] = try randomBf16(s, &[_]c_int{ 1, @intCast(hk), @intCast(tCap), BD }, 7200 + i);
        tk_views[i] = mlx.mlx_array_new();
        tv_views[i] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&tk_views[i], tk_fulls[i], &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, @intCast(hk), @intCast(tL), BD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        try mlx.check(mlx.mlx_slice(&tv_views[i], tv_fulls[i], &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, @intCast(hk), @intCast(tL), BD }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        qs[i] = try randomBf16(s, &[_]c_int{ 1, @intCast(hq), 1, BD }, 7300 + i);

        const kv = pL + tL;
        const nb = kv / ratio;
        var pool = try testing.allocator.alloc(i32, nb);
        defer testing.allocator.free(pool);
        for (pool, 0..) |*p, idx| p.* = @intCast(idx);
        rnd.shuffle(i32, pool);
        var sel: [kb]i32 = undefined;
        @memcpy(&sel, pool[0..kb]);
        std.mem.sort(i32, &sel, {}, std.sort.asc(i32));
        blks[i] = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, @intCast(kb) }, 3, .int32);

        // Contiguous reference KV = concat([pk_view, tk_view]).
        const k_parts = [_]mlx.mlx_array{ pk_view, tk_views[i] };
        const k_vec = mlx.mlx_vector_array_new_data(&k_parts, 2);
        defer _ = mlx.mlx_vector_array_free(k_vec);
        var k_cat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_cat);
        try mlx.check(mlx.mlx_concatenate_axis(&k_cat, k_vec, 2, s));
        const v_parts = [_]mlx.mlx_array{ pv_view, tv_views[i] };
        const v_vec = mlx.mlx_vector_array_new_data(&v_parts, 2);
        defer _ = mlx.mlx_vector_array_free(v_vec);
        var v_cat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_cat);
        try mlx.check(mlx.mlx_concatenate_axis(&v_cat, v_vec, 2, s));

        refs[i] = (try attend(s, qs[i], k_cat, v_cat, blks[i], @intCast(ratio), scale)) orelse return error.KernelDeclined;
        built = i + 1;

        // Check single-slot attendTwoSeg bit-identity.
        const solo = (try attendTwoSeg(s, qs[i], pk_view, pv_view, tk_views[i], tv_views[i], blks[i], @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(solo);
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, solo, refs[i], false, s));
        var same = false;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try testing.expect(same);

        // Also check placed two-segment on slot 0.
        if (i == 0) {
            const le = mlx.mlx_array_new_int(@intCast(kv - 5));
            defer _ = mlx.mlx_array_free(le);
            const p_ref = (try attendPlaced(s, qs[0], k_cat, v_cat, blks[0], @intCast(ratio), scale, le, @intCast(kv - 2), 8)) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(p_ref);
            const p_got = (try attendPlacedTwoSeg(s, qs[0], pk_view, pv_view, tk_views[0], tv_views[0], blks[0], @intCast(ratio), scale, le, @intCast(kv - 2), 8)) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(p_got);
            var peq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(peq);
            try mlx.check(mlx.mlx_array_equal(&peq, p_got, p_ref, false, s));
            var psame = false;
            try mlx.check(mlx.mlx_array_item_bool(&psame, peq));
            try testing.expect(psame);
        }

        views[i] = .{
            .k = .{ .ctx = null },
            .v = .{ .ctx = null },
            .owned = false,
            .prefix_k = pk_view,
            .prefix_v = pv_view,
            .tail_k = tk_views[i],
            .tail_v = tv_views[i],
            .has_split_prefix = true,
            .prefix_cap = @intCast(pCap),
            .kv_cap = @intCast(tCap),
            .prefix_k_ptr = pk_ptr,
            .prefix_v_ptr = pv_ptr,
        };
    }

    // Check batched attendSharedSlots across N = 2, 11, 16 slots (bit-identical to solo refs).
    for ([_]usize{ 2, MAX_SHARED_SLOTS, N }) |cnt| {
        const q_vec = mlx.mlx_vector_array_new_data(&qs, cnt);
        defer _ = mlx.mlx_vector_array_free(q_vec);
        var q_stack = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_stack);
        try mlx.check(mlx.mlx_concatenate_axis(&q_stack, q_vec, 0, s));

        const r_vec = mlx.mlx_vector_array_new_data(&refs, cnt);
        defer _ = mlx.mlx_vector_array_free(r_vec);
        var r_stack = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(r_stack);
        try mlx.check(mlx.mlx_concatenate_axis(&r_stack, r_vec, 0, s));

        const got = (try attendSharedSlots(testing.allocator, s, q_stack, views[0..cnt], blks[0..cnt], @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(got);
        var eq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eq);
        try mlx.check(mlx.mlx_array_equal(&eq, got, r_stack, false, s));
        var same = false;
        try mlx.check(mlx.mlx_array_item_bool(&same, eq));
        try testing.expect(same);
    }
}
