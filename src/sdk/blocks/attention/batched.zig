//! sdk/blocks/attention/batched.
//! Owns BATCHED_PER_SLOT_ATTN_MIN_KV, batchedAttnPerSlot, descBatchedAttn, perSlotAttn, QUANT_SPLIT_SOURCE, and MERGE_SOURCE.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const device = @import("../../../mlx/device.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const KernelCfgCache = @import("../../../mlx/kernel_cache.zig").KernelCfgCache;
const log = @import("../../util/log.zig");
const MAX_BATCH_ROWS = @import("../../bases/run.zig").MAX_BATCH_ROWS;
const axisView = @import("../../../mlx/array.zig").axisView;
const fusedSdpa256Prefill = @import("attn256.zig").fusedSdpa256Prefill;
const dualDieArch = @import("../linear/verify_projection.zig").dualDieArch;
const verifyArch = @import("../linear/verify_projection.zig").verifyArch;
const kvAttnFusedEligible = @import("kv_quant_attn.zig").kvAttnFusedEligible;
const kvAttnVerifyEligible = @import("kv_quant_attn.zig").kvAttnVerifyEligible;
const KV_ATTN_FUSED_MIN_TK = @import("kv_quant_attn.zig").KV_ATTN_FUSED_MIN_TK;
const logKvAttnFusedEngaged = @import("kv_quant_attn.zig").logKvAttnFusedEngaged;
const qkvAttnDecodeKernel = @import("kv_quant_attn.zig").qkvAttnDecodeKernel;
const qkvAttnVerifyKernel = @import("kv_quant_attn.zig").qkvAttnVerifyKernel;
const kv_quant = @import("kv_quant.zig");
const DenseKVView = @import("kv_view.zig").DenseKVView;
const sdpaForceFused = @import("sdpa.zig").sdpaForceFused;
const splitCausalSdpa = @import("sdpa.zig").splitCausalSdpa;

/// Longest slot view at or past which a batched group attends per slot: below it one
/// stacked dispatch is cheaper than N, above it the pad + concat copy dominates.
pub const BATCHED_PER_SLOT_ATTN_MIN_KV: c_int = 1024;

pub const QUANT_CHUNK_MAX: usize = 4;
pub const SYM8_CHUNK_MAX: usize = 6;
pub const DESC_CHUNK_CAP: usize = @max(QUANT_CHUNK_MAX, SYM8_CHUNK_MAX);
pub const MERGE_MAX_CHUNKS: usize = 4;
pub const DESC_MAX_SLOTS: usize = QUANT_CHUNK_MAX * MERGE_MAX_CHUNKS;
pub const DESC_MAX_KV: c_int = 32768;
pub const DESC_MAX_NSG: c_int = 12;
pub const DESC_MAX_WORK: usize = 256;

pub const QUANT_SPLIT_SOURCE = kernelSource("kernels/attention/batched_desc_quant_split.metal");
pub const SYM8_SPLIT_SOURCE = kernelSource("kernels/attention/batched_desc_sym8_split.metal");
pub const MERGE_SOURCE = kernelSource("kernels/attention/batched_desc_merge.metal");

pub fn batchedAttnPerSlot(views: []const DenseKVView) bool {
    for (views) |dv| {
        const src = if (dv.k.ctx != null) dv.k else dv.k_triple_q;
        if (src.ctx != null and mlx.mlx_array_ndim(src) >= 3 and mlx.getShape(src)[2] >= BATCHED_PER_SLOT_ATTN_MIN_KV) return true;
    }
    return false;
}

pub const RowLayout = struct { nsg: c_int, r_per_tg: c_int };

pub fn descRowLayout(gqa: c_int) RowLayout {
    const nsg = @min(gqa, DESC_MAX_NSG);
    const r_per_tg = @divTrunc(gqa + nsg - 1, nsg);
    return .{ .nsg = nsg, .r_per_tg = r_per_tg };
}

pub const WorkItem = struct { bb: i32, s0: i32, s1: i32 };
pub const SlotRange = struct { start: i32, count: i32 };
pub const WorkPlan = struct {
    total_work: usize,
    items: [DESC_MAX_WORK]WorkItem,
    slots: [DESC_CHUNK_CAP]SlotRange,
};

/// Distributes contiguous split-K tiles proportionally to each slot's KV length
/// so short and long slots finish together and keep the GPU busy.
pub fn descBuildWorkPlan(lens: []const c_int, hq: c_int, hkv: c_int) WorkPlan {
    const c_len = lens.len;
    std.debug.assert(c_len >= 1 and c_len <= DESC_CHUNK_CAP);
    var plan: WorkPlan = .{ .total_work = 0, .items = undefined, .slots = undefined };
    var counts: [DESC_CHUNK_CAP]c_int = @splat(1);
    var max_cnt: [DESC_CHUNK_CAP]c_int = undefined;
    var total_work: usize = c_len;
    var total_kv: i64 = 0;
    for (lens, 0..) |len, i| {
        max_cnt[i] = @max(1, @divTrunc(len + 31, 32));
        total_kv += len;
    }
    const want_by_kv: c_int = @intCast(@max(@as(i64, 1), @divTrunc(total_kv + 255, 256)));
    const want_by_gpu: c_int = @divTrunc(640 + hkv - 1, hkv);
    const target_by_gpu: usize = @intCast(std.math.clamp(@max(want_by_gpu, want_by_kv), @as(c_int, 64), @as(c_int, @intCast(DESC_MAX_WORK))));
    while (total_work < target_by_gpu) {
        var best: ?usize = null;
        var best_per: c_int = 0;
        for (0..c_len) |bb| {
            if (counts[bb] >= max_cnt[bb]) continue;
            const per = @divTrunc(lens[bb] + counts[bb] - 1, counts[bb]);
            if (per > best_per) {
                best_per = per;
                best = bb;
            }
        }
        const b = best orelse break;
        counts[b] += 1;
        total_work += 1;
    }
    var w: usize = 0;
    for (0..c_len) |bb| {
        const cnt: usize = @intCast(counts[bb]);
        const len = lens[bb];
        const step = @divTrunc(len + counts[bb] - 1, counts[bb]);
        plan.slots[bb] = .{ .start = @intCast(w), .count = counts[bb] };
        for (0..cnt) |j| {
            const s0: c_int = @min(len, @as(c_int, @intCast(j)) * step);
            const s1: c_int = @min(len, s0 + step);
            plan.items[w] = .{ .bb = @intCast(bb), .s0 = s0, .s1 = s1 };
            w += 1;
        }
    }
    // Keep pml >= 8 floats so MLX always binds it in the Metal device address space.
    while (w * @as(usize, @intCast(hq)) * 2 < 8 and w < DESC_MAX_WORK) {
        plan.items[w] = .{ .bb = 0, .s0 = 0, .s1 = 0 };
        w += 1;
    }
    plan.total_work = w;
    return plan;
}

var quant_split_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sym8_split_kernel: ?mlx.mlx_fast_metal_kernel = null;
var merge_kernel: ?mlx.mlx_fast_metal_kernel = null;

const QuantCfgKey = struct { work: c_int, hq: c_int, hkv: c_int, d: c_int, r_tg: c_int, nsg: c_int, bits: u8, gs: u32, dt: mlx.mlx_dtype };
const Sym8CfgKey = struct { work: c_int, hq: c_int, hkv: c_int, d: c_int, r_tg: c_int, nsg: c_int, gs: u32, dt: mlx.mlx_dtype };
const MergeCfgKey = struct { slots: c_int, hq: c_int, d: c_int, dt: mlx.mlx_dtype };

var quant_cfgs = KernelCfgCache(QuantCfgKey, 1, 16){};
var sym8_cfgs = KernelCfgCache(Sym8CfgKey, 1, 16){};
var merge_cfgs = KernelCfgCache(MergeCfgKey, 1, 16){};
var desc_quant_engaged_logged: bool = false;
var desc_sym8_engaged_logged: bool = false;

fn getNamedKernel(slot: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, src, "", false, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

pub const QUANT_INPUT_NAMES = blk: {
    var nm: [2 + 6 * QUANT_CHUNK_MAX][*:0]const u8 = undefined;
    nm[0] = "q";
    nm[1] = "meta";
    for (0..QUANT_CHUNK_MAX) |i| {
        nm[2 + i] = std.fmt.comptimePrint("kq{d}", .{i});
        nm[2 + QUANT_CHUNK_MAX + i] = std.fmt.comptimePrint("ksc{d}", .{i});
        nm[2 + 2 * QUANT_CHUNK_MAX + i] = std.fmt.comptimePrint("kbi{d}", .{i});
        nm[2 + 3 * QUANT_CHUNK_MAX + i] = std.fmt.comptimePrint("vq{d}", .{i});
        nm[2 + 4 * QUANT_CHUNK_MAX + i] = std.fmt.comptimePrint("vsc{d}", .{i});
        nm[2 + 5 * QUANT_CHUNK_MAX + i] = std.fmt.comptimePrint("vbi{d}", .{i});
    }
    break :blk nm;
};

pub const SYM8_INPUT_NAMES = blk: {
    var nm: [2 + 4 * SYM8_CHUNK_MAX][*:0]const u8 = undefined;
    nm[0] = "q";
    nm[1] = "meta";
    for (0..SYM8_CHUNK_MAX) |i| {
        nm[2 + i] = std.fmt.comptimePrint("kq{d}", .{i});
        nm[2 + SYM8_CHUNK_MAX + i] = std.fmt.comptimePrint("ksc{d}", .{i});
        nm[2 + 2 * SYM8_CHUNK_MAX + i] = std.fmt.comptimePrint("vq{d}", .{i});
        nm[2 + 3 * SYM8_CHUNK_MAX + i] = std.fmt.comptimePrint("vsc{d}", .{i});
    }
    break :blk nm;
};

pub const MERGE_INPUT_NAMES = blk: {
    var nm: [2 * MERGE_MAX_CHUNKS + 1][*:0]const u8 = undefined;
    for (0..MERGE_MAX_CHUNKS) |i| {
        nm[2 * i] = std.fmt.comptimePrint("pacc{d}", .{i});
        nm[2 * i + 1] = std.fmt.comptimePrint("pml{d}", .{i});
    }
    nm[2 * MERGE_MAX_CHUNKS] = "meta";
    break :blk nm;
};

const SlotMeta = struct { kv_len: c_int, cap: c_int };
pub const MergeSlot = struct { ch: i32, w_start: i32, w_count: i32 };

pub fn mergeChunks(
    s: mlx.mlx_stream,
    paccs: []const mlx.mlx_array,
    pmls: []const mlx.mlx_array,
    merge_slots: []const MergeSlot,
    hq: c_int,
    d: c_int,
    dt: mlx.mlx_dtype,
) !mlx.mlx_array {
    const nch = paccs.len;
    const n_total: c_int = @intCast(merge_slots.len);
    std.debug.assert(nch >= 1 and nch <= MERGE_MAX_CHUNKS and pmls.len == nch and merge_slots.len <= DESC_MAX_SLOTS);
    const mk = try getNamedKernel(&merge_kernel, "msv_batched_desc_merge", &MERGE_INPUT_NAMES, &.{"out"}, MERGE_SOURCE);
    const key = MergeCfgKey{ .slots = n_total, .hq = hq, .d = d, .dt = dt };
    const cfg = if (merge_cfgs.get(key)) |cached| cached[0] else blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ n_total, hq, 1, d }, 4, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32 * 4, hq, n_total));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32 * 4, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "D", d));
        merge_cfgs.put(key, .{c});
        break :blk c;
    };
    var meta_buf: [2 + 3 * DESC_MAX_SLOTS]i32 = @splat(0);
    meta_buf[0] = n_total;
    meta_buf[1] = hq;
    for (merge_slots, 0..) |ms, i| {
        meta_buf[2 + 3 * i] = ms.ch;
        meta_buf[2 + 3 * i + 1] = ms.w_start;
        meta_buf[2 + 3 * i + 2] = ms.w_count;
    }
    const meta_len: usize = @max(@as(usize, 8), 2 + 3 * merge_slots.len);
    const meta = mlx.mlx_array_new_data(&meta_buf, &[_]c_int{@intCast(meta_len)}, 1, .int32);
    defer _ = mlx.mlx_array_free(meta);

    var ins: [2 * MERGE_MAX_CHUNKS + 1]mlx.mlx_array = undefined;
    for (0..MERGE_MAX_CHUNKS) |i| {
        const src_i = if (i < nch) i else 0;
        ins[2 * i] = paccs[src_i];
        ins[2 * i + 1] = pmls[src_i];
    }
    ins[2 * MERGE_MAX_CHUNKS] = meta;
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, mk, in_vec, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}

fn sliceSlotBatch(s: mlx.mlx_stream, q: mlx.mlx_array, start: usize, end: usize) !mlx.mlx_array {
    const sh = mlx.getShape(q);
    if (start == 0 and end == @as(usize, @intCast(sh[0]))) {
        var out = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&out, q));
        return out;
    }
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const st = [_]c_int{ @intCast(start), 0, 0, 0 };
    const sp = [_]c_int{ @intCast(end), sh[1], sh[2], sh[3] };
    const sr = [_]c_int{ 1, 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&out, q, &st, 4, &sp, 4, &sr, 4, s));
    return out;
}

fn quantSplitConfig(
    total_w: c_int,
    hq: c_int,
    hkv: c_int,
    d: c_int,
    rl: RowLayout,
    bits: u8,
    gs: u32,
    dt: mlx.mlx_dtype,
) !mlx.mlx_fast_metal_kernel_config {
    const key = QuantCfgKey{ .work = total_w, .hq = hq, .hkv = hkv, .d = d, .r_tg = rl.r_per_tg, .nsg = rl.nsg, .bits = bits, .gs = gs, .dt = dt };
    if (quant_cfgs.get(key)) |cached| return cached[0];
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ total_w, hq, d }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ total_w, hq, 2 }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, total_w * 32 * rl.nsg, hkv, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32 * rl.nsg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "D", d));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "R", rl.r_per_tg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", rl.nsg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BITS", @intCast(bits)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GS", @intCast(gs)));
    quant_cfgs.put(key, .{c});
    return c;
}

fn runQuantGroup(
    s: mlx.mlx_stream,
    q_c: mlx.mlx_array,
    views: []const DenseKVView,
    slots_meta: []const SlotMeta,
    hq: c_int,
    hkv: c_int,
    d: c_int,
    bits: u8,
    gs: u32,
    dt: mlx.mlx_dtype,
    scale: f32,
) !mlx.mlx_array {
    const n = views.len;
    const gqa = @divExact(hq, hkv);
    const rl = descRowLayout(gqa);
    const sk = try getNamedKernel(&quant_split_kernel, "msv_batched_desc_quant_split", &QUANT_INPUT_NAMES, &.{ "pacc", "pml" }, QUANT_SPLIT_SOURCE);

    const n_chunks = (n + QUANT_CHUNK_MAX - 1) / QUANT_CHUNK_MAX;
    var paccs: [MERGE_MAX_CHUNKS]mlx.mlx_array = @splat(.{ .ctx = null });
    var pmls: [MERGE_MAX_CHUNKS]mlx.mlx_array = @splat(.{ .ctx = null });
    var made: usize = 0;
    defer for (0..made) |i| {
        _ = mlx.mlx_array_free(paccs[i]);
        _ = mlx.mlx_array_free(pmls[i]);
    };
    var merge_slots: [MAX_BATCH_ROWS]MergeSlot = undefined;
    const scale_bits: i32 = @bitCast(scale);
    const work_off: c_int = 7 + 2 * QUANT_CHUNK_MAX;

    var start: usize = 0;
    for (0..n_chunks) |ch| {
        const rem_chunks = n_chunks - ch;
        const rem_slots = n - start;
        const c_len = (rem_slots + rem_chunks - 1) / rem_chunks;
        const end = start + c_len;

        var lens: [QUANT_CHUNK_MAX]c_int = undefined;
        for (0..c_len) |i| lens[i] = slots_meta[start + i].kv_len;
        const plan = descBuildWorkPlan(lens[0..c_len], hq, hkv);
        const total_w: c_int = @intCast(plan.total_work);

        const q_sub = try sliceSlotBatch(s, q_c, start, end);
        defer _ = mlx.mlx_array_free(q_sub);
        const cfg = try quantSplitConfig(total_w, hq, hkv, d, rl, bits, gs, dt);

        var meta_buf: [7 + 2 * QUANT_CHUNK_MAX + 3 * DESC_MAX_WORK]i32 = @splat(0);
        meta_buf[0] = total_w;
        meta_buf[1] = hq;
        meta_buf[3] = gqa;
        meta_buf[4] = scale_bits;
        meta_buf[6] = work_off;
        var ins: [2 + 6 * QUANT_CHUNK_MAX]mlx.mlx_array = undefined;
        ins[0] = q_sub;
        for (0..QUANT_CHUNK_MAX) |i| {
            const idx = if (i < c_len) start + i else start;
            meta_buf[7 + 2 * i] = slots_meta[idx].kv_len;
            meta_buf[7 + 2 * i + 1] = slots_meta[idx].cap;
            ins[2 + i] = views[idx].k_triple_q;
            ins[2 + QUANT_CHUNK_MAX + i] = views[idx].k_triple_scales;
            ins[2 + 2 * QUANT_CHUNK_MAX + i] = views[idx].k_triple_biases;
            ins[2 + 3 * QUANT_CHUNK_MAX + i] = views[idx].v_triple_q;
            ins[2 + 4 * QUANT_CHUNK_MAX + i] = views[idx].v_triple_scales;
            ins[2 + 5 * QUANT_CHUNK_MAX + i] = views[idx].v_triple_biases;
        }
        for (0..plan.total_work) |w| {
            meta_buf[@as(usize, @intCast(work_off)) + 3 * w] = plan.items[w].bb;
            meta_buf[@as(usize, @intCast(work_off)) + 3 * w + 1] = plan.items[w].s0;
            meta_buf[@as(usize, @intCast(work_off)) + 3 * w + 2] = plan.items[w].s1;
        }
        for (0..c_len) |i| {
            merge_slots[start + i] = .{ .ch = @intCast(ch), .w_start = plan.slots[i].start, .w_count = plan.slots[i].count };
        }
        const meta_len: usize = @as(usize, @intCast(work_off)) + 3 * plan.total_work;
        const meta = mlx.mlx_array_new_data(&meta_buf, &[_]c_int{@intCast(meta_len)}, 1, .int32);
        defer _ = mlx.mlx_array_free(meta);
        ins[1] = meta;

        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var outs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outs);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, sk, in_vec, cfg, s));
        paccs[ch] = mlx.mlx_array_new();
        pmls[ch] = mlx.mlx_array_new();
        made = ch + 1;
        try mlx.check(mlx.mlx_vector_array_get(&paccs[ch], outs, 0));
        try mlx.check(mlx.mlx_vector_array_get(&pmls[ch], outs, 1));
        start = end;
    }

    return mergeChunks(s, paccs[0..n_chunks], pmls[0..n_chunks], merge_slots[0..n], hq, d, dt);
}

fn sym8SplitConfig(
    total_w: c_int,
    hq: c_int,
    hkv: c_int,
    d: c_int,
    rl: RowLayout,
    gs: u32,
    dt: mlx.mlx_dtype,
) !mlx.mlx_fast_metal_kernel_config {
    const key = Sym8CfgKey{ .work = total_w, .hq = hq, .hkv = hkv, .d = d, .r_tg = rl.r_per_tg, .nsg = rl.nsg, .gs = gs, .dt = dt };
    if (sym8_cfgs.get(key)) |cached| return cached[0];
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ total_w, hq, d }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ total_w, hq, 2 }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, total_w * 32 * rl.nsg, hkv, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32 * rl.nsg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "D", d));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "R", rl.r_per_tg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", rl.nsg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GS", @intCast(gs)));
    sym8_cfgs.put(key, .{c});
    return c;
}

fn runSym8Group(
    s: mlx.mlx_stream,
    q_c: mlx.mlx_array,
    views: []const DenseKVView,
    slots_meta: []const SlotMeta,
    hq: c_int,
    hkv: c_int,
    d: c_int,
    gs: u32,
    dt: mlx.mlx_dtype,
    scale: f32,
) !mlx.mlx_array {
    const n = views.len;
    const gqa = @divExact(hq, hkv);
    const rl = descRowLayout(gqa);
    const sk = try getNamedKernel(&sym8_split_kernel, "msv_batched_desc_sym8_split", &SYM8_INPUT_NAMES, &.{ "pacc", "pml" }, SYM8_SPLIT_SOURCE);

    const n_chunks = (n + SYM8_CHUNK_MAX - 1) / SYM8_CHUNK_MAX;
    var paccs: [MERGE_MAX_CHUNKS]mlx.mlx_array = @splat(.{ .ctx = null });
    var pmls: [MERGE_MAX_CHUNKS]mlx.mlx_array = @splat(.{ .ctx = null });
    var made: usize = 0;
    defer for (0..made) |i| {
        _ = mlx.mlx_array_free(paccs[i]);
        _ = mlx.mlx_array_free(pmls[i]);
    };
    var merge_slots: [MAX_BATCH_ROWS]MergeSlot = undefined;
    const scale_bits: i32 = @bitCast(scale);
    const work_off: c_int = 7 + 2 * SYM8_CHUNK_MAX;

    var start: usize = 0;
    for (0..n_chunks) |ch| {
        const rem_chunks = n_chunks - ch;
        const rem_slots = n - start;
        const c_len = (rem_slots + rem_chunks - 1) / rem_chunks;
        const end = start + c_len;

        var lens: [SYM8_CHUNK_MAX]c_int = undefined;
        for (0..c_len) |i| lens[i] = slots_meta[start + i].kv_len;
        const plan = descBuildWorkPlan(lens[0..c_len], hq, hkv);
        const total_w: c_int = @intCast(plan.total_work);

        const q_sub = try sliceSlotBatch(s, q_c, start, end);
        defer _ = mlx.mlx_array_free(q_sub);
        const cfg = try sym8SplitConfig(total_w, hq, hkv, d, rl, gs, dt);

        var meta_buf: [7 + 2 * SYM8_CHUNK_MAX + 3 * DESC_MAX_WORK]i32 = @splat(0);
        meta_buf[0] = total_w;
        meta_buf[1] = hq;
        meta_buf[3] = gqa;
        meta_buf[4] = scale_bits;
        meta_buf[6] = work_off;
        var ins: [2 + 4 * SYM8_CHUNK_MAX]mlx.mlx_array = undefined;
        ins[0] = q_sub;
        for (0..SYM8_CHUNK_MAX) |i| {
            const idx = if (i < c_len) start + i else start;
            meta_buf[7 + 2 * i] = slots_meta[idx].kv_len;
            meta_buf[7 + 2 * i + 1] = slots_meta[idx].cap;
            ins[2 + i] = views[idx].k_triple_q;
            ins[2 + SYM8_CHUNK_MAX + i] = views[idx].k_triple_scales;
            ins[2 + 2 * SYM8_CHUNK_MAX + i] = views[idx].v_triple_q;
            ins[2 + 3 * SYM8_CHUNK_MAX + i] = views[idx].v_triple_scales;
        }
        for (0..plan.total_work) |w| {
            meta_buf[@as(usize, @intCast(work_off)) + 3 * w] = plan.items[w].bb;
            meta_buf[@as(usize, @intCast(work_off)) + 3 * w + 1] = plan.items[w].s0;
            meta_buf[@as(usize, @intCast(work_off)) + 3 * w + 2] = plan.items[w].s1;
        }
        for (0..c_len) |i| {
            merge_slots[start + i] = .{ .ch = @intCast(ch), .w_start = plan.slots[i].start, .w_count = plan.slots[i].count };
        }
        const meta_len: usize = @as(usize, @intCast(work_off)) + 3 * plan.total_work;
        const meta = mlx.mlx_array_new_data(&meta_buf, &[_]c_int{@intCast(meta_len)}, 1, .int32);
        defer _ = mlx.mlx_array_free(meta);
        ins[1] = meta;

        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var outs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outs);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, sk, in_vec, cfg, s));
        paccs[ch] = mlx.mlx_array_new();
        pmls[ch] = mlx.mlx_array_new();
        made = ch + 1;
        try mlx.check(mlx.mlx_vector_array_get(&paccs[ch], outs, 0));
        try mlx.check(mlx.mlx_vector_array_get(&pmls[ch], outs, 1));
        start = end;
    }

    return mergeChunks(s, paccs[0..n_chunks], pmls[0..n_chunks], merge_slots[0..n], hq, d, dt);
}

/// Measured on the Max (`g17s`) and the Ultra (`g17d`); the base M5 (`g17g`) is not.
fn isM5MaxOrUltra() bool {
    const g = device.deviceGeneration();
    const arch = verifyArch() orelse "";
    return g.gen == 17 and !g.phone and (dualDieArch(arch) or std.mem.endsWith(u8, arch, "s"));
}

/// GPU-descriptor multi-stream quantized batched attention: attends 2..16 slots with `.affine` 4/8-bit
/// KV caches and heterogeneous lengths on M5 Max/Ultra decode (`seq_len == 1`, 2048..32768 tokens, fused
/// reads, head_dim 128/256) in chunked split-K dispatches (4 slots/split, up to 4 chunks). Returns
/// null outside its envelope so callers fall back to `perSlotAttn`'s per-slot loop.
pub fn descBatchedAttn(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    views: []const DenseKVView,
    packed_reads: []const bool,
    seq_len: c_int,
    scale: f32,
) !?mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or !isM5MaxOrUltra() or seq_len != 1) return null;
    const n = views.len;
    if (n < 2 or n > DESC_MAX_SLOTS or packed_reads.len != n) return null;
    if (mlx.mlx_array_ndim(q) != 4) return null;
    const qs = mlx.getShape(q);
    if (qs[0] != @as(c_int, @intCast(n)) or qs[2] != 1) return null;
    const hq = qs[1];
    const d = qs[3];
    if (d != 128 and d != 256) return null;
    const dt = mlx.mlx_array_dtype(q);
    if (dt != .bfloat16 and dt != .float16) return null;

    const v0 = &views[0];
    if (!packed_reads[0]) return null;
    if (v0.isSym8()) {
        if (v0.bits != 8 or v0.group_size != kv_quant.sym_i8_group_size) return null;
        if (mlx.mlx_array_ndim(v0.k_triple_q) != 4) return null;
        const hkv = mlx.getShape(v0.k_triple_q)[1];
        if (hkv <= 0 or @rem(hq, hkv) != 0) return null;
        const kq_d = @divExact(d, 4);
        const ks_d = @divExact(d, @as(c_int, @intCast(v0.group_size)));

        var slots_meta: [DESC_MAX_SLOTS]SlotMeta = undefined;
        var max_kv: c_int = 0;
        for (views, 0..) |*dv, i| {
            if (!packed_reads[i] or !dv.isSym8()) return null;
            if (dv.bits != 8 or dv.group_size != v0.group_size) return null;
            const arrs = [4]mlx.mlx_array{
                dv.k_triple_q, dv.k_triple_scales,
                dv.v_triple_q, dv.v_triple_scales,
            };
            for (arrs) |a| {
                if (a.ctx == null or mlx.mlx_array_ndim(a) != 4 or mlx.mlx_array_size(a) < 8) return null;
            }
            if (mlx.mlx_array_dtype(dv.k_triple_q) != .uint32 or mlx.mlx_array_dtype(dv.v_triple_q) != .uint32) return null;
            if (mlx.mlx_array_dtype(dv.k_triple_scales) != .float16 or mlx.mlx_array_dtype(dv.v_triple_scales) != .float16) return null;
            const kqs = mlx.getShape(dv.k_triple_q);
            const vqs = mlx.getShape(dv.v_triple_q);
            const kss = mlx.getShape(dv.k_triple_scales);
            const vss = mlx.getShape(dv.v_triple_scales);
            if (kqs[0] != 1 or kqs[1] != hkv or kqs[2] < 1 or kqs[3] != kq_d) return null;
            if (vqs[0] != 1 or vqs[1] != hkv or vqs[2] != kqs[2] or vqs[3] != kq_d) return null;
            if (kss[0] != 1 or kss[1] != hkv or kss[2] != kqs[2] or kss[3] != ks_d) return null;
            if (vss[0] != 1 or vss[1] != hkv or vss[2] != kqs[2] or vss[3] != ks_d) return null;
            if (dv.kv_cap < kqs[2]) return null;
            slots_meta[i] = .{ .kv_len = kqs[2], .cap = dv.kv_cap };
            max_kv = @max(max_kv, kqs[2]);
        }
        if (max_kv < KV_ATTN_FUSED_MIN_TK or max_kv > DESC_MAX_KV) return null;

        var q_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_c);
        try mlx.check(mlx.mlx_contiguous(&q_c, q, false, s));

        const out = try runSym8Group(s, q_c, views, slots_meta[0..n], hq, hkv, d, v0.group_size, dt, scale);
        if (!desc_sym8_engaged_logged) {
            desc_sym8_engaged_logged = true;
            log.info("[batched] descriptor sym8 batched attention engaged (slots={d}, gs={d}, hq={d}, hkv={d}, d={d})\n", .{ n, v0.group_size, hq, hkv, d });
        }
        return out;
    }

    if (!v0.has_quant_triple) return null;
    if (v0.bits != 4 and v0.bits != 8) return null;
    if (v0.group_size != 64) return null;
    if (v0.k_triple_q.ctx == null or mlx.mlx_array_ndim(v0.k_triple_q) != 4) return null;
    const hkv = mlx.getShape(v0.k_triple_q)[1];
    if (hkv <= 0 or @rem(hq, hkv) != 0) return null;
    const vpw: c_int = @divExact(@as(c_int, 32), @as(c_int, v0.bits));
    const kq_d = @divExact(d, vpw);
    const ks_d = @divExact(d, @as(c_int, @intCast(v0.group_size)));

    var slots_meta: [DESC_MAX_SLOTS]SlotMeta = undefined;
    var max_kv: c_int = 0;
    for (views, 0..) |*dv, i| {
        if (!packed_reads[i] or !dv.has_quant_triple) return null;
        if (dv.bits != v0.bits or dv.group_size != v0.group_size) return null;
        const arrs = [6]mlx.mlx_array{
            dv.k_triple_q, dv.k_triple_scales, dv.k_triple_biases,
            dv.v_triple_q, dv.v_triple_scales, dv.v_triple_biases,
        };
        for (arrs) |a| {
            if (a.ctx == null or mlx.mlx_array_ndim(a) != 4 or mlx.mlx_array_size(a) < 8) return null;
        }
        const kqs = mlx.getShape(dv.k_triple_q);
        const vqs = mlx.getShape(dv.v_triple_q);
        const kss = mlx.getShape(dv.k_triple_scales);
        const kbs = mlx.getShape(dv.k_triple_biases);
        const vss = mlx.getShape(dv.v_triple_scales);
        const vbs = mlx.getShape(dv.v_triple_biases);
        if (kqs[0] != 1 or kqs[1] != hkv or kqs[2] < 1 or kqs[3] != kq_d) return null;
        if (vqs[0] != 1 or vqs[1] != hkv or vqs[2] != kqs[2] or vqs[3] != kq_d) return null;
        for ([_][]const c_int{ kss, kbs, vss, vbs }, [_]mlx.mlx_array{ dv.k_triple_scales, dv.k_triple_biases, dv.v_triple_scales, dv.v_triple_biases }) |sh, a| {
            if (sh[0] != 1 or sh[1] != hkv or sh[2] != kqs[2] or sh[3] != ks_d) return null;
            if (mlx.mlx_array_dtype(a) != dt) return null;
        }
        if (dv.kv_cap < kqs[2]) return null;
        slots_meta[i] = .{ .kv_len = kqs[2], .cap = dv.kv_cap };
        max_kv = @max(max_kv, kqs[2]);
    }
    if (max_kv < KV_ATTN_FUSED_MIN_TK or max_kv > DESC_MAX_KV) return null;

    var q_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_c);
    try mlx.check(mlx.mlx_contiguous(&q_c, q, false, s));

    const out = try runQuantGroup(s, q_c, views, slots_meta[0..n], hq, hkv, d, v0.bits, v0.group_size, dt, scale);
    if (!desc_quant_engaged_logged) {
        desc_quant_engaged_logged = true;
        log.info("[batched] descriptor quantized batched attention engaged (slots={d}, bits={d}, gs={d}, hq={d}, hkv={d}, d={d})\n", .{ n, v0.bits, v0.group_size, hq, hkv, d });
    }
    return out;
}

/// Shared per-slot attention entry for `slot_reads.perSlot` and `Transformer.perSlotBatchedAttn`:
/// runs `descBatchedAttn` first and falls back per slot outside its envelope.
pub fn perSlotAttn(
    s: mlx.mlx_stream,
    q: mlx.mlx_array,
    views: []const DenseKVView,
    packed_reads: []const bool,
    seq_len: c_int,
    attn_scale: f32,
) !mlx.mlx_array {
    if (try descBatchedAttn(s, q, views, packed_reads, seq_len, attn_scale)) |out| return out;

    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);
    var outs: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
    var n: usize = 0;
    defer for (outs[0..n]) |o| {
        _ = mlx.mlx_array_free(o);
    };
    for (views, 0..) |*dv, i| {
        const q_i = try axisView(s, q, 0, i);
        defer _ = mlx.mlx_array_free(q_i);
        const mode: [:0]const u8 = if (seq_len > 1) "causal" else "";
        var out: ?mlx.mlx_array = null;
        if (packed_reads[i] and kvAttnFusedEligible(dv, seq_len)) {
            out = try qkvAttnDecodeKernel(s, q_i, dv, attn_scale, mode, none_mask);
            if (out != null) logKvAttnFusedEngaged(dv, q_i, seq_len);
        } else if (packed_reads[i] and kvAttnVerifyEligible(dv, seq_len)) {
            out = try qkvAttnVerifyKernel(s, q_i, dv, attn_scale, mode);
        }
        if (out == null) {
            var dv_mut = dv.*;
            defer if (!dv.owned and dv_mut.owned) dv_mut.deinit();
            const dkv = try dv_mut.dense(s);
            if (seq_len > 1) {
                out = try fusedSdpa256Prefill(s, q_i, dkv.k, dkv.v, attn_scale, 0);
                if (out == null) out = try splitCausalSdpa(s, q_i, dkv.k, dkv.v, attn_scale);
            }
            if (out == null) {
                var o = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(o);
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&o, q_i, dkv.k, dkv.v, attn_scale, mode.ptr, none_mask, .{ .ctx = null }, seq_len > 1 and sdpaForceFused(q_i, dkv.k), s));
                out = o;
            }
        }
        outs[n] = out.?;
        n += 1;
    }
    const vec = mlx.mlx_vector_array_new_data(&outs, n);
    defer _ = mlx.mlx_vector_array_free(vec);
    var joined = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(joined);
    try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 0, s));
    return joined;
}
