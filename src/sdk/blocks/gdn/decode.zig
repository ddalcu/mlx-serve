//! Fused single-token GatedDeltaNet step for Hadamard packs (B=1, S=1, swish
//! output gate; activations T, recurrent state StT): two dispatches instead of
//! prework + recurrence + norm-gate + rotation. K1 runs one head over SPLIT threadgroups, each
//! recomputing the conv/silu/q-k norm prework for its head (cheaper than a
//! barrier between kernels) before its slice of the recurrence rows. K2 does
//! the per-head gated RMS norm over one Hadamard block of heads and rotates it
//! for out_proj. Bit-identical to the composed chain.
const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const naxAvailable = @import("../../../mlx/device.zig").naxAvailable;
const MAX_BATCH_ROWS = @import("../../bases/run.zig").MAX_BATCH_ROWS;
const log = @import("../../util/log.zig");
const rht = @import("../../quant/hadamard/rht.zig");

pub const HEADER = kernelSource("kernels/gdn/log1p.metal");
const ROLLBACK_HEADER = "#define MSV_GDN_ROLLBACK 1\n" ++ HEADER;
const FOLD_BASE_INPUTS = [_][*:0]const u8{ "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "z", "norm_w", "eps" };
const ROWMAP_HEADER = "#define MSV_GDN_ROWMAP 1\n" ++ HEADER;
const ROLLBACK_ROWMAP_HEADER = "#define MSV_GDN_ROLLBACK 1\n#define MSV_GDN_ROWMAP 1\n" ++ HEADER;
const JOINED_HEADER = "#define MSV_GDN_JOINED 1\n" ++ HEADER;
const JOINED_ROLLBACK_HEADER = "#define MSV_GDN_JOINED 1\n#define MSV_GDN_ROLLBACK 1\n" ++ HEADER;
const JOINED_ROWMAP_HEADER = "#define MSV_GDN_JOINED 1\n#define MSV_GDN_ROWMAP 1\n" ++ HEADER;
const JOINED_ROLLBACK_ROWMAP_HEADER = "#define MSV_GDN_JOINED 1\n#define MSV_GDN_ROLLBACK 1\n#define MSV_GDN_ROWMAP 1\n" ++ HEADER;

/// The dtype every kernel here (GT) rounds the decay gate a + dt_bias -> g to. Under bf16
/// activations it is the state's: a bf16 gate near one is exactly 1.0 and that head never
/// forgets. f16-activation (Hadamard) packs keep the f16 gate their fidelity guard measured.
pub fn gateDtype(act: mlx.mlx_dtype, state: mlx.mlx_dtype) mlx.mlx_dtype {
    return if (act == .bfloat16) state else act;
}

pub const K1_SOURCE = kernelSource("kernels/gdn/decode_k1.metal");

/// Single-token NAX fused decode kernel (SPLIT=1, NT=1024): prework, recurrence with
/// vectorized state loads/stores, and the gated RMS-norm epilogue in one launch, reading
/// either separate inputs or a joined `[B,1,W]` in-projection buffer in place.
pub const K1_FOLD_SOURCE = kernelSource("kernels/gdn/decode_k1_fold.metal");

pub const K2_SOURCE = kernelSource("kernels/gdn/decode_k2.metal");

// K1 over TL tokens (verify widths): the same per-token prework and recurrence,
// token after token, plus the per-step state capture MTP rollback reads
// (state_seq[TL-1] is never written, as in the stock capture kernel).
const K1S_HEAD = kernelSource("kernels/gdn/decode_k1s_head.metal");
const K1S_TAIL = kernelSource("kernels/gdn/decode_k1s_tail.metal");
pub const K1S_SOURCE = K1S_HEAD ++ "\n    if (lane == 0) y[((b * TL + t) * HV + hv) * DV + dv] = static_cast<T>(out);\n" ++ K1S_TAIL;

// K1S at one threadgroup per head (NT=1024, SPLIT=1: the same 4 rows per
// simdgroup, so each row's recurrence is unchanged) with the verify epilogues
// folded in. A head's 128 y values stay in threadgroup
// memory, rounded to T as the stored y was, and simdgroup t runs the norm-gate
// kernel's exact reduction for token t. The conv-input rows rollback slices are copied out as well.
pub const K1S_FOLD_SOURCE = "#define MSV_GDN_FOLD\nthreadgroup float ys[TL][DV];\n" ++ K1S_HEAD ++ "\n    if (lane == 0) ys[t][dv] = float(static_cast<T>(out));\n" ++ K1S_TAIL ++ "\n" ++ kernelSource("kernels/gdn/decode_k1s_fold_epilogue.metal");
pub const K1S_REPLAY_SOURCE = "#define MSV_GDN_REPLAY 1\n" ++ K1S_HEAD ++ "\n" ++ K1S_TAIL;

// A draft tree runs in two launches, one simdgroup per job: K1P does each
// row's conv/silu/q-k norm prework once per head (K1S's arithmetic), reading
// qkv (row stride QS) and a, b (row stride ABS, at AOFF/BOFF) in place, so
// the columns of the joined in-projection need no copies. Then K1TR
// walks the rows parents first, one dv row per simdgroup in 128-thread
// threadgroups, a restart row's state kept in registers.
pub const K1P_SOURCE = kernelSource("kernels/gdn/decode_k1p.metal");

// Row t restarts from its parent's state unless the parent is row t - 1.
pub const K1TR_SOURCE = kernelSource("kernels/gdn/decode_k1tr.metal");

// The recurrence along `path` (window rows, oldest first) from the round's
// input state, the tree kernel's ops and per-token rounding: the state serial
// decoding holds after the path's last row. K1TR's grid. The same launch
// copies the kept conv window: rows `conv_rows` of the conv input.
pub const K1R_SOURCE = kernelSource("kernels/gdn/decode_k1r.metal");

const SPLIT: c_int = 4;
const NT: c_int = 256; // 4 dv rows per simdgroup
/// Multi-token rows run one dv row per simdgroup on NAX: a token's rows then
/// take one reduction pair in sequence, not four (a row's arithmetic is the
/// same, so the rows are bit-identical either way). Other GPUs cap this
/// kernel's threadgroup below 1024 and keep K1's 256.
fn seqNt() c_int {
    return if (@import("../../../mlx/device.zig").naxAvailable()) 1024 else NT;
}

var k1_cache: ?mlx.mlx_fast_metal_kernel = null;
var k2_cache: ?mlx.mlx_fast_metal_kernel = null;

fn makeKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [*:0]const u8, header: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

pub const Geometry = struct { hk: c_int, hv: c_int, dk: c_int, dv: c_int };

/// Deferred verify rollback read inline on the next GDN step: for batch row `b`,
/// `idx[b] >= 0` selects `prev_state_seq[idx[b], b]` instead of `state_in[b]`.
pub const Rollback = struct {
    prev_state_seq: mlx.mlx_array, // [S_prev, B, Hv, Dv, Dk] StT
    idx: mlx.mlx_array, // [B] int32 (-1 = state_in, >= 0 = prev_state_seq slice)
};

/// Sparse mapping from active batch row `b` (`0..B-1`) into a wider persistent
/// state buffer of capacity `cap >= B`, keeping state Metal buffer shapes fixed across tail shrinks.
pub const RowMap = struct {
    map: mlx.mlx_array, // [B] int32
    cap: c_int,
};

pub const Inputs = struct {
    qkv: mlx.mlx_array, // [1,1,C]
    z: mlx.mlx_array, // [1,1,Hv*Dv]
    a: mlx.mlx_array, // [1,1,Hv]
    b: mlx.mlx_array, // [1,1,Hv]
    conv_state: mlx.mlx_array, // [1,3,C]
    ssm_state: mlx.mlx_array, // [1,Hv,Dv,Dk]
    conv_w: mlx.mlx_array,
    A_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    q_scale: mlx.mlx_array, // 0-dim bf16
    k_scale: mlx.mlx_array, // 0-dim bf16
    norm_w: mlx.mlx_array,
    eps: mlx.mlx_array, // 0-dim f32
    signs: mlx.mlx_array, // [Hv*Dv] f32, out_proj's
    rollback: ?Rollback = null,
    row_map: ?RowMap = null,
};

fn rowMapFits(batch: c_int, rm: RowMap) bool {
    if (rm.map.ctx == null or rm.cap < batch or rm.cap > recurMaxBatch()) return false;
    if (mlx.mlx_array_dtype(rm.map) != .int32) return false;
    const msh = mlx.getShape(rm.map);
    return msh.len == 1 and msh[0] == batch;
}

fn rollbackFits(g: Geometry, state_batch: c_int, st: mlx.mlx_dtype, rb: Rollback) bool {
    if (rb.prev_state_seq.ctx == null or rb.idx.ctx == null) return false;
    if (mlx.mlx_array_dtype(rb.prev_state_seq) != st or mlx.mlx_array_dtype(rb.idx) != .int32) return false;
    const psh = mlx.getShape(rb.prev_state_seq);
    if (psh.len != 5 or psh[0] < 1 or psh[1] != state_batch or psh[2] != g.hv or psh[3] != g.dv or psh[4] != g.dk) return false;
    const ish = mlx.getShape(rb.idx);
    return ish.len == 1 and ish[0] == state_batch;
}

fn rowsAreBatch(a: mlx.mlx_array, batch: c_int, t_len: c_int, width: c_int) bool {
    const sh = mlx.getShape(a);
    return sh.len == 3 and sh[0] == batch and sh[1] == t_len and sh[2] == width;
}

fn rowsAre(a: mlx.mlx_array, t_len: c_int, width: c_int) bool {
    return rowsAreBatch(a, 1, t_len, width);
}

fn sizeIs(a: mlx.mlx_array, n: c_int) bool {
    return mlx.mlx_array_size(a) == @as(usize, @intCast(n));
}

/// The kernels index every input as a row-major block of a fixed size, so a
/// wrong width would read a neighbour's row. Per-token rows must be exactly
/// [1,T,width]; weights and states must hold exactly the elements indexed.
/// `gate`: z, norm_w and eps are read too.
fn inputsFit(g: Geometry, t_len: c_int, in: Inputs, gate: bool) bool {
    return inputsFitBatch(g, 1, t_len, in, gate);
}

fn inputsFitBatch(g: Geometry, batch: c_int, t_len: c_int, in: Inputs, gate: bool) bool {
    return inputsFitBatchCap(g, batch, batch, t_len, in, gate);
}

fn inputsFitBatchCap(g: Geometry, batch: c_int, state_batch: c_int, t_len: c_int, in: Inputs, gate: bool) bool {
    if (batch < 1 or state_batch < batch) return false;
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    const cs_sh = mlx.getShape(in.conv_state);
    const st_sh = mlx.getShape(in.ssm_state);
    const base = rowsAreBatch(in.qkv, batch, t_len, c) and rowsAreBatch(in.a, batch, t_len, g.hv) and rowsAreBatch(in.b, batch, t_len, g.hv) and
        cs_sh.len == 3 and cs_sh[0] == state_batch and cs_sh[1] == 3 and cs_sh[2] == c and
        st_sh.len == 4 and st_sh[0] == state_batch and st_sh[1] == g.hv and st_sh[2] == g.dv and st_sh[3] == g.dk and
        sizeIs(in.conv_w, 4 * c) and sizeIs(in.A_log, g.hv) and sizeIs(in.dt_bias, g.hv) and sizeIs(in.q_scale, 1) and sizeIs(in.k_scale, 1);
    if (!gate) return base;
    return base and rowsAreBatch(in.z, batch, t_len, g.hv * g.dv) and sizeIs(in.norm_w, g.dv) and sizeIs(in.eps, 1);
}

pub const Outputs = struct { rot: mlx.mlx_array, conv_state: mlx.mlx_array, ssm_state: mlx.mlx_array };

const CfgKey = struct { g: Geometry, dt: mlx.mlx_dtype, st: mlx.mlx_dtype };
var cfg_key: ?CfgKey = null;
/// Batch ceiling for `recur` (`seq_len == 1`): NAX Macs scale up to `MAX_BATCH_ROWS`;
/// non-NAX Macs keep the measured 16-row ceiling.
pub fn recurMaxBatch() c_int {
    return if (naxAvailable()) MAX_BATCH_ROWS else 16;
}

var cfg1: [MAX_BATCH_ROWS + 1]mlx.mlx_fast_metal_kernel_config = @splat(.{ .ctx = null });
const Cfg2Key = struct { vd: c_int, dv: c_int, dt: mlx.mlx_dtype, block: c_int };
var cfg2_key: ?Cfg2Key = null;
var cfg2: mlx.mlx_fast_metal_kernel_config = .{ .ctx = null };

fn buildConfigs(g: Geometry, dt: mlx.mlx_dtype, st: mlx.mlx_dtype, batch: c_int) !void {
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    const c1 = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c1);
    const y_shape = [_]c_int{ batch, 1, g.hv, g.dv };
    const cs_shape = [_]c_int{ batch, 3, c };
    const st_shape = [_]c_int{ batch, g.hv, g.dv, g.dk };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c1, &y_shape, 4, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c1, &cs_shape, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c1, &st_shape, 4, st));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c1, g.hv * SPLIT * NT, batch, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c1, NT, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c1, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c1, "StT", st));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c1, "GT", gateDtype(dt, st)));
    inline for (.{ .{ "HK", g.hk }, .{ "HV", g.hv }, .{ "DK", g.dk }, .{ "DV", g.dv }, .{ "C", c }, .{ "NT", NT }, .{ "SPLIT", SPLIT } }) |kv|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c1, kv[0], kv[1]));
    const next_key = CfgKey{ .g = g, .dt = dt, .st = st };
    if (cfg_key == null or !std.meta.eql(cfg_key.?, next_key)) {
        for (&cfg1) |*slot| if (slot.ctx != null) {
            _ = mlx.mlx_fast_metal_kernel_config_free(slot.*);
            slot.* = .{ .ctx = null };
        };
        cfg_key = next_key;
    }
    const b_idx: usize = @intCast(batch);
    if (cfg1[b_idx].ctx != null) _ = mlx.mlx_fast_metal_kernel_config_free(cfg1[b_idx]);
    cfg1[b_idx] = c1;
}

fn buildConfig2(key: Cfg2Key) !void {
    const c2 = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c2);
    const rot_shape = [_]c_int{ 1, 1, key.vd };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c2, &rot_shape, 3, key.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c2, @divExact(key.vd, key.block) * 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c2, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c2, "T", key.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c2, "DV", key.dv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c2, "J", @divExact(key.block, 32)));
    if (cfg2.ctx != null) _ = mlx.mlx_fast_metal_kernel_config_free(cfg2);
    cfg2 = c2;
    cfg2_key = key;
}

pub const Recur = struct { y: mlx.mlx_array, conv_state: mlx.mlx_array, ssm_state: mlx.mlx_array };

/// K1 alone: prework + recurrence, y as [B,1,Hv,Dv] (B = 1..16); z, norm_w, eps and signs
/// are not read. Null when the geometry or dtypes are outside the kernel.
pub fn recur(g: Geometry, in: Inputs, s: mlx.mlx_stream) !?Recur {
    if (!mlx.streamIsGpu(s) or in.rollback != null) return null;
    if (g.dk != 128 or g.dv != 128 or @rem(g.hv, g.hk) != 0 or @rem(g.hv * g.dv, 1024) != 0) return null;
    const dt = mlx.mlx_array_dtype(in.qkv);
    if (dt != .bfloat16 and dt != .float16) return null;
    for ([_]mlx.mlx_array{ in.a, in.b, in.conv_state, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale }) |arr|
        if (mlx.mlx_array_dtype(arr) != dt) return null;
    const st = mlx.mlx_array_dtype(in.ssm_state);
    if (st != dt and st != .float32) return null;
    const qkv_sh = mlx.getShape(in.qkv);
    if (qkv_sh.len != 3 or qkv_sh[0] < 1 or qkv_sh[0] > recurMaxBatch()) return null;
    const batch = qkv_sh[0];
    if (!inputsFitBatch(g, batch, 1, in, false)) return null;
    if (k1_cache == null) k1_cache = try makeKernel("msv_gdn_decode_recur", &.{ "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale" }, &.{ "y", "conv_out", "state_out" }, K1_SOURCE, HEADER);
    const key = CfgKey{ .g = g, .dt = dt, .st = st };
    const b_idx: usize = @intCast(batch);
    if (cfg_key == null or !std.meta.eql(cfg_key.?, key) or cfg1[b_idx].ctx == null) try buildConfigs(g, dt, st, batch);

    var qkv_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qkv_c);
    var a_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_c);
    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    var cs_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cs_c);
    var ss_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ss_c);
    if (batch > 1) {
        try mlx.check(mlx.mlx_contiguous(&qkv_c, in.qkv, false, s));
        try mlx.check(mlx.mlx_contiguous(&a_c, in.a, false, s));
        try mlx.check(mlx.mlx_contiguous(&b_c, in.b, false, s));
        try mlx.check(mlx.mlx_contiguous(&cs_c, in.conv_state, false, s));
        try mlx.check(mlx.mlx_contiguous(&ss_c, in.ssm_state, false, s));
    }
    const in1 = [_]mlx.mlx_array{
        if (batch > 1) qkv_c else in.qkv,
        if (batch > 1) a_c else in.a,
        if (batch > 1) b_c else in.b,
        if (batch > 1) cs_c else in.conv_state,
        if (batch > 1) ss_c else in.ssm_state,
        in.conv_w,
        in.A_log,
        in.dt_bias,
        in.q_scale,
        in.k_scale,
    };
    const v1 = mlx.mlx_vector_array_new_data(&in1, in1.len);
    defer _ = mlx.mlx_vector_array_free(v1);
    var o1 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o1);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o1, k1_cache.?, v1, cfg1[b_idx], s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    var conv_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(conv_out);
    var state_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(state_out);
    try mlx.check(mlx.mlx_vector_array_get(&y, o1, 0));
    try mlx.check(mlx.mlx_vector_array_get(&conv_out, o1, 1));
    try mlx.check(mlx.mlx_vector_array_get(&state_out, o1, 2));
    return .{ .y = y, .conv_state = conv_out, .ssm_state = state_out };
}

/// Joined `[B,1,W]` in-projection layout read in place by `recurFold` without slice copies:
/// columns `[0, C)` are `qkv`, `[z_off, z_off+Hv*Dv)` are `z`, `[a_off, a_off+Hv)` are `a`,
/// and `[b_off, b_off+Hv)` are `b`.
pub const JoinedDecode = struct { all: mlx.mlx_array, z_off: c_int, a_off: c_int, b_off: c_int };

pub const RecurFold = struct { gated: mlx.mlx_array, conv_state: mlx.mlx_array, ssm_state: mlx.mlx_array };

const RecurFoldKey = struct { g: Geometry, dt: mlx.mlx_dtype, st: mlx.mlx_dtype, swish: bool, cols: [7]c_int, state_cap: c_int, has_rm: bool };
var k1_fold_kernels: [4]?mlx.mlx_fast_metal_kernel = @splat(null);
/// Monotonic count of first-time fold shader compiles and threadgroup-limit eval probes.
pub var kernel_compiles: u64 = 0;
var recur_fold_cfg_key: ?RecurFoldKey = null;
var recur_fold_cfgs: [MAX_BATCH_ROWS + 1]mlx.mlx_fast_metal_kernel_config = @splat(.{ .ctx = null });

fn buildRecurFoldConfig(g: Geometry, dt: mlx.mlx_dtype, st: mlx.mlx_dtype, batch: c_int, state_cap: c_int, has_rm: bool, swish: bool, cols: [7]c_int) !void {
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    const nt: c_int = 1024;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, 1, g.hv * g.dv }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ state_cap, 3, c }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ state_cap, g.hv, g.dv, g.dk }, 4, st));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, g.hv * nt, batch, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, nt, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", st));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "GT", gateDtype(dt, st)));
    inline for (.{ .{ "HK", g.hk }, .{ "HV", g.hv }, .{ "DK", g.dk }, .{ "DV", g.dv }, .{ "C", c }, .{ "NT", nt } }) |kv|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SWISH", @intFromBool(swish)));
    inline for (.{ "QSTRIDE", "ZSTRIDE", "ZOFF", "ASTRIDE", "AOFF", "BSTRIDE", "BOFF" }, 0..) |name, i|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, name, cols[i]));
    const next_key = RecurFoldKey{ .g = g, .dt = dt, .st = st, .swish = swish, .cols = cols, .state_cap = if (has_rm) state_cap else 0, .has_rm = has_rm };
    if (recur_fold_cfg_key == null or !std.meta.eql(recur_fold_cfg_key.?, next_key)) {
        for (&recur_fold_cfgs) |*slot| if (slot.ctx != null) {
            _ = mlx.mlx_fast_metal_kernel_config_free(slot.*);
            slot.* = .{ .ctx = null };
        };
        recur_fold_cfg_key = next_key;
    }
    const b_idx: usize = @intCast(batch);
    if (recur_fold_cfgs[b_idx].ctx != null) _ = mlx.mlx_fast_metal_kernel_config_free(recur_fold_cfgs[b_idx]);
    recur_fold_cfgs[b_idx] = cfg;
}

/// NAX single-token fused decode: prework + recurrence + gated RMS norm in one launch
/// (SPLIT=1, NT=1024), bit-identical to `recur` followed by `gdnNormGateFused`.
/// When `joined` is provided, reads qkv/z/a/b in place from `joined.all` with zero copies.
pub fn recurFold(g: Geometry, in: Inputs, joined: ?JoinedDecode, swish: bool, s: mlx.mlx_stream) !?RecurFold {
    if (!naxAvailable() or !mlx.streamIsGpu(s)) return null;
    if (g.dk != 128 or g.dv != 128 or @rem(g.hv, g.hk) != 0 or @rem(g.hv * g.dv, 1024) != 0) return null;
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    const vdim = g.hv * g.dv;
    const lead = if (joined) |j| j.all else in.qkv;
    const dt = mlx.mlx_array_dtype(lead);
    if (dt != .bfloat16 and dt != .float16) return null;
    for ([_]mlx.mlx_array{ in.conv_state, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale, in.norm_w }) |arr|
        if (mlx.mlx_array_dtype(arr) != dt) return null;
    if (mlx.mlx_array_dtype(in.eps) != .float32) return null;
    const st = mlx.mlx_array_dtype(in.ssm_state);
    if (st != dt and st != .float32) return null;
    const lead_sh = mlx.getShape(lead);
    if (lead_sh.len != 3 or lead_sh[0] < 1 or lead_sh[0] > recurMaxBatch() or lead_sh[1] != 1) return null;
    const batch = lead_sh[0];
    const has_rm = in.row_map != null;
    const state_cap: c_int = if (in.row_map) |rm| blk: {
        if (!rowMapFits(batch, rm)) return null;
        break :blk rm.cap;
    } else batch;
    const cs_sh = mlx.getShape(in.conv_state);
    const st_sh = mlx.getShape(in.ssm_state);
    if (cs_sh.len != 3 or cs_sh[0] != state_cap or cs_sh[1] != 3 or cs_sh[2] != c) return null;
    if (st_sh.len != 4 or st_sh[0] != state_cap or st_sh[1] != g.hv or st_sh[2] != g.dv or st_sh[3] != g.dk) return null;
    if (!sizeIs(in.conv_w, 4 * c) or !sizeIs(in.A_log, g.hv) or !sizeIs(in.dt_bias, g.hv) or !sizeIs(in.q_scale, 1) or !sizeIs(in.k_scale, 1) or !sizeIs(in.norm_w, g.dv) or !sizeIs(in.eps, 1)) return null;

    var cols: [7]c_int = .{ c, vdim, 0, g.hv, 0, g.hv, 0 };
    var srcs: [4]mlx.mlx_array = .{ in.qkv, in.a, in.b, in.z };
    if (joined) |j| {
        const w = lead_sh[2];
        if (w < c or j.z_off < 0 or j.z_off + vdim > w or j.a_off < 0 or j.a_off + g.hv > w or j.b_off < 0 or j.b_off + g.hv > w) return null;
        cols = .{ w, w, j.z_off, w, j.a_off, w, j.b_off };
        srcs = .{ j.all, j.all, j.all, j.all };
    } else {
        for ([_]mlx.mlx_array{ in.a, in.b, in.z }) |arr|
            if (mlx.mlx_array_dtype(arr) != dt) return null;
        if (!rowsAreBatch(in.qkv, batch, 1, c) or !rowsAreBatch(in.z, batch, 1, vdim) or !rowsAreBatch(in.a, batch, 1, g.hv) or !rowsAreBatch(in.b, batch, 1, g.hv)) return null;
    }

    if (in.rollback) |rb| {
        if (!rollbackFits(g, state_cap, st, rb)) return null;
    }

    const key = RecurFoldKey{ .g = g, .dt = dt, .st = st, .swish = swish, .cols = cols, .state_cap = if (has_rm) state_cap else 0, .has_rm = has_rm };
    const b_idx: usize = @intCast(batch);
    if (recur_fold_cfg_key == null or !std.meta.eql(recur_fold_cfg_key.?, key) or recur_fold_cfgs[b_idx].ctx == null)
        try buildRecurFoldConfig(g, dt, st, batch, state_cap, has_rm, swish, cols);

    const has_rb = in.rollback != null;
    const var_idx: usize = (@as(usize, @intFromBool(has_rb)) << 1) | @as(usize, @intFromBool(has_rm));
    if (k1_fold_kernels[var_idx] == null) {
        const names = [_][*:0]const u8{
            "msv_gdn_decode_recur_fold",
            "msv_gdn_decode_recur_fold_rm",
            "msv_gdn_decode_recur_fold_rb",
            "msv_gdn_decode_recur_fold_rb_rm",
        };
        const headers = [_][*:0]const u8{ HEADER, ROWMAP_HEADER, ROLLBACK_HEADER, ROLLBACK_ROWMAP_HEADER };
        var in_names: [16][*:0]const u8 = undefined;
        @memcpy(in_names[0..FOLD_BASE_INPUTS.len], &FOLD_BASE_INPUTS);
        var ni: usize = FOLD_BASE_INPUTS.len;
        if (has_rb) {
            in_names[ni] = "prev_state_seq";
            ni += 1;
            in_names[ni] = "rollback_idx";
            ni += 1;
        }
        if (has_rm) {
            in_names[ni] = "row_map";
            ni += 1;
        }
        k1_fold_kernels[var_idx] = try makeKernel(names[var_idx], in_names[0..ni], &.{ "gated", "conv_out", "state_out" }, K1_FOLD_SOURCE, headers[var_idx]);
        kernel_compiles +%= 1;
    }

    var keep: [3]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (keep) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    var kn: usize = 0;
    var ins_arr: [16]mlx.mlx_array = undefined;
    var n_in: usize = 0;
    for ([_]mlx.mlx_array{ srcs[0], srcs[1], srcs[2], in.conv_state, in.ssm_state, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale, srcs[3], in.norm_w, in.eps }) |a| {
        ins_arr[n_in] = a;
        n_in += 1;
    }
    if (in.rollback) |rb| {
        for ([_]mlx.mlx_array{ rb.prev_state_seq, rb.idx }) |src| {
            keep[kn] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_contiguous(&keep[kn], src, false, s));
            ins_arr[n_in] = keep[kn];
            kn += 1;
            n_in += 1;
        }
    }
    if (in.row_map) |rm| {
        keep[kn] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&keep[kn], rm.map, false, s));
        ins_arr[n_in] = keep[kn];
        kn += 1;
        n_in += 1;
    }
    const v1 = mlx.mlx_vector_array_new_data(&ins_arr, n_in);
    defer _ = mlx.mlx_vector_array_free(v1);
    var o1 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o1);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o1, k1_fold_kernels[var_idx].?, v1, recur_fold_cfgs[b_idx], s));
    var gated = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(gated);
    var conv_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(conv_out);
    var state_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(state_out);
    try mlx.check(mlx.mlx_vector_array_get(&gated, o1, 0));
    try mlx.check(mlx.mlx_vector_array_get(&conv_out, o1, 1));
    try mlx.check(mlx.mlx_vector_array_get(&state_out, o1, 2));
    return .{ .gated = gated, .conv_state = conv_out, .ssm_state = state_out };
}

/// Null when the geometry or dtypes are outside the kernels (caller keeps the chain).
/// `block`: the pack's Hadamard block, a whole number of heads per simdgroup.
pub fn step(g: Geometry, block: c_int, in: Inputs, s: mlx.mlx_stream) !?Outputs {
    if (!mlx.streamIsGpu(s)) return null;
    for ([_]mlx.mlx_array{ in.z, in.norm_w }) |arr|
        if (mlx.mlx_array_dtype(arr) != mlx.mlx_array_dtype(in.qkv)) return null;
    if (!inputsFit(g, 1, in, true) or !sizeIs(in.signs, g.hv * g.dv)) return null;
    if (!rht.kernelBlock(block) or @rem(g.hv * g.dv, block) != 0 or @rem(block, 4 * g.dv) != 0) return null;
    const r = (try recur(g, in, s)) orelse return null;
    defer _ = mlx.mlx_array_free(r.y);
    errdefer _ = mlx.mlx_array_free(r.conv_state);
    errdefer _ = mlx.mlx_array_free(r.ssm_state);
    if (k2_cache == null) k2_cache = try makeKernel("msv_gdn_decode_normgate_rot", &.{ "y", "z", "norm_w", "eps", "signs" }, &.{"rot"}, K2_SOURCE, "");
    const key2 = Cfg2Key{ .vd = g.hv * g.dv, .dv = g.dv, .dt = mlx.mlx_array_dtype(in.qkv), .block = block };
    if (cfg2_key == null or !std.meta.eql(cfg2_key.?, key2)) try buildConfig2(key2);

    const in2 = [_]mlx.mlx_array{ r.y, in.z, in.norm_w, in.eps, in.signs };
    const v2 = mlx.mlx_vector_array_new_data(&in2, in2.len);
    defer _ = mlx.mlx_vector_array_free(v2);
    var o2 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o2);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o2, k2_cache.?, v2, cfg2, s));
    var rot = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&rot, o2, 0));
    return .{ .rot = rot, .conv_state = r.conv_state, .ssm_state = r.ssm_state };
}

/// A tree round's per-row recurrence inputs (f32): k [T,Hk,Dk], v [T,Hv,Dv],
/// g|beta [T,Hv,2].
pub const Prework = struct { k: mlx.mlx_array = .{ .ctx = null }, v: mlx.mlx_array = .{ .ctx = null }, gb: mlx.mlx_array = .{ .ctx = null } };

pub const RecurSeq = struct { y: mlx.mlx_array, conv_state: mlx.mlx_array, ssm_state: mlx.mlx_array, state_seq: mlx.mlx_array };

pub const MAX_SEQ: c_int = 16;
/// The fold keeps a head's y rows in threadgroup memory beside K1S's q/k/v rows; past 8 they pass 32 KB.
pub const FOLD_MAX_SEQ: c_int = 8;
var k1s_cache: ?mlx.mlx_fast_metal_kernel = null;
var k1s_rb_cache: ?mlx.mlx_fast_metal_kernel = null;
var seq_cfgs: [MAX_BATCH_ROWS + 1][MAX_SEQ + 1]?mlx.mlx_fast_metal_kernel_config = @splat(@splat(null));
var seq_cfg_key: ?CfgKey = null;

fn buildSeqConfig(g: Geometry, batch: c_int, t_len: c_int, dt: mlx.mlx_dtype, st: mlx.mlx_dtype) !mlx.mlx_fast_metal_kernel_config {
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    const seq_cap: c_int = @max(t_len - 1, 1);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, t_len, g.hv, g.dv }, 4, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, 3, c }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, g.hv, g.dv, g.dk }, 4, st));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ seq_cap, batch, g.hv, g.dv, g.dk }, 5, st));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, g.hv * SPLIT * seqNt(), batch, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, seqNt(), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", st));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "GT", gateDtype(dt, st)));
    inline for (.{ .{ "HK", g.hk }, .{ "HV", g.hv }, .{ "DK", g.dk }, .{ "DV", g.dv }, .{ "C", c }, .{ "NT", seqNt() }, .{ "SPLIT", SPLIT } }) |kv|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TL", t_len));
    return cfg;
}

/// The input dtypes the multi-token kernels take: null when outside them.
fn seqDtypesBatch(g: Geometry, batch: c_int, t_len: c_int, in: Inputs) ?CfgKey {
    if (batch < 1 or batch > recurMaxBatch() or t_len < 1 or t_len > MAX_SEQ) return null;
    if (g.dk != 128 or g.dv != 128 or @rem(g.hv, g.hk) != 0) return null;
    const dt = mlx.mlx_array_dtype(in.qkv);
    if (dt != .bfloat16 and dt != .float16) return null;
    for ([_]mlx.mlx_array{ in.a, in.b, in.conv_state, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale }) |arr|
        if (mlx.mlx_array_dtype(arr) != dt) return null;
    const st = mlx.mlx_array_dtype(in.ssm_state);
    if (st != dt and st != .float32) return null;
    if (!inputsFitBatch(g, batch, t_len, in, false)) return null;
    return .{ .g = g, .dt = dt, .st = st };
}

fn seqDtypes(g: Geometry, t_len: c_int, in: Inputs) ?CfgKey {
    return seqDtypesBatch(g, 1, t_len, in);
}

/// K1 over t_len tokens (1..MAX_SEQ) and B batch rows (1..recurMaxBatch) with
/// per-step state capture: y as [B,T,Hv,Dv], the next conv state, the final state
/// and state_seq ([max(T-1,1),B,Hv,Dv,Dk]). Null outside the kernel's geometry.
pub fn recurSeq(g: Geometry, t_len: c_int, in: Inputs, s: mlx.mlx_stream) !?RecurSeq {
    if (!mlx.streamIsGpu(s)) return null;
    const qsh = mlx.getShape(in.qkv);
    if (qsh.len != 3) return null;
    const batch = qsh[0];
    const key = seqDtypesBatch(g, batch, t_len, in) orelse return null;
    if (in.rollback) |rb| {
        if (!rollbackFits(g, batch, key.st, rb)) return null;
    }
    if (seq_cfg_key == null or !std.meta.eql(seq_cfg_key.?, key)) {
        for (&seq_cfgs) |*row| for (row) |*slot| if (slot.*) |c| {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            slot.* = null;
        };
        seq_cfg_key = key;
    }
    const b_idx: usize = @intCast(batch);
    const idx: usize = @intCast(t_len);
    if (seq_cfgs[b_idx][idx] == null) seq_cfgs[b_idx][idx] = try buildSeqConfig(g, batch, t_len, key.dt, key.st);

    var qkv_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qkv_c);
    var a_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_c);
    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    var cs_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cs_c);
    var ss_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ss_c);
    if (batch > 1) {
        try mlx.check(mlx.mlx_contiguous(&qkv_c, in.qkv, false, s));
        try mlx.check(mlx.mlx_contiguous(&a_c, in.a, false, s));
        try mlx.check(mlx.mlx_contiguous(&b_c, in.b, false, s));
        try mlx.check(mlx.mlx_contiguous(&cs_c, in.conv_state, false, s));
        try mlx.check(mlx.mlx_contiguous(&ss_c, in.ssm_state, false, s));
    }
    var o1 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o1);
    if (in.rollback) |rb| {
        if (k1s_rb_cache == null) k1s_rb_cache = try makeKernel(
            "msv_gdn_decode_recur_seq_rb",
            &.{ "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "prev_state_seq", "rollback_idx" },
            &.{ "y", "conv_out", "state_out", "state_seq" },
            K1S_SOURCE,
            ROLLBACK_HEADER,
        );
        var prev_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prev_c);
        var idx_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(idx_c);
        try mlx.check(mlx.mlx_contiguous(&prev_c, rb.prev_state_seq, false, s));
        try mlx.check(mlx.mlx_contiguous(&idx_c, rb.idx, false, s));
        const in1 = [_]mlx.mlx_array{
            if (batch > 1) qkv_c else in.qkv,
            if (batch > 1) a_c else in.a,
            if (batch > 1) b_c else in.b,
            if (batch > 1) cs_c else in.conv_state,
            if (batch > 1) ss_c else in.ssm_state,
            in.conv_w,
            in.A_log,
            in.dt_bias,
            in.q_scale,
            in.k_scale,
            prev_c,
            idx_c,
        };
        const v1 = mlx.mlx_vector_array_new_data(&in1, in1.len);
        defer _ = mlx.mlx_vector_array_free(v1);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o1, k1s_rb_cache.?, v1, seq_cfgs[b_idx][idx].?, s));
    } else {
        if (k1s_cache == null) k1s_cache = try makeKernel("msv_gdn_decode_recur_seq", &.{ "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale" }, &.{ "y", "conv_out", "state_out", "state_seq" }, K1S_SOURCE, HEADER);
        const in1 = [_]mlx.mlx_array{
            if (batch > 1) qkv_c else in.qkv,
            if (batch > 1) a_c else in.a,
            if (batch > 1) b_c else in.b,
            if (batch > 1) cs_c else in.conv_state,
            if (batch > 1) ss_c else in.ssm_state,
            in.conv_w,
            in.A_log,
            in.dt_bias,
            in.q_scale,
            in.k_scale,
        };
        const v1 = mlx.mlx_vector_array_new_data(&in1, in1.len);
        defer _ = mlx.mlx_vector_array_free(v1);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o1, k1s_cache.?, v1, seq_cfgs[b_idx][idx].?, s));
    }
    var out: [4]mlx.mlx_array = @splat(.{ .ctx = null });
    errdefer for (out) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for (&out, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, o1, i));
    }
    return .{ .y = out[0], .conv_state = out[1], .ssm_state = out[2], .state_seq = out[3] };
}

/// The joined in-projection `[1,T,W]` whose columns [0,C) are qkv, [a_off,
/// a_off+Hv) a and [b_off, b_off+Hv) b, read in place instead of the slices.
pub const Joined = struct { all: mlx.mlx_array, a_off: c_int, b_off: c_int };

pub const RecurTree = struct { y: mlx.mlx_array, conv_input: mlx.mlx_array, prework: Prework };

var k1p_cache: ?mlx.mlx_fast_metal_kernel = null;
var k1tr_cache: ?mlx.mlx_fast_metal_kernel = null;
var tree_cfgs: [MAX_SEQ + 1]?[2]mlx.mlx_fast_metal_kernel_config = @splat(null);
const TreeKey = struct { k: CfgKey, cols: [4]c_int };
var tree_cfg_key: ?TreeKey = null;

fn buildTreeConfigs(g: Geometry, t_len: c_int, dt: mlx.mlx_dtype, st: mlx.mlx_dtype, cols: [4]c_int) ![2]mlx.mlx_fast_metal_kernel_config {
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    const pre = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(pre);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre, &[_]c_int{ t_len, g.hk, g.dk }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre, &[_]c_int{ t_len, g.hk, g.dk }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre, &[_]c_int{ t_len, g.hv, g.dv }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre, &[_]c_int{ t_len, g.hv, 2 }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre, &[_]c_int{ 1, 3 + t_len, c }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(pre, 32, 2 * g.hk + g.hv, t_len));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(pre, 32, 1, 1));
    inline for (.{ "QS", "ABS", "AOFF", "BOFF" }, 0..) |name, i| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(pre, name, cols[i]));
    const tree = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(tree);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(tree, &[_]c_int{ 1, t_len, g.hv, g.dv }, 4, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(tree, 32, g.dv, g.hv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(tree, 32, 4, 1));
    for ([_]mlx.mlx_fast_metal_kernel_config{ pre, tree }) |cfg| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", st));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "GT", gateDtype(dt, st)));
        inline for (.{ .{ "HK", g.hk }, .{ "HV", g.hv }, .{ "DK", g.dk }, .{ "DV", g.dv }, .{ "C", c }, .{ "TL", t_len } }) |kv|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    }
    return .{ pre, tree };
}

/// A draft tree's rows (`table` from `treeTable`): y [1,T,Hv,Dv] (each row
/// the last row of a chain over its own path), the conv input [1,3+T,C] the
/// commit slices, and the per-row recurrence inputs `replay` reads. The
/// states stay where they were: the commit replays the kept path. `joined`,
/// when in.qkv/a/b are slices of it, is read in place.
pub fn recurTree(g: Geometry, t_len: c_int, in: Inputs, joined: ?Joined, table: mlx.mlx_array, s: mlx.mlx_stream) !?RecurTree {
    if (!mlx.streamIsGpu(s)) return null;
    const key = seqDtypes(g, t_len, in) orelse return null;
    if (!sizeIs(table, 6 * t_len)) return null;
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    var cols = [4]c_int{ c, g.hv, 0, 0 };
    var srcs = [3]mlx.mlx_array{ in.qkv, in.a, in.b };
    if (joined) |j| {
        const w = mlx.getShape(j.all)[2];
        if (!rowsAre(j.all, t_len, w) or mlx.mlx_array_dtype(j.all) != key.dt or j.a_off < c or j.b_off < c or j.a_off + g.hv > w or j.b_off + g.hv > w) return null;
        cols = .{ w, w, j.a_off, j.b_off };
        srcs = .{ j.all, j.all, j.all };
    }
    if (k1p_cache == null) k1p_cache = try makeKernel("msv_gdn_decode_tree_pre", &.{ "qkv", "a_in", "b_in", "conv_state", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "parents" }, &.{ "pq", "pk", "pv", "pg", "conv_in" }, K1P_SOURCE, HEADER);
    if (k1tr_cache == null) k1tr_cache = try makeKernel("msv_gdn_decode_tree", &.{ "pq", "pk", "pv", "pg", "state_in", "parents" }, &.{"y"}, K1TR_SOURCE, "");
    const tkey = TreeKey{ .k = key, .cols = cols };
    if (tree_cfg_key == null or !std.meta.eql(tree_cfg_key.?, tkey)) {
        for (&tree_cfgs) |*slot| if (slot.*) |cs| {
            for (cs) |cfg| _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            slot.* = null;
        };
        tree_cfg_key = tkey;
    }
    const idx: usize = @intCast(t_len);
    if (tree_cfgs[idx] == null) tree_cfgs[idx] = try buildTreeConfigs(g, t_len, key.dt, key.st, cols);
    const cfgs = tree_cfgs[idx].?;

    const in1 = [_]mlx.mlx_array{ srcs[0], srcs[1], srcs[2], in.conv_state, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale, table };
    const v1 = mlx.mlx_vector_array_new_data(&in1, in1.len);
    defer _ = mlx.mlx_vector_array_free(v1);
    var o1 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o1);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o1, k1p_cache.?, v1, cfgs[0], s));
    var pre: [5]mlx.mlx_array = @splat(.{ .ctx = null });
    defer _ = mlx.mlx_array_free(pre[0]);
    errdefer for (pre[1..]) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for (&pre, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, o1, i));
    }
    const in2 = [_]mlx.mlx_array{ pre[0], pre[1], pre[2], pre[3], in.ssm_state, table };
    const v2 = mlx.mlx_vector_array_new_data(&in2, in2.len);
    defer _ = mlx.mlx_vector_array_free(v2);
    var o2 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o2);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o2, k1tr_cache.?, v2, cfgs[1], s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, o2, 0));
    return .{ .y = y, .conv_input = pre[4], .prework = .{ .k = pre[1], .v = pre[2], .gb = pre[3] } };
}

/// `recurTree`'s table for rows with `parents` (-1 = the root): the parents,
/// each row's four conv-input sources oldest first (< 3 a conv-state row, else
/// 3 + a window row), resolved on the host once instead of per channel, then
/// which rows a later node restarts from.
pub fn treeTable(parents: []const i32, out: []i32) void {
    const n = parents.len;
    std.debug.assert(out.len == 6 * n);
    @memcpy(out[0..n], parents);
    @memset(out[5 * n ..], 0);
    for (parents, 0..) |p, t| {
        if (p >= 0 and p != @as(i32, @intCast(t)) - 1) out[5 * n + @as(usize, @intCast(p))] = 1;
    }
    for (0..n) |t| {
        var depth: i32 = 0;
        var r: i32 = @intCast(t);
        while (parents[@intCast(r)] >= 0) : (r = parents[@intCast(r)]) depth += 1;
        for (0..4) |tap| {
            const up: i32 = 3 - @as(i32, @intCast(tap));
            const dd = depth - up;
            if (dd < 0) {
                out[n + t * 4 + tap] = dd + 3;
                continue;
            }
            var a: i32 = @intCast(t);
            var k = up;
            while (k > 0) : (k -= 1) a = parents[@intCast(a)];
            out[n + t * 4 + tap] = 3 + a;
        }
    }
}

test "treeTable: a chain reads t + tap, a branch reads its own ancestors" {
    var out: [6 * 4]i32 = undefined;
    treeTable(&.{ -1, 0, 1, 2 }, &out);
    for (0..4) |t| for (0..4) |tap| try std.testing.expectEqual(@as(i32, @intCast(t + tap)), out[4 + t * 4 + tap]);
    var tree: [6 * 3]i32 = undefined;
    treeTable(&.{ -1, 0, 0 }, &tree);
    // row 2 (depth 1, parent 0): conv rows 1, 2, then window rows 0 and 2.
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 3, 5 }, tree[3 + 8 .. 3 + 12]);
}

var k1r_cache: ?mlx.mlx_fast_metal_kernel = null;
var replay_cfg: mlx.mlx_fast_metal_kernel_config = .{ .ctx = null };
var replay_key: ?CfgKey = null;

pub const Commit = struct { ssm_state: mlx.mlx_array, conv_state: mlx.mlx_array };

/// The state after the window rows `path` (oldest first), recurred from
/// `state_in` with a tree round's `prework` (the state serial decoding holds
/// there), and the conv state: rows `conv_rows` of `conv_input` [1,3+T,C].
/// Null outside the kernel's geometry.
pub fn replay(g: Geometry, state_in: mlx.mlx_array, pw: Prework, path: []const i32, conv_input: mlx.mlx_array, conv_rows: [3]i32, s: mlx.mlx_stream) !?Commit {
    if (!mlx.streamIsGpu(s) or pw.k.ctx == null or path.len == 0) return null;
    if (g.dk != 128 or g.dv != 128 or @rem(g.hv, g.hk) != 0) return null;
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    const csh = mlx.getShape(conv_input);
    if (csh.len != 3 or csh[0] != 1 or csh[2] != c or 3 * c > 32 * g.dv * g.hv) return null;
    for (conv_rows) |r| if (r < 0 or r >= csh[1]) return null;
    const st = mlx.mlx_array_dtype(state_in);
    const dt = mlx.mlx_array_dtype(conv_input);
    if (k1r_cache == null) k1r_cache = try makeKernel("msv_gdn_decode_replay", &.{ "state_in", "pk", "pv", "pg", "path", "n_path", "conv_in", "conv_rows" }, &.{ "state_out", "conv_out" }, K1R_SOURCE, HEADER);
    const key = CfgKey{ .g = g, .dt = dt, .st = st };
    if (replay_key == null or !std.meta.eql(replay_key.?, key)) {
        if (replay_cfg.ctx != null) _ = mlx.mlx_fast_metal_kernel_config_free(replay_cfg);
        replay_cfg = mlx.mlx_fast_metal_kernel_config_new();
        replay_key = null;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(replay_cfg, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 4, st));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(replay_cfg, &[_]c_int{ 1, 3, c }, 3, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(replay_cfg, 32, g.dv, g.hv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(replay_cfg, 32, 4, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(replay_cfg, "StT", st));
        inline for (.{ .{ "HK", g.hk }, .{ "HV", g.hv }, .{ "DK", g.dk }, .{ "DV", g.dv }, .{ "C", c } }) |kv|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(replay_cfg, kv[0], kv[1]));
        replay_key = key;
    }
    const path_arr = mlx.mlx_array_new_data(path.ptr, &[_]c_int{@intCast(path.len)}, 1, .int32);
    defer _ = mlx.mlx_array_free(path_arr);
    const n: i32 = @intCast(path.len);
    const n_arr = mlx.mlx_array_new_data(&n, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(n_arr);
    const rows_arr = mlx.mlx_array_new_data(&conv_rows, &[_]c_int{3}, 1, .int32);
    defer _ = mlx.mlx_array_free(rows_arr);
    const ins = [_]mlx.mlx_array{ state_in, pw.k, pw.v, pw.gb, path_arr, n_arr, conv_input, rows_arr };
    const v = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(v);
    var o = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o, k1r_cache.?, v, replay_cfg, s));
    var st_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(st_out);
    try mlx.check(mlx.mlx_vector_array_get(&st_out, o, 0));
    var conv_out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&conv_out, o, 1));
    return .{ .ssm_state = st_out, .conv_state = conv_out };
}

var replay_kernels: [2]?mlx.mlx_fast_metal_kernel = @splat(null);

/// Retain the exact two sources the fold selected from. The previous sparse
/// result is already materialized by that fold, so history stays bounded.
pub const FoldReplay = struct {
    base: mlx.mlx_array,
    tape: mlx.mlx_array,
    previous: ?Rollback,

    pub fn deinit(self: FoldReplay) void {
        _ = mlx.mlx_array_free(self.base);
        _ = mlx.mlx_array_free(self.tape);
        if (self.previous) |rb| {
            _ = mlx.mlx_array_free(rb.prev_state_seq);
            _ = mlx.mlx_array_free(rb.idx);
        }
    }

    /// Only [accepted,row] cells are defined. Keep the checkpoint strides
    /// for deferred reads, verify-error snapshots and slot export.
    pub fn select(self: FoldReplay, rows: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
        const sh = mlx.getShape(self.tape);
        const nt = 256;
        const variant = @intFromBool(self.previous != null);
        if (replay_kernels[variant] == null) {
            const names = [_][*:0]const u8{ "state_in", "tape", "rows", "prev_state_seq", "rollback_idx" };
            replay_kernels[variant] = try makeKernel(
                if (self.previous != null) "msv_gdn_replay_rb" else "msv_gdn_replay",
                names[0..if (self.previous != null) @as(usize, 5) else 3],
                &.{"state_seq"},
                K1S_REPLAY_SOURCE,
                if (self.previous != null) ROLLBACK_HEADER else HEADER,
            );
        }
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ sh[0], sh[1], sh[2], 128, 128 }, 5, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, sh[2] * 4 * nt, mlx.getShape(rows)[0], 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", .float32));
        inline for (.{ .{ "HK", sh[2] }, .{ "HV", sh[2] }, .{ "DK", 128 }, .{ "DV", 128 }, .{ "NT", nt }, .{ "SPLIT", 4 }, .{ "TL", sh[0] } }) |kv|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
        const inputs = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ self.base, self.tape, rows }, 3);
        defer _ = mlx.mlx_vector_array_free(inputs);
        if (self.previous) |rb| {
            try mlx.check(mlx.mlx_vector_array_append_value(inputs, rb.prev_state_seq));
            try mlx.check(mlx.mlx_vector_array_append_value(inputs, rb.idx));
        }
        var outputs = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outputs);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs, replay_kernels[variant].?, inputs, cfg, s));
        var seq = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(seq);
        try mlx.check(mlx.mlx_vector_array_get(&seq, outputs, 0));
        return seq;
    }
};

pub const RecurSeqFold = struct { gated: mlx.mlx_array, conv_state: mlx.mlx_array, ssm_state: mlx.mlx_array, state_seq: mlx.mlx_array, conv_input: mlx.mlx_array };

const FOLD_NT: c_int = 1024; // one threadgroup per head, 4 dv rows per simdgroup
pub var fold_nt_override: ?c_int = null; // test seam: 2048 exceeds every GPU's limit
fn foldNt() c_int {
    return fold_nt_override orelse FOLD_NT;
}
var k1f_kernels: [10]?mlx.mlx_fast_metal_kernel = @splat(null);
var fold_cfgs: [MAX_BATCH_ROWS + 1][FOLD_MAX_SEQ + 1]?mlx.mlx_fast_metal_kernel_config = @splat(@splat(null));
// Whether this GPU's pipeline runs each variant/width's 1024-thread fold; null = not dispatched yet.
var fold_ok: [10][FOLD_MAX_SEQ + 1]?bool = @splat(@splat(null));
const FoldKey = struct { tape: bool, k: CfgKey, swish: bool, nt: c_int, joined: bool, cols: [7]c_int, state_cap: c_int, has_rm: bool };
const FoldOkKey = struct { k: CfgKey, swish: bool, nt: c_int };

/// Did this GPU's pipeline refuse the fold at width `t_len`?
pub fn foldDeclined(t_len: c_int) bool {
    if (t_len < 0 or t_len > FOLD_MAX_SEQ) return false;
    for (fold_ok) |row| if (row[@intCast(t_len)] == false) return true;
    return false;
}

/// Has this GPU already proved the 1024-thread verify fold runs at width `t_len`?
/// Sparse `row_map` binding requires proven fold support so a threadgroup refusal
/// never drops onto dense fallback kernels that cannot index a wider state cap.
pub fn foldProven(t_len: c_int) bool {
    if (t_len < 1 or t_len > FOLD_MAX_SEQ) return false;
    if (fold_ok_key == null or fold_ok_key.?.nt != foldNt()) return false;
    if (foldDeclined(t_len)) return false;
    for (fold_ok) |row| if (row[@intCast(t_len)] == true) return true;
    return false;
}
var fold_cfg_key: ?FoldKey = null;
var fold_ok_key: ?FoldOkKey = null;

fn buildFoldConfig(tape: bool, g: Geometry, batch: c_int, state_cap: c_int, t_len: c_int, dt: mlx.mlx_dtype, st: mlx.mlx_dtype, swish: bool, has_joined: bool, cols: [7]c_int) !mlx.mlx_fast_metal_kernel_config {
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const seq_cap: c_int = @max(t_len - 1, 1);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, t_len, g.hv * g.dv }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ state_cap, 3, c }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ state_cap, g.hv, g.dv, g.dk }, 4, st));
    if (tape) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ seq_cap, state_cap, g.hv, g.dk + g.dv + 2 }, 4, .float32));
    } else try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ seq_cap, state_cap, g.hv, g.dv, g.dk }, 5, st));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ state_cap, 3 + t_len, c }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, g.hv * foldNt(), batch, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, foldNt(), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", st));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "GT", gateDtype(dt, st)));
    inline for (.{ .{ "HK", g.hk }, .{ "HV", g.hv }, .{ "DK", g.dk }, .{ "DV", g.dv }, .{ "C", c }, .{ "NT", foldNt() }, .{ "SPLIT", @as(c_int, 1) }, .{ "TL", t_len } }) |kv|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    if (has_joined) {
        inline for (.{ "QSTRIDE", "ZSTRIDE", "ZOFF", "ASTRIDE", "AOFF", "BSTRIDE", "BOFF" }, 0..) |name, i|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, name, cols[i]));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SWISH", @intFromBool(swish)));
    return cfg;
}

/// A chain's recurSeq with the norm-gate and the rollback conv-input concat
/// folded in: gated [B,T,Hv*Dv] (rms_norm(y) * gate(z), swish or sigmoid), the
/// next conv state, the final state, state_seq [max(T-1,1),B,Hv,Dv,Dk]
/// and conv_input [B,3+T,C]. Bit-identical to recurSeq -> gdnNormGateFused ->
/// concat. Null outside the kernel's geometry or dtypes (caller keeps the
/// unfolded path). Draft trees take `recurTree` and `replay`.
pub fn recurSeqFold(g: Geometry, t_len: c_int, in: Inputs, swish: bool, s: mlx.mlx_stream) !?RecurSeqFold {
    return recurSeqFoldJoined(g, t_len, in, null, swish, s);
}

/// `recurSeqFold` reading a joined `[B,T,W]` in-projection buffer in place when
/// `joined` is supplied (and optionally sparse `in.row_map` state indexing).
pub fn recurSeqFoldJoined(g: Geometry, t_len: c_int, in: Inputs, joined: ?JoinedDecode, swish: bool, s: mlx.mlx_stream) !?RecurSeqFold {
    return foldJoined(g, t_len, in, joined, swish, false, s);
}

/// With tape enabled, the fourth output holds [T-1,B,Hv,Dk+Dv+2] replay operands.
pub fn foldJoined(g: Geometry, t_len: c_int, in: Inputs, joined: ?JoinedDecode, swish: bool, tape: bool, s: mlx.mlx_stream) !?RecurSeqFold {
    if (!mlx.streamIsGpu(s)) return null;
    if (tape and (joined == null or in.row_map != null or t_len < 2 or t_len > 3 or mlx.mlx_array_dtype(in.ssm_state) != .float32)) return null;
    if (t_len < 1 or t_len > FOLD_MAX_SEQ) return null;
    if (g.dk != 128 or g.dv != 128 or @rem(g.hv, g.hk) != 0) return null;
    const c = 2 * g.hk * g.dk + g.hv * g.dv;
    const vdim = g.hv * g.dv;
    const lead = if (joined) |j| j.all else in.qkv;
    const lead_sh = mlx.getShape(lead);
    if (lead_sh.len != 3 or lead_sh[0] < 1 or lead_sh[0] > recurMaxBatch() or lead_sh[1] != t_len) return null;
    const batch = lead_sh[0];
    const has_rm = in.row_map != null;
    const state_cap: c_int = if (in.row_map) |rm| blk: {
        if (!rowMapFits(batch, rm)) return null;
        break :blk rm.cap;
    } else batch;
    const dt = mlx.mlx_array_dtype(lead);
    if (dt != .bfloat16 and dt != .float16) return null;
    for ([_]mlx.mlx_array{ in.conv_state, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale, in.norm_w }) |arr|
        if (mlx.mlx_array_dtype(arr) != dt) return null;
    if (mlx.mlx_array_dtype(in.eps) != .float32) return null;
    const st = mlx.mlx_array_dtype(in.ssm_state);
    if (st != dt and st != .float32) return null;
    var cols: [7]c_int = .{ c, vdim, 0, g.hv, 0, g.hv, 0 };
    if (joined) |j| {
        const cs_sh = mlx.getShape(in.conv_state);
        const st_sh = mlx.getShape(in.ssm_state);
        const w = lead_sh[2];
        if (w < c or j.z_off < 0 or j.z_off + vdim > w or j.a_off < 0 or j.a_off + g.hv > w or j.b_off < 0 or j.b_off + g.hv > w) return null;
        if (cs_sh.len != 3 or cs_sh[0] != state_cap or cs_sh[1] != 3 or cs_sh[2] != c) return null;
        if (st_sh.len != 4 or st_sh[0] != state_cap or st_sh[1] != g.hv or st_sh[2] != g.dv or st_sh[3] != g.dk) return null;
        if (!sizeIs(in.conv_w, 4 * c) or !sizeIs(in.A_log, g.hv) or !sizeIs(in.dt_bias, g.hv) or !sizeIs(in.q_scale, 1) or !sizeIs(in.k_scale, 1) or !sizeIs(in.norm_w, g.dv) or !sizeIs(in.eps, 1)) return null;
        cols = .{ w, w, j.z_off, w, j.a_off, w, j.b_off };
    } else {
        for ([_]mlx.mlx_array{ in.a, in.b, in.z }) |arr|
            if (mlx.mlx_array_dtype(arr) != dt) return null;
        if (!inputsFitBatchCap(g, batch, state_cap, t_len, in, true)) return null;
    }
    if (in.rollback) |rb| {
        if (!rollbackFits(g, state_cap, st, rb)) return null;
    }
    const has_joined = joined != null;
    const has_rb = in.rollback != null;
    const var_idx: usize = if (tape) 8 + @as(usize, @intFromBool(has_rb)) else (@as(usize, @intFromBool(has_joined)) << 2) | (@as(usize, @intFromBool(has_rb)) << 1) | @as(usize, @intFromBool(has_rm));
    const ok_key = FoldOkKey{ .k = .{ .g = g, .dt = dt, .st = st }, .swish = swish, .nt = foldNt() };
    if (fold_ok_key == null or !std.meta.eql(fold_ok_key.?, ok_key)) {
        fold_ok = @splat(@splat(null));
        fold_ok_key = ok_key;
    }
    const key = FoldKey{ .tape = tape, .k = .{ .g = g, .dt = dt, .st = st }, .swish = swish, .nt = foldNt(), .joined = has_joined, .cols = cols, .state_cap = if (has_rm) state_cap else 0, .has_rm = has_rm };
    if (fold_cfg_key == null or !std.meta.eql(fold_cfg_key.?, key)) {
        for (&fold_cfgs) |*row| for (row) |*slot| if (slot.*) |cfg_old| {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg_old);
            slot.* = null;
        };
        fold_cfg_key = key;
    }
    const b_idx: usize = @intCast(batch);
    const idx: usize = @intCast(t_len);
    const ok_slot = &fold_ok[var_idx][idx];
    if (ok_slot.* == false) return null;
    if (fold_cfgs[b_idx][idx] == null) fold_cfgs[b_idx][idx] = try buildFoldConfig(tape, g, batch, state_cap, t_len, dt, st, swish, has_joined, cols);

    if (k1f_kernels[var_idx] == null) {
        const names = [_][*:0]const u8{
            "msv_gdn_decode_recur_seq_fold",
            "msv_gdn_decode_recur_seq_fold_rm",
            "msv_gdn_decode_recur_seq_fold_rb",
            "msv_gdn_decode_recur_seq_fold_rb_rm",
            "msv_gdn_decode_recur_seq_fold_j",
            "msv_gdn_decode_recur_seq_fold_j_rm",
            "msv_gdn_decode_recur_seq_fold_j_rb",
            "msv_gdn_decode_recur_seq_fold_j_rb_rm",
            "msv_gdn_decode_recur_seq_fold_tape",
            "msv_gdn_decode_recur_seq_fold_tape_rb",
        };
        const headers = [_][*:0]const u8{
            HEADER,
            ROWMAP_HEADER,
            ROLLBACK_HEADER,
            ROLLBACK_ROWMAP_HEADER,
            JOINED_HEADER,
            JOINED_ROWMAP_HEADER,
            JOINED_ROLLBACK_HEADER,
            JOINED_ROLLBACK_ROWMAP_HEADER,
            "#define MSV_GDN_TAPE 1\n" ++ JOINED_HEADER,
            "#define MSV_GDN_TAPE 1\n" ++ JOINED_ROLLBACK_HEADER,
        };
        var in_names: [16][*:0]const u8 = undefined;
        @memcpy(in_names[0..FOLD_BASE_INPUTS.len], &FOLD_BASE_INPUTS);
        var ni: usize = FOLD_BASE_INPUTS.len;
        if (has_rb) {
            in_names[ni] = "prev_state_seq";
            ni += 1;
            in_names[ni] = "rollback_idx";
            ni += 1;
        }
        if (has_rm) {
            in_names[ni] = "row_map";
            ni += 1;
        }
        k1f_kernels[var_idx] = try makeKernel(names[var_idx], in_names[0..ni], &.{ "gated", "conv_out", "state_out", "state_seq", "conv_in" }, K1S_FOLD_SOURCE, headers[var_idx]);
        kernel_compiles +%= 1;
    }

    var keep: [10]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (keep) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    var kn: usize = 0;
    const contig = struct {
        fn push(buf: *[10]mlx.mlx_array, count: *usize, src: mlx.mlx_array, st_s: mlx.mlx_stream) !mlx.mlx_array {
            buf[count.*] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_contiguous(&buf[count.*], src, false, st_s));
            const out = buf[count.*];
            count.* += 1;
            return out;
        }
    }.push;
    var s_qkv: mlx.mlx_array = undefined;
    var s_a: mlx.mlx_array = undefined;
    var s_b: mlx.mlx_array = undefined;
    var s_z: mlx.mlx_array = undefined;
    if (joined) |j| {
        s_qkv = if (batch > 1) try contig(&keep, &kn, j.all, s) else j.all;
        s_a = s_qkv;
        s_b = s_qkv;
        s_z = s_qkv;
    } else if (batch > 1) {
        s_qkv = try contig(&keep, &kn, in.qkv, s);
        s_a = try contig(&keep, &kn, in.a, s);
        s_b = try contig(&keep, &kn, in.b, s);
        s_z = try contig(&keep, &kn, in.z, s);
    } else {
        s_qkv = in.qkv;
        s_a = in.a;
        s_b = in.b;
        s_z = in.z;
    }
    const s_cs = if (state_cap > 1) try contig(&keep, &kn, in.conv_state, s) else in.conv_state;
    const s_ss = if (state_cap > 1) try contig(&keep, &kn, in.ssm_state, s) else in.ssm_state;
    var in1: [16]mlx.mlx_array = undefined;
    var n_in: usize = 0;
    for ([_]mlx.mlx_array{ s_qkv, s_a, s_b, s_cs, s_ss, in.conv_w, in.A_log, in.dt_bias, in.q_scale, in.k_scale, s_z, in.norm_w, in.eps }) |a| {
        in1[n_in] = a;
        n_in += 1;
    }
    if (in.rollback) |rb| {
        in1[n_in] = try contig(&keep, &kn, rb.prev_state_seq, s);
        n_in += 1;
        in1[n_in] = try contig(&keep, &kn, rb.idx, s);
        n_in += 1;
    }
    if (in.row_map) |rm| {
        in1[n_in] = try contig(&keep, &kn, rm.map, s);
        n_in += 1;
    }
    const v1 = mlx.mlx_vector_array_new_data(&in1, n_in);
    defer _ = mlx.mlx_vector_array_free(v1);
    var o1 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o1);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o1, k1f_kernels[var_idx].?, v1, fold_cfgs[b_idx][idx].?, s));
    var out: [5]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    errdefer for (out) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (&out, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, o1, i));
    // A pipeline's thread limit is per GPU and known only once MLX builds it (896 for this
    // kernel on some GPUs). The first dispatch per width evaluates here; a refusal is taken
    // off the latch and the caller keeps the unfolded chain. Any other error stays latched.
    if (ok_slot.* == null and !mlx.errorPending()) {
        kernel_compiles +%= 1;
        _ = mlx.mlx_eval(o1);
        if (mlx.takeErrorIf("maximum allowed threads per threadgroup")) {
            ok_slot.* = false;
            log.info("[gdn-fold] declined at T={d}: this GPU's pipeline runs fewer than {d} threads per threadgroup\n", .{ t_len, foldNt() });
            for (out) |a| _ = mlx.mlx_array_free(a);
            return null;
        }
        // Only a clean eval says the pipeline runs; any other error stays latched and decides nothing.
        if (!mlx.errorPending()) ok_slot.* = true;
    }
    return .{ .gated = out[0], .conv_state = out[1], .ssm_state = out[2], .state_seq = out[3], .conv_input = out[4] };
}

test "recurFold: bit-identical to recur + gdnNormGateFused for separate and joined inputs (B=1,4,16,32,64)" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const rand = @import("../attention/attn256.zig").attn256RandBf16;
    const maxDiff = @import("../attention/attn256.zig").attn256MaxDiff;
    const df = @import("decode_fused.zig");

    var prng = std.Random.DefaultPrng.init(0x9d4f01d);
    const rnd = prng.random();
    const g = Geometry{ .hk = 16, .hv = 32, .dk = 128, .dv = 128 };
    const c_dim: c_int = 2 * g.hk * g.dk + g.hv * g.dv;
    const v_dim: c_int = g.hv * g.dv;

    const conv_w = try rand(rnd, &.{ c_dim, 4, 1 }, s);
    defer _ = mlx.mlx_array_free(conv_w);
    const A_log = try rand(rnd, &.{g.hv}, s);
    defer _ = mlx.mlx_array_free(A_log);
    const dt_bias = try rand(rnd, &.{g.hv}, s);
    defer _ = mlx.mlx_array_free(dt_bias);
    const norm_w = try rand(rnd, &.{g.dv}, s);
    defer _ = mlx.mlx_array_free(norm_w);
    const qs_f = mlx.mlx_array_new_float(1.0 / 128.0);
    defer _ = mlx.mlx_array_free(qs_f);
    var q_scale = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_scale);
    try mlx.check(mlx.mlx_astype(&q_scale, qs_f, .bfloat16, s));
    const ks_f = mlx.mlx_array_new_float(1.0 / @sqrt(@as(f32, 128.0)));
    defer _ = mlx.mlx_array_free(ks_f);
    var k_scale = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_scale);
    try mlx.check(mlx.mlx_astype(&k_scale, ks_f, .bfloat16, s));
    const eps = mlx.mlx_array_new_float(1e-6);
    defer _ = mlx.mlx_array_free(eps);

    for ([_]c_int{ 1, 4, 16, 32, 64 }) |batch| {
        const qkv = try rand(rnd, &.{ batch, 1, c_dim }, s);
        defer _ = mlx.mlx_array_free(qkv);
        const z = try rand(rnd, &.{ batch, 1, v_dim }, s);
        defer _ = mlx.mlx_array_free(z);
        const a = try rand(rnd, &.{ batch, 1, g.hv }, s);
        defer _ = mlx.mlx_array_free(a);
        const b = try rand(rnd, &.{ batch, 1, g.hv }, s);
        defer _ = mlx.mlx_array_free(b);
        const conv_state = try rand(rnd, &.{ batch, 3, c_dim }, s);
        defer _ = mlx.mlx_array_free(conv_state);
        const ss_b = try rand(rnd, &.{ batch, g.hv, g.dv, g.dk }, s);
        defer _ = mlx.mlx_array_free(ss_b);
        var ssm_state = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ssm_state);
        try mlx.check(mlx.mlx_astype(&ssm_state, ss_b, .float32, s));

        const ins = Inputs{
            .qkv = qkv,
            .z = z,
            .a = a,
            .b = b,
            .conv_state = conv_state,
            .ssm_state = ssm_state,
            .conv_w = conv_w,
            .A_log = A_log,
            .dt_bias = dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .norm_w = norm_w,
            .eps = eps,
            .signs = .{ .ctx = null },
        };

        const ref = (try recur(g, ins, s)) orelse return error.RecurDeclined;
        defer _ = mlx.mlx_array_free(ref.y);
        defer _ = mlx.mlx_array_free(ref.conv_state);
        defer _ = mlx.mlx_array_free(ref.ssm_state);
        const ref_gated = (try df.gdnNormGateFused(s, ref.y, z, 0, v_dim, norm_w, eps, false, g.hv, g.dv, batch, 1)) orelse return error.NormGateDeclined;
        defer _ = mlx.mlx_array_free(ref_gated);

        // Separate inputs
        const sep = (try recurFold(g, ins, null, false, s)) orelse return error.RecurFoldDeclined;
        defer _ = mlx.mlx_array_free(sep.gated);
        defer _ = mlx.mlx_array_free(sep.conv_state);
        defer _ = mlx.mlx_array_free(sep.ssm_state);
        try std.testing.expectEqual(@as(f32, 0), try maxDiff(sep.gated, ref_gated, s));
        try std.testing.expectEqual(@as(f32, 0), try maxDiff(sep.conv_state, ref.conv_state, s));
        try std.testing.expectEqual(@as(f32, 0), try maxDiff(sep.ssm_state, ref.ssm_state, s));

        // Joined `[qkv | z | a | b]` in-place read
        const parts = [_]mlx.mlx_array{ qkv, z, a, b };
        const pvec = mlx.mlx_vector_array_new_data(&parts, parts.len);
        defer _ = mlx.mlx_vector_array_free(pvec);
        var joined_all = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(joined_all);
        try mlx.check(mlx.mlx_concatenate_axis(&joined_all, pvec, 2, s));
        const j_out = (try recurFold(g, ins, .{
            .all = joined_all,
            .z_off = c_dim,
            .a_off = c_dim + v_dim,
            .b_off = c_dim + v_dim + g.hv,
        }, false, s)) orelse return error.RecurFoldJoinedDeclined;
        defer _ = mlx.mlx_array_free(j_out.gated);
        defer _ = mlx.mlx_array_free(j_out.conv_state);
        defer _ = mlx.mlx_array_free(j_out.ssm_state);
        try std.testing.expectEqual(@as(f32, 0), try maxDiff(j_out.gated, ref_gated, s));
        try std.testing.expectEqual(@as(f32, 0), try maxDiff(j_out.conv_state, ref.conv_state, s));
        try std.testing.expectEqual(@as(f32, 0), try maxDiff(j_out.ssm_state, ref.ssm_state, s));
    }
}

test "gdn fused rollback-on-read: recurFold, recurSeq and recurSeqFold match eager selection bit-identically (B=4,32,64)" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const rand = @import("../attention/attn256.zig").attn256RandBf16;
    const maxDiff = @import("../attention/attn256.zig").attn256MaxDiff;

    var prng = std.Random.DefaultPrng.init(0x3b77_0019);
    const rnd = prng.random();
    const g = Geometry{ .hk = 16, .hv = 32, .dk = 128, .dv = 128 };
    const c_dim: c_int = 2 * g.hk * g.dk + g.hv * g.dv;
    const v_dim: c_int = g.hv * g.dv;

    const conv_w = try rand(rnd, &.{ c_dim, 4, 1 }, s);
    defer _ = mlx.mlx_array_free(conv_w);
    const A_log = try rand(rnd, &.{g.hv}, s);
    defer _ = mlx.mlx_array_free(A_log);
    const dt_bias = try rand(rnd, &.{g.hv}, s);
    defer _ = mlx.mlx_array_free(dt_bias);
    const norm_w = try rand(rnd, &.{g.dv}, s);
    defer _ = mlx.mlx_array_free(norm_w);
    const qs_f = mlx.mlx_array_new_float(1.0 / 128.0);
    defer _ = mlx.mlx_array_free(qs_f);
    var q_scale = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_scale);
    try mlx.check(mlx.mlx_astype(&q_scale, qs_f, .bfloat16, s));
    const ks_f = mlx.mlx_array_new_float(1.0 / @sqrt(@as(f32, 128.0)));
    defer _ = mlx.mlx_array_free(ks_f);
    var k_scale = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_scale);
    try mlx.check(mlx.mlx_astype(&k_scale, ks_f, .bfloat16, s));
    const eps = mlx.mlx_array_new_float(1e-6);
    defer _ = mlx.mlx_array_free(eps);

    for ([_]c_int{ 4, 32, 64 }) |batch| {
        const s_prev: c_int = if (batch == 4) 3 else 1;
        const ss_b = try rand(rnd, &.{ batch, g.hv, g.dv, g.dk }, s);
        defer _ = mlx.mlx_array_free(ss_b);
        var state_in = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(state_in);
        try mlx.check(mlx.mlx_astype(&state_in, ss_b, .float32, s));

        const ps_b = try rand(rnd, &.{ s_prev, batch, g.hv, g.dv, g.dk }, s);
        defer _ = mlx.mlx_array_free(ps_b);
        var prev_seq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prev_seq);
        try mlx.check(mlx.mlx_astype(&prev_seq, ps_b, .float32, s));

        // Mix full-accept (-1) and rolled-back (0..s_prev-1) rows across the batch.
        var ridx_buf: [MAX_BATCH_ROWS]i32 = undefined;
        var sel_buf: [MAX_BATCH_ROWS]i32 = undefined;
        const bn: usize = @intCast(batch);
        for (0..bn) |i| {
            if (i % 4 == 0) {
                ridx_buf[i] = @intCast(i % @as(usize, @intCast(s_prev)));
                sel_buf[i] = ridx_buf[i];
            } else {
                ridx_buf[i] = -1;
                sel_buf[i] = s_prev;
            }
        }
        const ridx = mlx.mlx_array_new_data(&ridx_buf, &[_]c_int{batch}, 1, .int32);
        defer _ = mlx.mlx_array_free(ridx);

        // Reference materialized initial state via concat + take_along_axis.
        var st_exp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(st_exp);
        try mlx.check(mlx.mlx_expand_dims(&st_exp, state_in, 0, s));
        const cat_parts = [_]mlx.mlx_array{ prev_seq, st_exp };
        const cat_vec = mlx.mlx_vector_array_new_data(&cat_parts, 2);
        defer _ = mlx.mlx_vector_array_free(cat_vec);
        var all_st = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(all_st);
        try mlx.check(mlx.mlx_concatenate_axis(&all_st, cat_vec, 0, s));
        const sel_idx = mlx.mlx_array_new_data(&sel_buf, &[_]c_int{ 1, batch, 1, 1, 1 }, 5, .int32);
        defer _ = mlx.mlx_array_free(sel_idx);
        var taken = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(taken);
        try mlx.check(mlx.mlx_take_along_axis(&taken, all_st, sel_idx, 0, s));
        var ref_state = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_state);
        try mlx.check(mlx.mlx_reshape(&ref_state, taken, &[_]c_int{ batch, g.hv, g.dv, g.dk }, 4, s));

        const conv_state = try rand(rnd, &.{ batch, 3, c_dim }, s);
        defer _ = mlx.mlx_array_free(conv_state);

        // 1. Plain decode recurFold (S = 1).
        {
            const qkv = try rand(rnd, &.{ batch, 1, c_dim }, s);
            defer _ = mlx.mlx_array_free(qkv);
            const z = try rand(rnd, &.{ batch, 1, v_dim }, s);
            defer _ = mlx.mlx_array_free(z);
            const a = try rand(rnd, &.{ batch, 1, g.hv }, s);
            defer _ = mlx.mlx_array_free(a);
            const b = try rand(rnd, &.{ batch, 1, g.hv }, s);
            defer _ = mlx.mlx_array_free(b);
            var ins = Inputs{
                .qkv = qkv,
                .z = z,
                .a = a,
                .b = b,
                .conv_state = conv_state,
                .ssm_state = ref_state,
                .conv_w = conv_w,
                .A_log = A_log,
                .dt_bias = dt_bias,
                .q_scale = q_scale,
                .k_scale = k_scale,
                .norm_w = norm_w,
                .eps = eps,
                .signs = .{ .ctx = null },
            };
            const ref = (try recurFold(g, ins, null, false, s)) orelse return error.RecurFoldDeclined;
            defer _ = mlx.mlx_array_free(ref.gated);
            defer _ = mlx.mlx_array_free(ref.conv_state);
            defer _ = mlx.mlx_array_free(ref.ssm_state);

            ins.ssm_state = state_in;
            ins.rollback = .{ .prev_state_seq = prev_seq, .idx = ridx };
            const got = (try recurFold(g, ins, null, false, s)) orelse return error.RecurFoldRbDeclined;
            defer _ = mlx.mlx_array_free(got.gated);
            defer _ = mlx.mlx_array_free(got.conv_state);
            defer _ = mlx.mlx_array_free(got.ssm_state);
            try std.testing.expectEqual(@as(f32, 0), try maxDiff(got.gated, ref.gated, s));
            try std.testing.expectEqual(@as(f32, 0), try maxDiff(got.conv_state, ref.conv_state, s));
            try std.testing.expectEqual(@as(f32, 0), try maxDiff(got.ssm_state, ref.ssm_state, s));
        }

        // 2. Verify recurSeqFold + recurSeq (S = 2).
        {
            const seq: c_int = 2;
            const qkv = try rand(rnd, &.{ batch, seq, c_dim }, s);
            defer _ = mlx.mlx_array_free(qkv);
            const z = try rand(rnd, &.{ batch, seq, v_dim }, s);
            defer _ = mlx.mlx_array_free(z);
            const a = try rand(rnd, &.{ batch, seq, g.hv }, s);
            defer _ = mlx.mlx_array_free(a);
            const b = try rand(rnd, &.{ batch, seq, g.hv }, s);
            defer _ = mlx.mlx_array_free(b);
            var ins = Inputs{
                .qkv = qkv,
                .z = z,
                .a = a,
                .b = b,
                .conv_state = conv_state,
                .ssm_state = ref_state,
                .conv_w = conv_w,
                .A_log = A_log,
                .dt_bias = dt_bias,
                .q_scale = q_scale,
                .k_scale = k_scale,
                .norm_w = norm_w,
                .eps = eps,
                .signs = .{ .ctx = null },
            };
            const ref_f = (try recurSeqFold(g, seq, ins, false, s)) orelse return error.RecurSeqFoldDeclined;
            defer _ = mlx.mlx_array_free(ref_f.gated);
            defer _ = mlx.mlx_array_free(ref_f.conv_state);
            defer _ = mlx.mlx_array_free(ref_f.ssm_state);
            defer _ = mlx.mlx_array_free(ref_f.state_seq);
            defer _ = mlx.mlx_array_free(ref_f.conv_input);

            const ref_s = (try recurSeq(g, seq, ins, s)) orelse return error.RecurSeqDeclined;
            defer _ = mlx.mlx_array_free(ref_s.y);
            defer _ = mlx.mlx_array_free(ref_s.conv_state);
            defer _ = mlx.mlx_array_free(ref_s.ssm_state);
            defer _ = mlx.mlx_array_free(ref_s.state_seq);

            ins.ssm_state = state_in;
            ins.rollback = .{ .prev_state_seq = prev_seq, .idx = ridx };
            const got_f = (try recurSeqFold(g, seq, ins, false, s)) orelse return error.RecurSeqFoldRbDeclined;
            defer _ = mlx.mlx_array_free(got_f.gated);
            defer _ = mlx.mlx_array_free(got_f.conv_state);
            defer _ = mlx.mlx_array_free(got_f.ssm_state);
            defer _ = mlx.mlx_array_free(got_f.state_seq);
            defer _ = mlx.mlx_array_free(got_f.conv_input);
            try std.testing.expectEqual(@as(f32, 0), try maxDiff(got_f.gated, ref_f.gated, s));
            try std.testing.expectEqual(@as(f32, 0), try maxDiff(got_f.conv_state, ref_f.conv_state, s));
            try std.testing.expectEqual(@as(f32, 0), try maxDiff(got_f.ssm_state, ref_f.ssm_state, s));
            try std.testing.expectEqual(@as(f32, 0), try maxDiff(got_f.state_seq, ref_f.state_seq, s));
            try std.testing.expectEqual(@as(f32, 0), try maxDiff(got_f.conv_input, ref_f.conv_input, s));

            const got_s = (try recurSeq(g, seq, ins, s)) orelse return error.RecurSeqRbDeclined;
            defer _ = mlx.mlx_array_free(got_s.y);
            defer _ = mlx.mlx_array_free(got_s.conv_state);
            defer _ = mlx.mlx_array_free(got_s.ssm_state);
            defer _ = mlx.mlx_array_free(got_s.state_seq);
            try std.testing.expectEqual(@as(f32, 0), try maxDiff(got_s.y, ref_s.y, s));
            try std.testing.expectEqual(@as(f32, 0), try maxDiff(got_s.conv_state, ref_s.conv_state, s));
            try std.testing.expectEqual(@as(f32, 0), try maxDiff(got_s.ssm_state, ref_s.ssm_state, s));
            try std.testing.expectEqual(@as(f32, 0), try maxDiff(got_s.state_seq, ref_s.state_seq, s));
        }
    }
}

test "gdn sparse row_map + joined recurSeqFoldJoined and recurFold match dense reference bit-identically" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const rand = @import("../attention/attn256.zig").attn256RandBf16;
    const maxDiff = @import("../attention/attn256.zig").attn256MaxDiff;

    var prng = std.Random.DefaultPrng.init(0x5a17b00c);
    const rnd = prng.random();
    const g = Geometry{ .hk = 16, .hv = 32, .dk = 128, .dv = 128 };
    const c_dim: c_int = 2 * g.hk * g.dk + g.hv * g.dv;
    const v_dim: c_int = g.hv * g.dv;

    const conv_w = try rand(rnd, &.{ c_dim, 4, 1 }, s);
    defer _ = mlx.mlx_array_free(conv_w);
    const A_log = try rand(rnd, &.{g.hv}, s);
    defer _ = mlx.mlx_array_free(A_log);
    const dt_bias = try rand(rnd, &.{g.hv}, s);
    defer _ = mlx.mlx_array_free(dt_bias);
    const norm_w = try rand(rnd, &.{g.dv}, s);
    defer _ = mlx.mlx_array_free(norm_w);
    const q_scale_f = mlx.mlx_array_new_float(1.0 / @as(f32, @floatFromInt(g.dk)));
    defer _ = mlx.mlx_array_free(q_scale_f);
    var q_scale = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_scale);
    try mlx.check(mlx.mlx_astype(&q_scale, q_scale_f, .bfloat16, s));
    const k_scale_f = mlx.mlx_array_new_float(1.0 / @sqrt(@as(f32, @floatFromInt(g.dk))));
    defer _ = mlx.mlx_array_free(k_scale_f);
    var k_scale = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_scale);
    try mlx.check(mlx.mlx_astype(&k_scale, k_scale_f, .bfloat16, s));
    const eps = mlx.mlx_array_new_float(1e-6);
    defer _ = mlx.mlx_array_free(eps);

    const cap: c_int = 8;
    const active: c_int = 5;
    const seq: c_int = 2;
    const row_ids = [_]i32{ 0, 2, 3, 5, 7 };
    const rm_arr = mlx.mlx_array_new_data(&row_ids, &.{active}, 1, .int32);
    defer _ = mlx.mlx_array_free(rm_arr);

    const conv_cap = try rand(rnd, &.{ cap, 3, c_dim }, s);
    defer _ = mlx.mlx_array_free(conv_cap);
    const state_cap_bf = try rand(rnd, &.{ cap, g.hv, g.dv, g.dk }, s);
    defer _ = mlx.mlx_array_free(state_cap_bf);
    var state_cap = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(state_cap);
    try mlx.check(mlx.mlx_astype(&state_cap, state_cap_bf, .float32, s));
    const prev_cap_bf = try rand(rnd, &.{ 1, cap, g.hv, g.dv, g.dk }, s);
    defer _ = mlx.mlx_array_free(prev_cap_bf);
    var prev_cap = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prev_cap);
    try mlx.check(mlx.mlx_astype(&prev_cap, prev_cap_bf, .float32, s));
    const rb_cap_vals = [_]i32{ -1, 0, 0, -1, 0, 0, -1, -1 };
    const rb_cap = mlx.mlx_array_new_data(&rb_cap_vals, &.{cap}, 1, .int32);
    defer _ = mlx.mlx_array_free(rb_cap);

    // Dense reference inputs gathered at `row_ids`.
    var conv_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv_ref);
    try mlx.check(mlx.mlx_take_axis(&conv_ref, conv_cap, rm_arr, 0, s));
    var state_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(state_ref);
    try mlx.check(mlx.mlx_take_axis(&state_ref, state_cap, rm_arr, 0, s));
    var prev_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prev_ref);
    try mlx.check(mlx.mlx_take_axis(&prev_ref, prev_cap, rm_arr, 1, s));
    var rb_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rb_ref);
    try mlx.check(mlx.mlx_take_axis(&rb_ref, rb_cap, rm_arr, 0, s));

    // Joined + sparse + rollback verify (`recurSeqFoldJoined`).
    const qkv = try rand(rnd, &.{ active, seq, c_dim }, s);
    defer _ = mlx.mlx_array_free(qkv);
    const z = try rand(rnd, &.{ active, seq, v_dim }, s);
    defer _ = mlx.mlx_array_free(z);
    const a = try rand(rnd, &.{ active, seq, g.hv }, s);
    defer _ = mlx.mlx_array_free(a);
    const b = try rand(rnd, &.{ active, seq, g.hv }, s);
    defer _ = mlx.mlx_array_free(b);
    const parts = [_]mlx.mlx_array{ qkv, z, a, b };
    const pvec = mlx.mlx_vector_array_new_data(&parts, parts.len);
    defer _ = mlx.mlx_vector_array_free(pvec);
    var in_all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(in_all);
    try mlx.check(mlx.mlx_concatenate_axis(&in_all, pvec, 2, s));

    const ref_v = (try recurSeqFold(g, seq, .{
        .qkv = qkv,
        .z = z,
        .a = a,
        .b = b,
        .conv_state = conv_ref,
        .ssm_state = state_ref,
        .conv_w = conv_w,
        .A_log = A_log,
        .dt_bias = dt_bias,
        .q_scale = q_scale,
        .k_scale = k_scale,
        .norm_w = norm_w,
        .eps = eps,
        .signs = .{ .ctx = null },
        .rollback = .{ .prev_state_seq = prev_ref, .idx = rb_ref },
    }, false, s)) orelse return error.RefSeqFoldDeclined;
    defer _ = mlx.mlx_array_free(ref_v.gated);
    defer _ = mlx.mlx_array_free(ref_v.conv_state);
    defer _ = mlx.mlx_array_free(ref_v.ssm_state);
    defer _ = mlx.mlx_array_free(ref_v.state_seq);
    defer _ = mlx.mlx_array_free(ref_v.conv_input);

    const got_v = (try recurSeqFoldJoined(g, seq, .{
        .qkv = .{ .ctx = null },
        .z = .{ .ctx = null },
        .a = .{ .ctx = null },
        .b = .{ .ctx = null },
        .conv_state = conv_cap,
        .ssm_state = state_cap,
        .conv_w = conv_w,
        .A_log = A_log,
        .dt_bias = dt_bias,
        .q_scale = q_scale,
        .k_scale = k_scale,
        .norm_w = norm_w,
        .eps = eps,
        .signs = .{ .ctx = null },
        .rollback = .{ .prev_state_seq = prev_cap, .idx = rb_cap },
        .row_map = .{ .map = rm_arr, .cap = cap },
    }, .{
        .all = in_all,
        .z_off = c_dim,
        .a_off = c_dim + v_dim,
        .b_off = c_dim + v_dim + g.hv,
    }, false, s)) orelse return error.SparseJoinedSeqFoldDeclined;
    defer _ = mlx.mlx_array_free(got_v.gated);
    defer _ = mlx.mlx_array_free(got_v.conv_state);
    defer _ = mlx.mlx_array_free(got_v.ssm_state);
    defer _ = mlx.mlx_array_free(got_v.state_seq);
    defer _ = mlx.mlx_array_free(got_v.conv_input);

    try std.testing.expectEqual(@as(f32, 0), try maxDiff(got_v.gated, ref_v.gated, s));
    var got_cs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got_cs);
    try mlx.check(mlx.mlx_take_axis(&got_cs, got_v.conv_state, rm_arr, 0, s));
    try std.testing.expectEqual(@as(f32, 0), try maxDiff(got_cs, ref_v.conv_state, s));
    var got_ss = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got_ss);
    try mlx.check(mlx.mlx_take_axis(&got_ss, got_v.ssm_state, rm_arr, 0, s));
    try std.testing.expectEqual(@as(f32, 0), try maxDiff(got_ss, ref_v.ssm_state, s));
    var got_seq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got_seq);
    try mlx.check(mlx.mlx_take_axis(&got_seq, got_v.state_seq, rm_arr, 1, s));
    try std.testing.expectEqual(@as(f32, 0), try maxDiff(got_seq, ref_v.state_seq, s));
    var got_ci = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got_ci);
    try mlx.check(mlx.mlx_take_axis(&got_ci, got_v.conv_input, rm_arr, 0, s));
    try std.testing.expectEqual(@as(f32, 0), try maxDiff(got_ci, ref_v.conv_input, s));
}
