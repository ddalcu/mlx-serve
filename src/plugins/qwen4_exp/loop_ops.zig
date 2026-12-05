//! Pure-MLX loop math ops for `qwen4_exp` looped-depth adapters (`HCWorkspaceEntry`,
//! `HCCrossPassMixer`, and `LoopCD-Hidden`).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const device = @import("../../mlx/device.zig");
const loop = @import("loop.zig");

const eps: f32 = 1e-6;

pub const EntryGpu = struct {
    one_plus_norm_s: mlx.mlx_array = .{ .ctx = null },
    one_plus_norm_a: mlx.mlx_array = .{ .ctx = null },
    entry_a_t: mlx.mlx_array = .{ .ctx = null },
    entry_b_t: mlx.mlx_array = .{ .ctx = null },
    gs_tanh: []mlx.mlx_array = &.{},
    gm: []mlx.mlx_array = &.{},

    fn deinit(self: *EntryGpu, a: std.mem.Allocator) void {
        freeArray(&self.one_plus_norm_s);
        freeArray(&self.one_plus_norm_a);
        freeArray(&self.entry_a_t);
        freeArray(&self.entry_b_t);
        freeArraySlice(a, &self.gs_tanh);
        freeArraySlice(a, &self.gm);
        self.* = .{};
    }
};

pub const MixerGpu = struct {
    layer_id: u32 = 0,
    one_plus_norm: mlx.mlx_array = .{ .ctx = null },
    mix_a_t: mlx.mlx_array = .{ .ctx = null },
    mix_b_t: mlx.mlx_array = .{ .ctx = null },
    one_plus_dkappa: []mlx.mlx_array = &.{},
    gamma: []mlx.mlx_array = &.{},

    fn deinit(self: *MixerGpu, a: std.mem.Allocator) void {
        freeArray(&self.one_plus_norm);
        freeArray(&self.mix_a_t);
        freeArray(&self.mix_b_t);
        freeArraySlice(a, &self.one_plus_dkappa);
        freeArraySlice(a, &self.gamma);
        self.* = .{};
    }
};

pub const LoopRuntime = struct {
    allocator: std.mem.Allocator,
    meta: loop.Meta,
    effective_depth: u32,
    cd_omega: f32,
    cd_ref: loop.CdRef,
    resident_bytes: u64 = 0,
    entry: EntryGpu = .{},
    mixers: []MixerGpu = &.{},

    pub fn loadFromHost(
        s: mlx.mlx_stream,
        host: *const loop.LoadedHost,
        effective_depth: u32,
        cd_omega: f32,
        cd_ref: loop.CdRef,
    ) !LoopRuntime {
        const a = host.allocator;
        const m = host.meta;
        if (m.num_passes < 1 or effective_depth < 1 or effective_depth > m.num_passes) {
            return error.LoopDepthInvalid;
        }
        if (!std.math.isFinite(cd_omega) or cd_omega < 0.0) {
            return error.LoopManifestInvalid;
        }

        var rt: LoopRuntime = .{
            .allocator = a,
            .meta = m,
            .effective_depth = effective_depth,
            .cd_omega = cd_omega,
            .cd_ref = cd_ref,
        };
        errdefer rt.deinit();

        var eval_list = std.ArrayList(mlx.mlx_array).empty;
        defer eval_list.deinit(a);

        const hc: c_int = @intCast(m.hc_count);
        const d: c_int = @intCast(m.hidden_size);
        const hc_d: c_int = hc * d;
        const two_hc_d: c_int = 2 * hc_d;
        const pass_slots: usize = m.num_passes - 1;

        rt.entry.one_plus_norm_s = try uploadOnePlusF32(s, host.entry.norm_s, &.{ 1, hc, d }, &eval_list, a);
        rt.entry.one_plus_norm_a = try uploadOnePlusF32(s, host.entry.norm_a, &.{ 1, hc, d }, &eval_list, a);
        rt.entry.entry_a_t = try uploadWordsAsF32(s, host.entry.entry_a_t, &.{ two_hc_d, @intCast(host.entry.rank) }, m.dtype, &eval_list, a);
        rt.entry.entry_b_t = try uploadWordsAsF32(s, host.entry.entry_b_t, &.{ @intCast(host.entry.rank), hc_d }, m.dtype, &eval_list, a);

        if (pass_slots > 0) {
            rt.entry.gs_tanh = try a.alloc(mlx.mlx_array, pass_slots);
            @memset(rt.entry.gs_tanh, .{ .ctx = null });
            rt.entry.gm = try a.alloc(mlx.mlx_array, pass_slots);
            @memset(rt.entry.gm, .{ .ctx = null });
            for (0..pass_slots) |ps| {
                rt.entry.gs_tanh[ps] = try uploadF32(host.entry.gs_tanh[ps], &.{ 1, hc, d }, &eval_list, a);
                rt.entry.gm[ps] = try uploadF32(host.entry.gm[ps], &.{ 1, hc, d }, &eval_list, a);
            }
        }

        if (host.mixers.len > 0) {
            rt.mixers = try a.alloc(MixerGpu, host.mixers.len);
            @memset(rt.mixers, .{});
            for (host.mixers, rt.mixers) |*src, *dst| {
                dst.layer_id = src.layer_id;
                dst.one_plus_norm = try uploadOnePlusF32(s, src.norm, &.{ 1, hc, d }, &eval_list, a);
                dst.mix_a_t = try uploadWordsAsF32(s, src.mix_a_t, &.{ hc_d, @intCast(src.rank) }, m.dtype, &eval_list, a);
                dst.mix_b_t = try uploadWordsAsF32(s, src.mix_b_t, &.{ @intCast(src.rank), hc_d }, m.dtype, &eval_list, a);
                if (pass_slots > 0) {
                    dst.one_plus_dkappa = try a.alloc(mlx.mlx_array, pass_slots);
                    @memset(dst.one_plus_dkappa, .{ .ctx = null });
                    dst.gamma = try a.alloc(mlx.mlx_array, pass_slots);
                    @memset(dst.gamma, .{ .ctx = null });
                    for (0..pass_slots) |ps| {
                        dst.one_plus_dkappa[ps] = try uploadF32(src.one_plus_dkappa[ps], &.{ 1, hc, d }, &eval_list, a);
                        dst.gamma[ps] = try uploadF32(src.gamma[ps], &.{ 1, hc, d }, &eval_list, a);
                    }
                }
            }
        }

        if (eval_list.items.len > 0) {
            try ops.evalMany(eval_list.items);
        }

        var total_bytes: u64 = 0;
        for (eval_list.items) |arr| total_bytes += arrayBytes(arr);
        rt.resident_bytes = total_bytes;
        return rt;
    }

    pub fn deinit(self: *LoopRuntime) void {
        self.entry.deinit(self.allocator);
        for (self.mixers) |*m| m.deinit(self.allocator);
        if (self.mixers.len > 0) self.allocator.free(self.mixers);
        self.* = undefined;
    }

    pub fn residentBytes(self: *const LoopRuntime) u64 {
        return self.resident_bytes;
    }

    pub fn isActive(self: *const LoopRuntime) bool {
        return self.effective_depth >= 2;
    }

    pub fn applyWorkspaceEntry(
        self: *const LoopRuntime,
        s: mlx.mlx_stream,
        anchor_bhc: mlx.mlx_array,
        prev_bhc: mlx.mlx_array,
        pass: usize,
    ) !mlx.mlx_array {
        const dt = mlx.mlx_array_dtype(anchor_bhc);
        const sh = try validatePair(self, anchor_bhc, prev_bhc);
        if (pass == 0 or pass >= self.meta.num_passes or self.meta.num_passes < 2) {
            return error.LoopDepthInvalid;
        }
        const p_slot = self.meta.passSlot(pass);

        var g = ops.Graph.init(self.allocator, s);
        defer g.deinit();

        const a3 = try g.reshape(if (dt == .float32) anchor_bhc else try g.astype(anchor_bhc, .float32), &.{ sh.rows, sh.hc, sh.d });
        const p3 = try g.reshape(if (dt == .float32) prev_bhc else try g.astype(prev_bhc, .float32), &.{ sh.rows, sh.hc, sh.d });

        const rms_s = try rmsLastAxis(&g, p3);
        const rms_a = try rmsLastAxis(&g, a3);
        const ns = try g.mul(try g.div(p3, rms_s), self.entry.one_plus_norm_s);
        const na = try g.mul(try g.div(a3, rms_a), self.entry.one_plus_norm_a);

        const s_hat = switch (self.meta.s_hat_mode) {
            .mul_ref_rms => try g.mul(ns, rms_a),
            .rms_match => try g.mul(ns, try g.div(rms_a, try rmsLastAxis(&g, ns))),
        };
        const mixed = try g.add(a3, try g.mul(self.entry.gs_tanh[p_slot], try g.sub(s_hat, a3)));

        const ns_flat = try g.reshape(ns, &.{ sh.rows, sh.hc * sh.d });
        const na_flat = try g.reshape(na, &.{ sh.rows, sh.hc * sh.d });
        const cat = try g.concat(&.{ ns_flat, na_flat }, 1);
        const exact_f32 = dt == .float32;
        const mid = try matmulExactW(&g, cat, self.entry.entry_a_t, sh.rows, exact_f32);
        const acc_flat = try matmulExactW(&g, mid, self.entry.entry_b_t, sh.rows, exact_f32);
        var acc = try g.reshape(acc_flat, &.{ sh.rows, sh.hc, sh.d });

        if (self.meta.delta_rms_match) {
            const rms_acc = try rmsLastAxis(&g, acc);
            acc = try g.mul(acc, try g.div(rms_a, rms_acc));
        }

        const out3 = try g.add(mixed, try g.mul(self.entry.gm[p_slot], acc));
        const out_f32 = try g.reshape(out3, &.{ sh.b, sh.l, sh.hc * sh.d });
        const out_bhc = if (dt == .float32) out_f32 else try g.astype(out_f32, dt);
        return g.escape(out_bhc);
    }

    pub fn applyCrossPassMixer(
        self: *const LoopRuntime,
        s: mlx.mlx_stream,
        h_bhc: mlx.mlx_array,
        m_src_bhc: mlx.mlx_array,
        lid: usize,
        pass: usize,
    ) !mlx.mlx_array {
        const dt = mlx.mlx_array_dtype(h_bhc);
        const sh = try validatePair(self, h_bhc, m_src_bhc);
        const lid_u32 = std.math.cast(u32, lid) orelse return error.LoopBoundsInvalid;
        const midx = self.meta.mixerIndexOf(lid_u32) orelse return retainArray(h_bhc);
        if (pass == 0 or pass >= self.meta.num_passes or self.meta.num_passes < 2) {
            return error.LoopDepthInvalid;
        }
        const p_slot = self.meta.passSlot(pass);
        const mixer = &self.mixers[midx];

        var g = ops.Graph.init(self.allocator, s);
        defer g.deinit();

        const h3 = try g.reshape(if (dt == .float32) h_bhc else try g.astype(h_bhc, .float32), &.{ sh.rows, sh.hc, sh.d });
        const m3 = try g.reshape(if (dt == .float32) m_src_bhc else try g.astype(m_src_bhc, .float32), &.{ sh.rows, sh.hc, sh.d });

        const rms_m = try rmsLastAxis(&g, m3);
        const u = try g.mul(try g.div(m3, rms_m), mixer.one_plus_norm);
        const u_flat = try g.reshape(u, &.{ sh.rows, sh.hc * sh.d });
        const exact_f32 = dt == .float32;
        const mid = try matmulExactW(&g, u_flat, mixer.mix_a_t, sh.rows, exact_f32);
        const acc_flat = try matmulExactW(&g, mid, mixer.mix_b_t, sh.rows, exact_f32);
        var acc = try g.reshape(acc_flat, &.{ sh.rows, sh.hc, sh.d });

        if (self.meta.delta_rms_match) {
            const rms_h = try rmsLastAxis(&g, h3);
            const rms_acc = try rmsLastAxis(&g, acc);
            acc = try g.mul(acc, try g.div(rms_h, rms_acc));
        }

        const scaled_h = try g.mul(mixer.one_plus_dkappa[p_slot], h3);
        const scaled_acc = try g.mul(mixer.gamma[p_slot], acc);
        const out3 = try g.add(scaled_h, scaled_acc);
        const out_f32 = try g.reshape(out3, &.{ sh.b, sh.l, sh.hc * sh.d });
        const out_bhc = if (dt == .float32) out_f32 else try g.astype(out_f32, dt);
        return g.escape(out_bhc);
    }

    pub fn applyLoopCd(
        self: *const LoopRuntime,
        s: mlx.mlx_stream,
        h_bhc: mlx.mlx_array,
        ref_bhc: mlx.mlx_array,
    ) !mlx.mlx_array {
        const dt = mlx.mlx_array_dtype(h_bhc);
        const sh = try validatePair(self, h_bhc, ref_bhc);
        if (self.cd_omega == 0.0) return retainArray(h_bhc);

        var g = ops.Graph.init(self.allocator, s);
        defer g.deinit();

        const s_dim: c_int = if (self.meta.loop_cd_rms_mode == .per_stream) sh.hc else 1;
        const w_dim: c_int = if (self.meta.loop_cd_rms_mode == .per_stream) sh.d else sh.hc * sh.d;

        const h3 = try g.reshape(if (dt == .float32) h_bhc else try g.astype(h_bhc, .float32), &.{ sh.rows, s_dim, w_dim });
        const r3 = try g.reshape(if (dt == .float32) ref_bhc else try g.astype(ref_bhc, .float32), &.{ sh.rows, s_dim, w_dim });

        const delta = try g.sub(h3, r3);
        const cand = try g.add(h3, try g.mulScalar(delta, self.cd_omega));
        const rms_h = try rmsLastAxis(&g, h3);
        const rms_cand = try rmsLastAxis(&g, cand);
        const out3 = try g.mul(cand, try g.div(rms_h, rms_cand));
        const out_f32 = try g.reshape(out3, &.{ sh.b, sh.l, sh.hc * sh.d });
        const out_bhc = if (dt == .float32) out_f32 else try g.astype(out_f32, dt);
        return g.escape(out_bhc);
    }
};

const StreamDims = struct {
    b: c_int,
    l: c_int,
    hc: c_int,
    d: c_int,
    rows: c_int,
};

fn validatePair(self: *const LoopRuntime, a: mlx.mlx_array, b: mlx.mlx_array) !StreamDims {
    const ash = mlx.getShape(a);
    const bsh = mlx.getShape(b);
    if (ash.len != 3 or !std.mem.eql(c_int, ash, bsh)) return error.TensorShape;
    if (ash[0] <= 0 or ash[1] <= 0 or ash[2] <= 0) return error.TensorShape;
    const hc: c_int = @intCast(self.meta.hc_count);
    const d: c_int = @intCast(self.meta.hidden_size);
    if (ash[2] != hc * d) return error.TensorShape;
    const dt = mlx.mlx_array_dtype(a);
    if (dt != .float32 and dt != .bfloat16 and dt != .float16) return error.TensorDtype;
    if (mlx.mlx_array_dtype(b) != dt) return error.TensorDtype;
    return .{ .b = ash[0], .l = ash[1], .hc = hc, .d = d, .rows = ash[0] * ash[1] };
}

fn rmsLastAxis(g: *ops.Graph, x: ops.Array) !ops.Array {
    var c = g.scope();
    defer c.deinit();
    const sq = try c.square(x);
    const m = try c.mean(sq, -1, true);
    return g.keep(try c.sqrt(try c.addScalar(m, eps)));
}

/// Splits `x` into TF32-exact hi + lo (`w` from BF16/F16 is already exact in TF32) so f32
/// matmuls stay full f32 precision when NAX TF32 is active at `rows > 1`.
fn matmulExactW(g: *ops.Graph, x: ops.Array, w_tf32_exact: ops.Array, rows: c_int, exact_f32: bool) !ops.Array {
    var c = g.scope();
    defer c.deinit();
    if (!exact_f32 or rows <= 1 or !device.tf32Matmul() or !mlx.streamOnGpuDevice(c.s)) {
        return g.keep(try c.matmul(x, w_tf32_exact));
    }
    const mask_bits: u32 = 0xFFFFE000;
    const mask = try c.fromSlice(u32, &.{mask_bits}, &.{});
    const xc = try c.contiguous(x);
    const bits = try c.call(mlx.mlx_view, .{ xc, mlx.mlx_dtype.uint32 });
    const kept = try c.call(mlx.mlx_bitwise_and, .{ bits, mask });
    const hi = try c.call(mlx.mlx_view, .{ kept, mlx.mlx_dtype.float32 });
    const lo = try c.sub(xc, hi);
    return g.keep(try c.add(try c.matmul(hi, w_tf32_exact), try c.matmul(lo, w_tf32_exact)));
}

fn freeArray(p: *mlx.mlx_array) void {
    if (p.ctx != null) _ = mlx.mlx_array_free(p.*);
    p.* = .{ .ctx = null };
}

fn freeArraySlice(a: std.mem.Allocator, slice: *[]mlx.mlx_array) void {
    for (slice.*) |*p| freeArray(p);
    if (slice.*.len > 0) a.free(slice.*);
    slice.* = &.{};
}

fn retainArray(src: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_set(&out, src));
    return out;
}

fn arrayBytes(arr: mlx.mlx_array) u64 {
    if (arr.ctx == null) return 0;
    return @as(u64, mlx.mlx_array_size(arr)) * @as(u64, mlx.mlx_array_itemsize(arr));
}

fn uploadF32(
    data: []const f32,
    shape: []const c_int,
    eval_list: *std.ArrayList(mlx.mlx_array),
    a: std.mem.Allocator,
) !mlx.mlx_array {
    const arr = mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .float32);
    if (arr.ctx == null) return error.MlxError;
    errdefer _ = mlx.mlx_array_free(arr);
    try eval_list.append(a, arr);
    return arr;
}

fn uploadOnePlusF32(
    s: mlx.mlx_stream,
    data: []const f32,
    shape: []const c_int,
    eval_list: *std.ArrayList(mlx.mlx_array),
    a: std.mem.Allocator,
) !mlx.mlx_array {
    const raw = mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .float32);
    if (raw.ctx == null) return error.MlxError;
    defer _ = mlx.mlx_array_free(raw);
    const one = mlx.mlx_array_new_float(1.0);
    if (one.ctx == null) return error.MlxError;
    defer _ = mlx.mlx_array_free(one);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_add(&out, raw, one, s));
    try eval_list.append(a, out);
    return out;
}

fn uploadWordsAsF32(
    s: mlx.mlx_stream,
    data: []const u16,
    shape: []const c_int,
    wdt: loop.WeightDtype,
    eval_list: *std.ArrayList(mlx.mlx_array),
    a: std.mem.Allocator,
) !mlx.mlx_array {
    const dt: mlx.mlx_dtype = switch (wdt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
    };
    const raw = mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), dt);
    if (raw.ctx == null) return error.MlxError;
    defer _ = mlx.mlx_array_free(raw);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, raw, .float32, s));
    try eval_list.append(a, out);
    return out;
}

// ── Tests ──

const testing = std.testing;

fn bf16FromF32(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

fn f32FromBf16(w: u16) f32 {
    return @bitCast(@as(u32, w) << 16);
}

fn f16FromF32(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn f32FromF16(w: u16) f32 {
    return @floatCast(@as(f16, @bitCast(w)));
}

fn fillPatternF32(buf: []f32, seed: u64, scale: f64) void {
    var s = seed +% 0x9E3779B97F4A7C15;
    for (buf) |*x| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u: i64 = @intCast((s >> 32) & 0xFFFF);
        const centered = (@as(f64, @floatFromInt(u)) / 32768.0) - 1.0;
        x.* = @floatCast(centered * scale);
    }
}

fn fillPatternWords(buf: []u16, seed: u64, scale: f64, wdt: loop.WeightDtype) void {
    var s = seed +% 0xBF58476D1CE4E5B9;
    for (buf) |*x| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u: i64 = @intCast((s >> 32) & 0xFFFF);
        const centered = (@as(f64, @floatFromInt(u)) / 32768.0) - 1.0;
        const f: f32 = @floatCast(centered * scale);
        x.* = switch (wdt) {
            .bfloat16 => bf16FromF32(f),
            .float16 => f16FromF32(f),
        };
    }
}

fn wordToF64(w: u16, wdt: loop.WeightDtype) f64 {
    return switch (wdt) {
        .bfloat16 => @floatCast(f32FromBf16(w)),
        .float16 => @floatCast(f32FromF16(w)),
    };
}

fn makeTestHost(
    a: std.mem.Allocator,
    hc: u32,
    d: u32,
    rank: u32,
    num_passes: u32,
    s_hat_mode: loop.SHatMode,
    delta_rms_match: bool,
    cd_rms_mode: loop.CdRmsMode,
    wdt: loop.WeightDtype,
) !loop.LoadedHost {
    const pass_slots: usize = num_passes - 1;
    const hc_d: usize = @as(usize, hc) * d;
    const two_hc_d: usize = 2 * hc_d;

    var host: loop.LoadedHost = .{
        .allocator = a,
        .meta = .{
            .num_passes = num_passes,
            .core_start = 12,
            .core_end = 28,
            .hc_count = hc,
            .hidden_size = d,
            .mixer_layers_len = 1,
            .mixer_source = .core_exit,
            .s_hat_mode = s_hat_mode,
            .loop_cd_omega = 0.15,
            .loop_cd_ref = .first,
            .loop_cd_rms_mode = cd_rms_mode,
            .delta_rms_match = delta_rms_match,
            .dtype = wdt,
            .tensor_count = 1,
        },
    };
    host.meta.mixer_layers_buf[0] = 15;
    errdefer host.deinit();

    host.entry.rank = rank;
    host.entry.norm_s = try a.alloc(f32, hc_d);
    fillPatternF32(host.entry.norm_s, 101, 0.25);
    host.entry.norm_a = try a.alloc(f32, hc_d);
    fillPatternF32(host.entry.norm_a, 102, 0.25);
    host.entry.entry_a_t = try a.alloc(u16, two_hc_d * rank);
    fillPatternWords(host.entry.entry_a_t, 103, 0.35, wdt);
    host.entry.entry_b_t = try a.alloc(u16, @as(usize, rank) * hc_d);
    fillPatternWords(host.entry.entry_b_t, 104, 0.35, wdt);

    if (pass_slots > 0) {
        host.entry.gs_tanh = try a.alloc([]f32, pass_slots);
        @memset(host.entry.gs_tanh, &.{});
        host.entry.gm = try a.alloc([]f32, pass_slots);
        @memset(host.entry.gm, &.{});
        for (0..pass_slots) |ps| {
            host.entry.gs_tanh[ps] = try a.alloc(f32, hc_d);
            fillPatternF32(host.entry.gs_tanh[ps], 110 + ps, 0.4);
            host.entry.gm[ps] = try a.alloc(f32, hc_d);
            fillPatternF32(host.entry.gm[ps], 120 + ps, 0.4);
        }
    }

    host.mixers = try a.alloc(loop.CrossMixer, 1);
    host.mixers[0] = .{ .layer_id = 15, .rank = rank };
    host.mixers[0].norm = try a.alloc(f32, hc_d);
    fillPatternF32(host.mixers[0].norm, 201, 0.25);
    host.mixers[0].mix_a_t = try a.alloc(u16, hc_d * rank);
    fillPatternWords(host.mixers[0].mix_a_t, 202, 0.35, wdt);
    host.mixers[0].mix_b_t = try a.alloc(u16, @as(usize, rank) * hc_d);
    fillPatternWords(host.mixers[0].mix_b_t, 203, 0.35, wdt);
    if (pass_slots > 0) {
        host.mixers[0].one_plus_dkappa = try a.alloc([]f32, pass_slots);
        @memset(host.mixers[0].one_plus_dkappa, &.{});
        host.mixers[0].gamma = try a.alloc([]f32, pass_slots);
        @memset(host.mixers[0].gamma, &.{});
        for (0..pass_slots) |ps| {
            host.mixers[0].one_plus_dkappa[ps] = try a.alloc(f32, hc_d);
            fillPatternF32(host.mixers[0].one_plus_dkappa[ps], 210 + ps, 0.3);
            for (host.mixers[0].one_plus_dkappa[ps]) |*v| v.* += 1.0;
            host.mixers[0].gamma[ps] = try a.alloc(f32, hc_d);
            fillPatternF32(host.mixers[0].gamma[ps], 220 + ps, 0.4);
        }
    }

    return host;
}

fn readAsF32(a: std.mem.Allocator, s: mlx.mlx_stream, arr: mlx.mlx_array) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    if (mlx.mlx_array_dtype(arr) == .float32) {
        try mlx.check(mlx.mlx_contiguous(&f, arr, false, s));
    } else {
        var c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c);
        try mlx.check(mlx.mlx_astype(&c, arr, .float32, s));
        try mlx.check(mlx.mlx_contiguous(&f, c, false, s));
    }
    try mlx.check(mlx.mlx_array_eval(f));
    const n = mlx.mlx_array_size(f);
    const p = mlx.mlx_array_data_float32(f) orelse return error.NoData;
    return a.dupe(f32, p[0..n]);
}

fn makeInputArray(
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    shape: []const c_int,
    f32_vals: []const f32,
    dt: mlx.mlx_dtype,
) !struct { arr: mlx.mlx_array, ref_f64: []f64 } {
    const n = f32_vals.len;
    const ref_f64 = try a.alloc(f64, n);
    errdefer a.free(ref_f64);

    if (dt == .float32) {
        for (f32_vals, ref_f64) |v, *r| r.* = @floatCast(v);
        const arr = mlx.mlx_array_new_data(f32_vals.ptr, shape.ptr, @intCast(shape.len), .float32);
        if (arr.ctx == null) return error.MlxError;
        errdefer _ = mlx.mlx_array_free(arr);
        try mlx.check(mlx.mlx_array_eval(arr));
        return .{ .arr = arr, .ref_f64 = ref_f64 };
    }

    const words = try a.alloc(u16, n);
    defer a.free(words);
    for (f32_vals, words, ref_f64) |v, *w, *r| {
        w.* = bf16FromF32(v);
        r.* = @floatCast(f32FromBf16(w.*));
    }
    const arr = mlx.mlx_array_new_data(words.ptr, shape.ptr, @intCast(shape.len), .bfloat16);
    if (arr.ctx == null) return error.MlxError;
    errdefer _ = mlx.mlx_array_free(arr);
    _ = s;
    try mlx.check(mlx.mlx_array_eval(arr));
    return .{ .arr = arr, .ref_f64 = ref_f64 };
}

fn checkParity(got: []const f32, want: []const f64, dt: mlx.mlx_dtype) !void {
    try testing.expectEqual(want.len, got.len);
    var max_abs: f64 = 0.0;
    var dot: f64 = 0.0;
    var n_got: f64 = 0.0;
    var n_want: f64 = 0.0;
    for (got, want) |gv, wv| {
        const gf: f64 = @floatCast(gv);
        try testing.expect(std.math.isFinite(gf));
        const diff = @abs(gf - wv);
        if (diff > max_abs) max_abs = diff;
        dot += gf * wv;
        n_got += gf * gf;
        n_want += wv * wv;
    }
    const cos = dot / (@sqrt(n_got) * @sqrt(n_want));
    if (dt == .float32) {
        try testing.expect(max_abs < 1e-4);
    } else {
        try testing.expect(cos > 0.9999);
    }
}

fn refWorkspaceEntry(
    a: std.mem.Allocator,
    host: *const loop.LoadedHost,
    anchor: []const f64,
    prev: []const f64,
    rows: usize,
    pass: usize,
) ![]f64 {
    const hc: usize = host.meta.hc_count;
    const d: usize = host.meta.hidden_size;
    const hc_d = hc * d;
    const rank: usize = host.entry.rank;
    const p_slot = host.meta.passSlot(pass);
    const out = try a.alloc(f64, rows * hc_d);
    errdefer a.free(out);

    const ns = try a.alloc(f64, hc_d);
    defer a.free(ns);
    const na = try a.alloc(f64, hc_d);
    defer a.free(na);
    const mid = try a.alloc(f64, rank);
    defer a.free(mid);
    const acc = try a.alloc(f64, hc_d);
    defer a.free(acc);
    const rms_a_buf = try a.alloc(f64, hc);
    defer a.free(rms_a_buf);
    const mixed = try a.alloc(f64, hc_d);
    defer a.free(mixed);

    for (0..rows) |row| {
        const base = row * hc_d;
        for (0..hc) |h| {
            var ss_s: f64 = 0.0;
            var ss_a: f64 = 0.0;
            for (0..d) |di| {
                const pv = prev[base + h * d + di];
                const av = anchor[base + h * d + di];
                ss_s += pv * pv;
                ss_a += av * av;
            }
            const rms_s = @sqrt(ss_s / @as(f64, @floatFromInt(d)) + 1e-6);
            const rms_a = @sqrt(ss_a / @as(f64, @floatFromInt(d)) + 1e-6);
            rms_a_buf[h] = rms_a;

            var ss_ns: f64 = 0.0;
            for (0..d) |di| {
                const idx = h * d + di;
                const nsv = (prev[base + idx] / rms_s) * (1.0 + @as(f64, @floatCast(host.entry.norm_s[idx])));
                const nav = (anchor[base + idx] / rms_a) * (1.0 + @as(f64, @floatCast(host.entry.norm_a[idx])));
                ns[idx] = nsv;
                na[idx] = nav;
                ss_ns += nsv * nsv;
            }
            const s_scale = switch (host.meta.s_hat_mode) {
                .mul_ref_rms => rms_a,
                .rms_match => rms_a / @sqrt(ss_ns / @as(f64, @floatFromInt(d)) + 1e-6),
            };
            for (0..d) |di| {
                const idx = h * d + di;
                const av = anchor[base + idx];
                const s_hat = ns[idx] * s_scale;
                const gs: f64 = @floatCast(host.entry.gs_tanh[p_slot][idx]);
                mixed[idx] = av + gs * (s_hat - av);
            }
        }

        for (0..rank) |r| {
            var sum: f64 = 0.0;
            for (0..hc_d) |k| {
                sum += ns[k] * wordToF64(host.entry.entry_a_t[k * rank + r], host.meta.dtype);
            }
            for (0..hc_d) |k| {
                sum += na[k] * wordToF64(host.entry.entry_a_t[(hc_d + k) * rank + r], host.meta.dtype);
            }
            mid[r] = sum;
        }
        for (0..hc_d) |k| {
            var sum: f64 = 0.0;
            for (0..rank) |r| {
                sum += mid[r] * wordToF64(host.entry.entry_b_t[r * hc_d + k], host.meta.dtype);
            }
            acc[k] = sum;
        }

        for (0..hc) |h| {
            var d_scale: f64 = 1.0;
            if (host.meta.delta_rms_match) {
                var ss_acc: f64 = 0.0;
                for (0..d) |di| {
                    const v = acc[h * d + di];
                    ss_acc += v * v;
                }
                const rms_acc = @sqrt(ss_acc / @as(f64, @floatFromInt(d)) + 1e-6);
                d_scale = rms_a_buf[h] / rms_acc;
            }
            for (0..d) |di| {
                const idx = h * d + di;
                const gm: f64 = @floatCast(host.entry.gm[p_slot][idx]);
                out[base + idx] = mixed[idx] + gm * (acc[idx] * d_scale);
            }
        }
    }
    return out;
}

fn refCrossPassMixer(
    a: std.mem.Allocator,
    host: *const loop.LoadedHost,
    h_in: []const f64,
    m_src: []const f64,
    rows: usize,
    lid: usize,
    pass: usize,
) ![]f64 {
    const mixer = host.mixerFor(@intCast(lid)) orelse return a.dupe(f64, h_in);
    const hc: usize = host.meta.hc_count;
    const d: usize = host.meta.hidden_size;
    const hc_d = hc * d;
    const rank: usize = mixer.rank;
    const p_slot = host.meta.passSlot(pass);
    const out = try a.alloc(f64, rows * hc_d);
    errdefer a.free(out);

    const u = try a.alloc(f64, hc_d);
    defer a.free(u);
    const mid = try a.alloc(f64, rank);
    defer a.free(mid);
    const acc = try a.alloc(f64, hc_d);
    defer a.free(acc);

    for (0..rows) |row| {
        const base = row * hc_d;
        for (0..hc) |h| {
            var ss_m: f64 = 0.0;
            for (0..d) |di| {
                const mv = m_src[base + h * d + di];
                ss_m += mv * mv;
            }
            const rms_m = @sqrt(ss_m / @as(f64, @floatFromInt(d)) + 1e-6);
            for (0..d) |di| {
                const idx = h * d + di;
                u[idx] = (m_src[base + idx] / rms_m) * (1.0 + @as(f64, @floatCast(mixer.norm[idx])));
            }
        }
        for (0..rank) |r| {
            var sum: f64 = 0.0;
            for (0..hc_d) |k| {
                sum += u[k] * wordToF64(mixer.mix_a_t[k * rank + r], host.meta.dtype);
            }
            mid[r] = sum;
        }
        for (0..hc_d) |k| {
            var sum: f64 = 0.0;
            for (0..rank) |r| {
                sum += mid[r] * wordToF64(mixer.mix_b_t[r * hc_d + k], host.meta.dtype);
            }
            acc[k] = sum;
        }
        for (0..hc) |h| {
            var d_scale: f64 = 1.0;
            if (host.meta.delta_rms_match) {
                var ss_h: f64 = 0.0;
                var ss_acc: f64 = 0.0;
                for (0..d) |di| {
                    const hv = h_in[base + h * d + di];
                    const av = acc[h * d + di];
                    ss_h += hv * hv;
                    ss_acc += av * av;
                }
                const rms_h = @sqrt(ss_h / @as(f64, @floatFromInt(d)) + 1e-6);
                const rms_acc = @sqrt(ss_acc / @as(f64, @floatFromInt(d)) + 1e-6);
                d_scale = rms_h / rms_acc;
            }
            for (0..d) |di| {
                const idx = h * d + di;
                const dk: f64 = @floatCast(mixer.one_plus_dkappa[p_slot][idx]);
                const gm: f64 = @floatCast(mixer.gamma[p_slot][idx]);
                out[base + idx] = dk * h_in[base + idx] + gm * (acc[idx] * d_scale);
            }
        }
    }
    return out;
}

fn refLoopCd(
    a: std.mem.Allocator,
    h_in: []const f64,
    ref_in: []const f64,
    rows: usize,
    hc: usize,
    d: usize,
    omega: f32,
    mode: loop.CdRmsMode,
) ![]f64 {
    const hc_d = hc * d;
    const out = try a.alloc(f64, rows * hc_d);
    errdefer a.free(out);
    if (omega == 0.0) {
        @memcpy(out, h_in);
        return out;
    }
    const w_f: f64 = @floatCast(omega);
    const groups: usize = if (mode == .per_stream) hc else 1;
    const width: usize = if (mode == .per_stream) d else hc_d;
    const cand = try a.alloc(f64, width);
    defer a.free(cand);

    for (0..rows) |row| {
        for (0..groups) |g_idx| {
            const off = row * hc_d + g_idx * width;
            var ss_h: f64 = 0.0;
            var ss_c: f64 = 0.0;
            for (0..width) |i| {
                const hv = h_in[off + i];
                const rv = ref_in[off + i];
                const cv = hv + w_f * (hv - rv);
                cand[i] = cv;
                ss_h += hv * hv;
                ss_c += cv * cv;
            }
            const rms_h = @sqrt(ss_h / @as(f64, @floatFromInt(width)) + 1e-6);
            const rms_c = @sqrt(ss_c / @as(f64, @floatFromInt(width)) + 1e-6);
            const ratio = rms_h / rms_c;
            for (0..width) |i| {
                out[off + i] = cand[i] * ratio;
            }
        }
    }
    return out;
}

test "qwen4 loop ops: workspace entry v3 and v4 delta_rms_match match f64 reference" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);

    const hc: u32 = 4;
    const d: u32 = 8;

    for ([_][2]c_int{ .{ 1, 1 }, .{ 2, 3 } }) |bl| {
        const b = bl[0];
        const l = bl[1];
        const rows: usize = @intCast(b * l);
        const shape = [_]c_int{ b, l, @intCast(hc * d) };

        const anchor_raw = try a.alloc(f32, rows * hc * d);
        defer a.free(anchor_raw);
        fillPatternF32(anchor_raw, 11, 2.5);
        const prev_raw = try a.alloc(f32, rows * hc * d);
        defer a.free(prev_raw);
        fillPatternF32(prev_raw, 22, 3.0);

        for ([_]bool{ false, true }) |drm| {
            for ([_]loop.SHatMode{ .rms_match, .mul_ref_rms }) |s_mode| {
                for ([_]loop.WeightDtype{ .bfloat16, .float16 }) |wdt| {
                    var host = try makeTestHost(a, hc, d, 4, 3, s_mode, drm, .per_stream, wdt);
                    defer host.deinit();

                    var rt = try LoopRuntime.loadFromHost(s, &host, 3, 0.15, .first);
                    defer rt.deinit();
                    try testing.expect(rt.isActive());
                    try testing.expect(rt.residentBytes() > 0);

                    for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dt| {
                        const anc = try makeInputArray(a, s, &shape, anchor_raw, dt);
                        defer _ = mlx.mlx_array_free(anc.arr);
                        defer a.free(anc.ref_f64);
                        const prv = try makeInputArray(a, s, &shape, prev_raw, dt);
                        defer _ = mlx.mlx_array_free(prv.arr);
                        defer a.free(prv.ref_f64);

                        for ([_]usize{ 1, 2 }) |pass| {
                            const out = try rt.applyWorkspaceEntry(s, anc.arr, prv.arr, pass);
                            defer _ = mlx.mlx_array_free(out);

                            try testing.expectEqual(dt, mlx.mlx_array_dtype(out));
                            try testing.expectEqualSlices(c_int, &shape, mlx.getShape(out));

                            const got = try readAsF32(a, s, out);
                            defer a.free(got);
                            const want = try refWorkspaceEntry(a, &host, anc.ref_f64, prv.ref_f64, rows, pass);
                            defer a.free(want);
                            try checkParity(got, want, dt);
                        }
                    }
                }
            }
        }
    }
}

test "qwen4 loop ops: cross pass mixer v3 and v4 delta_rms_match match f64 reference" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);

    const hc: u32 = 4;
    const d: u32 = 8;

    for ([_][2]c_int{ .{ 1, 1 }, .{ 2, 3 } }) |bl| {
        const b = bl[0];
        const l = bl[1];
        const rows: usize = @intCast(b * l);
        const shape = [_]c_int{ b, l, @intCast(hc * d) };

        const h_raw = try a.alloc(f32, rows * hc * d);
        defer a.free(h_raw);
        fillPatternF32(h_raw, 33, 2.0);
        const m_raw = try a.alloc(f32, rows * hc * d);
        defer a.free(m_raw);
        fillPatternF32(m_raw, 44, 3.5);

        for ([_]bool{ false, true }) |drm| {
            var host = try makeTestHost(a, hc, d, 4, 3, .rms_match, drm, .per_stream, .bfloat16);
            defer host.deinit();

            var rt = try LoopRuntime.loadFromHost(s, &host, 3, 0.15, .first);
            defer rt.deinit();

            for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dt| {
                const h_in = try makeInputArray(a, s, &shape, h_raw, dt);
                defer _ = mlx.mlx_array_free(h_in.arr);
                defer a.free(h_in.ref_f64);
                const m_in = try makeInputArray(a, s, &shape, m_raw, dt);
                defer _ = mlx.mlx_array_free(m_in.arr);
                defer a.free(m_in.ref_f64);

                for ([_]usize{ 1, 2 }) |pass| {
                    const out = try rt.applyCrossPassMixer(s, h_in.arr, m_in.arr, 15, pass);
                    defer _ = mlx.mlx_array_free(out);
                    try testing.expectEqual(dt, mlx.mlx_array_dtype(out));
                    try testing.expectEqualSlices(c_int, &shape, mlx.getShape(out));

                    const got = try readAsF32(a, s, out);
                    defer a.free(got);
                    const want = try refCrossPassMixer(a, &host, h_in.ref_f64, m_in.ref_f64, rows, 15, pass);
                    defer a.free(want);
                    try checkParity(got, want, dt);
                }

                // Non-mixer layer passes through unchanged.
                const passthrough = try rt.applyCrossPassMixer(s, h_in.arr, m_in.arr, 14, 1);
                defer _ = mlx.mlx_array_free(passthrough);
                const got_pt = try readAsF32(a, s, passthrough);
                defer a.free(got_pt);
                const h_f32 = try readAsF32(a, s, h_in.arr);
                defer a.free(h_f32);
                try testing.expectEqualSlices(f32, h_f32, got_pt);
            }
        }
    }
}

test "qwen4 loop ops: loopcd per_stream and global match f64 reference" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);

    const b: c_int = 2;
    const l: c_int = 3;
    const hc: u32 = 4;
    const d: u32 = 8;
    const rows: usize = @intCast(b * l);
    const shape = [_]c_int{ b, l, @intCast(hc * d) };

    const h_raw = try a.alloc(f32, rows * hc * d);
    defer a.free(h_raw);
    fillPatternF32(h_raw, 55, 2.5);
    const ref_raw = try a.alloc(f32, rows * hc * d);
    defer a.free(ref_raw);
    fillPatternF32(ref_raw, 66, 2.5);

    for ([_]loop.CdRmsMode{ .per_stream, .global }) |mode| {
        for ([_]f32{ 0.15, 0.0 }) |omega| {
            var host = try makeTestHost(a, hc, d, 4, 3, .rms_match, true, mode, .bfloat16);
            defer host.deinit();

            var rt = try LoopRuntime.loadFromHost(s, &host, 3, omega, .first);
            defer rt.deinit();

            for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dt| {
                const h_in = try makeInputArray(a, s, &shape, h_raw, dt);
                defer _ = mlx.mlx_array_free(h_in.arr);
                defer a.free(h_in.ref_f64);
                const r_in = try makeInputArray(a, s, &shape, ref_raw, dt);
                defer _ = mlx.mlx_array_free(r_in.arr);
                defer a.free(r_in.ref_f64);

                const out = try rt.applyLoopCd(s, h_in.arr, r_in.arr);
                defer _ = mlx.mlx_array_free(out);
                try testing.expectEqual(dt, mlx.mlx_array_dtype(out));
                try testing.expectEqualSlices(c_int, &shape, mlx.getShape(out));

                const got = try readAsF32(a, s, out);
                defer a.free(got);
                if (omega == 0.0) {
                    const h_f32 = try readAsF32(a, s, h_in.arr);
                    defer a.free(h_f32);
                    try testing.expectEqualSlices(f32, h_f32, got);
                } else {
                    const want = try refLoopCd(a, h_in.ref_f64, r_in.ref_f64, rows, hc, d, omega, mode);
                    defer a.free(want);
                    try checkParity(got, want, dt);
                }
            }
        }
    }
}

test "qwen4 loop ops: runtime lifecycle isActive residentBytes and zero leaks" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);

    const live_before = ops.liveForTest();
    {
        var host1 = try makeTestHost(a, 4, 8, 4, 1, .rms_match, false, .global, .bfloat16);
        defer host1.deinit();
        var rt1 = try LoopRuntime.loadFromHost(s, &host1, 1, 0.0, .prev);
        defer rt1.deinit();
        try testing.expect(!rt1.isActive());
        try testing.expect(rt1.residentBytes() > 0);
    }
    {
        var host3 = try makeTestHost(a, 4, 8, 4, 3, .rms_match, true, .per_stream, .bfloat16);
        defer host3.deinit();

        try testing.checkAllAllocationFailures(a, struct {
            fn run(alloc: std.mem.Allocator, st: mlx.mlx_stream, src: *const loop.LoadedHost) !void {
                var h = src.*;
                h.allocator = alloc;
                var rt = try LoopRuntime.loadFromHost(st, &h, 3, 0.15, .first);
                defer rt.deinit();
                try testing.expect(rt.isActive());
                try testing.expect(rt.residentBytes() > 0);
            }
        }.run, .{ s, &host3 });

        var rt1 = try LoopRuntime.loadFromHost(s, &host3, 1, 0.15, .first);
        defer rt1.deinit();
        try testing.expect(!rt1.isActive());

        var rt2 = try LoopRuntime.loadFromHost(s, &host3, 2, 0.15, .first);
        defer rt2.deinit();
        try testing.expect(rt2.isActive());
        try testing.expect(rt2.residentBytes() > 0);

        const shape = [_]c_int{ 1, 2, 4 * 8 };
        var raw: [1 * 2 * 4 * 8]f32 = undefined;
        fillPatternF32(&raw, 77, 1.5);
        const x = try makeInputArray(a, s, &shape, &raw, .float32);
        defer _ = mlx.mlx_array_free(x.arr);
        defer a.free(x.ref_f64);

        const e_out = try rt2.applyWorkspaceEntry(s, x.arr, x.arr, 1);
        _ = mlx.mlx_array_free(e_out);
        const m_out = try rt2.applyCrossPassMixer(s, x.arr, x.arr, 15, 1);
        _ = mlx.mlx_array_free(m_out);
        const cd_out = try rt2.applyLoopCd(s, x.arr, x.arr);
        _ = mlx.mlx_array_free(cd_out);
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}
