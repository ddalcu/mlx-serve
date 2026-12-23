//! Wide Residual streams for Mistral 5 / NemoChonk (`num_residual_streams = 3`):
//! - Readout: `w_r = sigmoid(read_logit.f32)`; `RMSNorm(sum_s(w_r[s] * R[:,:,s,:]).to(norm.dtype), norm, eps)`
//! - Write: `w_w = 2 * sigmoid(write_logit.f32)`, `r = 1 - max_forget * sigmoid(-retention_logit.f32)`;
//!   `R_new = (R.f32 * r + u.f32 * w_w).to(R.dtype)`

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const kernels = @import("kernels.zig");

const Array = mlx.mlx_array;

/// Pre-computed FP32 readout weights `[1, 1, S, 1]`.
pub const Readout = struct {
    /// `sigmoid(read_logit.float())`, shape `[1, 1, S, 1]`, f32.
    w_r: Array = .{},

    pub fn fromLogit(logit: Array, num_streams: u32, s: mlx.mlx_stream) !Readout {
        var sc = Scope.init(std.heap.c_allocator, s);
        defer sc.deinit();
        const f = try sc.astype(logit, .float32);
        const sig = try sc.sigmoid(f);
        const shaped = try sc.reshape(sig, &.{ 1, 1, @intCast(num_streams), 1 });
        try mlx.check(mlx.mlx_array_eval(shaped));
        return .{ .w_r = sc.out(shaped) };
    }

    /// mlx-lm's layout stores `sigmoid(read_logit)` itself (`read_weight`, `head_read_weight`).
    pub fn fromWeight(w: Array, num_streams: u32, s: mlx.mlx_stream) !Readout {
        var sc = Scope.init(std.heap.c_allocator, s);
        defer sc.deinit();
        const shaped = try sc.reshape(try sc.astype(w, .float32), &.{ 1, 1, @intCast(num_streams), 1 });
        try mlx.check(mlx.mlx_array_eval(shaped));
        return .{ .w_r = sc.out(shaped) };
    }

    pub fn deinit(self: *Readout) void {
        if (self.w_r.ctx != null) _ = mlx.mlx_array_free(self.w_r);
        self.w_r = .{};
    }
};

/// Pre-computed FP32 read/write/retention factors `[1, 1, S, 1]`.
pub const Connection = struct {
    readout: Readout = .{},
    /// `2 * sigmoid(write_logit.float())`, shape `[1, 1, S, 1]`, f32.
    w_w: Array = .{},
    /// `1 - max_forget * sigmoid(-retention_logit.float())`, shape `[1, 1, S, 1]`, f32.
    ret: Array = .{},

    pub fn fromLogits(read_logit: Array, write_logit: Array, retention_logit: Array, num_streams: u32, max_forget: f32, s: mlx.mlx_stream) !Connection {
        var ro = try Readout.fromLogit(read_logit, num_streams, s);
        errdefer ro.deinit();

        var sc = Scope.init(std.heap.c_allocator, s);
        defer sc.deinit();
        const ns: c_int = @intCast(num_streams);

        const wf = try sc.astype(write_logit, .float32);
        const ww = try sc.reshape(try sc.mulS(try sc.sigmoid(wf), 2.0), &.{ 1, 1, ns, 1 });

        const rf = try sc.astype(retention_logit, .float32);
        const neg_rf = try sc.neg(rf);
        const forget = try sc.mulS(try sc.sigmoid(neg_rf), max_forget);
        const one = try sc.scalar(1.0);
        const ret = try sc.reshape(try sc.sub(one, forget), &.{ 1, 1, ns, 1 });

        const pair = mlx.mlx_vector_array_new_data(&[_]Array{ ww, ret }, 2);
        defer _ = mlx.mlx_vector_array_free(pair);
        try mlx.check(mlx.mlx_eval(pair));
        return .{ .readout = ro, .w_w = sc.out(ww), .ret = sc.out(ret) };
    }

    /// mlx-lm's layout: the three factors above already resolved (`read_weight`, `write_weight`, `retain_weight`).
    pub fn fromWeights(read: Array, write_w: Array, retain: Array, num_streams: u32, s: mlx.mlx_stream) !Connection {
        var ro = try Readout.fromWeight(read, num_streams, s);
        errdefer ro.deinit();
        var w_w = try Readout.fromWeight(write_w, num_streams, s);
        errdefer w_w.deinit();
        const ret = try Readout.fromWeight(retain, num_streams, s);
        return .{ .readout = ro, .w_w = w_w.w_r, .ret = ret.w_r };
    }

    pub fn deinit(self: *Connection) void {
        self.readout.deinit();
        if (self.w_w.ctx != null) _ = mlx.mlx_array_free(self.w_w);
        if (self.ret.ctx != null) _ = mlx.mlx_array_free(self.ret);
        self.w_w = .{};
        self.ret = .{};
    }
};

/// Initialize `[B, T, S, H]` residual streams from `[B, T, H]` embeddings.
pub fn initStreams(sc: *Scope, emb: Array, num_streams: u32, residual_in_fp32: bool) !Array {
    const sh = mlx.getShape(emb);
    const base = if (residual_in_fp32 and mlx.mlx_array_dtype(emb) != .float32)
        try sc.astype(emb, .float32)
    else
        emb;
    var exp = mlx.mlx_array_new();
    const e4 = try sc.res(mlx.mlx_expand_dims(&exp, base, 2, sc.s), &exp);
    var out = mlx.mlx_array_new();
    return sc.res(mlx.mlx_broadcast_to(&out, e4, &[_]c_int{ sh[0], sh[1], @intCast(num_streams), sh[2] }, 4, sc.s), &out);
}

/// Read weighted sum across streams in FP32 and cast to `out_dt` (no RMSNorm).
pub fn readMix(sc: *Scope, r_streams: Array, ro: *const Readout, out_dt: mlx.mlx_dtype) !Array {
    const r_f32 = if (mlx.mlx_array_dtype(r_streams) == .float32) r_streams else try sc.astype(r_streams, .float32);
    const weighted = try sc.mul(r_f32, ro.w_r);
    var summed = mlx.mlx_array_new();
    const mix = try sc.res(mlx.mlx_sum_axis(&summed, weighted, 2, false, sc.s), &summed);
    return if (mlx.mlx_array_dtype(mix) == out_dt) mix else sc.astype(mix, out_dt);
}

/// Read weighted sum across streams in FP32, cast to `norm_w`'s dtype, and apply RMSNorm.
pub fn readNormed(sc: *Scope, r_streams: Array, ro: *const Readout, norm_w: Array, eps: f32) !Array {
    return kernels.wideReadRms(sc, r_streams, ro.w_r, norm_w, eps);
}

/// Write sublayer update `u` `[B, T, H]` into `r_streams` `[B, T, S, H]`, preserving `r_streams`'s dtype.
pub fn write(sc: *Scope, r_streams: Array, u: Array, conn: *const Connection) !Array {
    return kernels.wideWrite(sc, r_streams, u, conn.ret, conn.w_w);
}
