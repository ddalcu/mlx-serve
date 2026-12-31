//! Tensor ranks share the residual stream. Each mixer and FFN contributes one F32 sum.
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const Scope = @import("../../mlx/scope.zig").Scope;
const Array = mlx.mlx_array;
pub const Rank = @import("../../sdk/bases/tp.zig").Tp;

pub fn fromLoadCtx(ctx: *const abi.LoadCtx) !Rank {
    const rank = try Rank.fromLoadCtx(ctx);
    if (ctx.distOps() != null and !rank.active()) return error.DistBadWorldSize;
    if (ctx.tp_size > 1 and ctx.distOps() == null) return error.DistMissingCollectives;
    if (ctx.tp_size != 0 and (ctx.tp_size != rank.world_size or ctx.tp_rank != rank.rank))
        return error.DistRankMismatch;
    return rank;
}

/// Count tokens before routing expands each row into top-k expert picks.
pub fn f32Parts(rank: Rank, x: Array) bool {
    if (!rank.active()) return false;
    const sh = mlx.getShape(x);
    return sh[0] * sh[1] <= 16;
}

pub fn sum(rank: Rank, sc: *Scope, x: Array, restore: ?Array) !Array {
    const ops = rank.ops orelse return x;
    const dtype = mlx.mlx_array_dtype(x);
    const partial = if (dtype == .float32) x else try sc.astype(x, .float32);
    var out: abi.Array = .{};
    const v = ops.all_sum(ops.ctx, .{ .ctx = partial.ctx }, &out);
    if (!v.isOk() or out.ctx == null) return error.DistCollectiveFailed;
    const total = try sc.keep(.{ .ctx = out.ctx });
    const out_dt = if (restore) |act| mlx.mlx_array_dtype(act) else dtype;
    return if (out_dt == .float32) total else sc.astype(total, out_dt);
}

pub fn gather(rank: Rank, sc: *Scope, logits: Array) !Array {
    const ops = rank.ops orelse return logits;
    // The wire joins rank-major buffers. Restore vocabulary order within each row.
    const flat = try sc.reshape(logits, &.{-1});
    var out: abi.Array = .{};
    const v = ops.all_gather(ops.ctx, .{ .ctx = flat.ctx }, &out);
    if (!v.isOk() or out.ctx == null) return error.DistCollectiveFailed;
    const rows = mlx.getShape(logits)[0];
    const parts = try sc.reshape(try sc.keep(.{ .ctx = out.ctx }), &.{ @intCast(rank.world_size), rows, -1 });
    return sc.reshape(try sc.transpose(parts, &.{ 1, 0, 2 }), &.{ rows, -1 });
}
