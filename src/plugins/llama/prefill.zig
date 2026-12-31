//! One cached attention pass, then two independent halves through o_proj and the MLP.
//! Keep the sums separate until the residual so A's MLP can run under B's attention sum.
const abi = @import("../../abi/plugin.zig");
const bases = @import("../../sdk/bases/bases.zig");
const log = @import("../../sdk/util/log.zig");
const mlx = @import("../../mlx/ffi.zig");
const b = bases.blocks;
const Array = mlx.mlx_array;
const Layer = @import("plugin.zig").Dense.Layer;

pub fn overlap(l: *const Layer, c: *bases.Ctx, h: Array, normed: Array) !?bases.block.End {
    if (c.mode != .prefill or c.tp.world_size != 2 or !l.mixer.tp_sharded or !l.mlp.tp_sharded) return null;
    // Keep both halves at prompt matmul widths, even on an odd final chunk.
    if (c.rows < bases.run.head_tail_rows * 2 or c.slots != 1 or c.caches.len != 1) return null;
    const d = if (c.tp.ops) |*ops| ops else return null;
    if (d.prefill_halves == null) return null;

    var p: Pair = .{ .l = l, .c = c, .h = h, .flat = try b.attention.Attention.beforeOutput(&l.mixer, c, normed) };
    p.attn = try p.sums(d);
    const mlp = try p.sums(d);
    var parts: [2]Array = undefined;
    for (&parts, p.mid, mlp) |*part, mid, delta| part.* = try c.g.add(mid, delta);
    if (c.layer == 0) log.info("[dist] llama prefill overlap engaged (rank={d} rows={d})\n", .{ d.rank, c.rows });
    return .{ .h = try c.g.concat(&parts, 1) };
}

const Pair = struct {
    l: *const Layer,
    c: *bases.Ctx,
    h: Array,
    flat: Array,
    attn: ?[2]Array = null,
    mid: [2]Array = undefined,

    fn sums(p: *Pair, d: *const abi.DistOps) ![2]Array {
        const g = p.c.g;
        var out: [2]abi.Array = @splat(.{});
        const v = d.prefill_halves.?(d, .{ .ctx = g.s.ctx }, @intCast(p.c.rows), p, &produce, &out);
        if (!v.isOk()) return error.DistCollectiveFailed;
        const a = g.adopt(.{ .ctx = out[0].ctx }) catch |e| {
            _ = mlx.mlx_array_free(.{ .ctx = out[1].ctx });
            return e;
        };
        return .{ a, try g.adopt(.{ .ctx = out[1].ctx }) };
    }

    fn produce(ctx: *anyopaque, lo: u32, hi: u32, out: *abi.Array) callconv(.c) abi.Verdict {
        const p: *Pair = @ptrCast(@alignCast(ctx));
        const y = p.partial(@intCast(lo), @intCast(hi)) catch |e| return .{ .code = .failed, .why = .of(@errorName(e)) };
        out.ctx = y.ctx;
        return .ok;
    }

    fn partial(p: *Pair, lo: c_int, hi: c_int) !Array {
        const g = p.c.g;
        const attn = p.attn orelse return p.l.mixer.o.forward(g, try g.sliceAxis(p.flat, 1, lo, hi));
        const i = @intFromBool(lo != 0);
        var c = p.c.*;
        c.rows = hi - lo;
        const mid = try b.seam.ResidualTail.mid(&c, try g.sliceAxis(p.h, 1, lo, hi), attn[i], .{}, b.norm.RmsNorm, &p.l.post_norm);
        p.mid[i] = mid.h;
        return b.mlp.SwiGlu.partial(&p.l.mlp, &c, mid.normed);
    }
};
