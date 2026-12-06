//! Cross-unit hook for Living Weights (shared across host, engine, and plugin bases via `Shared`).
//! Zero overhead when inactive: `current()` returns null.

const std = @import("std");
const ops = @import("../../mlx/ops.zig");
const shared_util = @import("../util/shared.zig");

pub const Array = ops.Array;
pub const Graph = ops.Graph;

pub const Hook = struct {
    /// When true, blocks bypass custom Metal kernels that lack MLX VJP rules and run their
    /// pure-MLX op chains so `mlx_value_and_grad` differentiates cleanly on the GPU.
    grad_mode: bool = false,
    /// When non-null, `Decoder.forward` keeps each layer's post-attention-layernorm MLP input
    /// (`mid.normed`) into `capture_mlp_in[layer]` (owned by the forward's graph).
    capture_mlp_in: ?[]Array = null,
    /// When non-null, called in `Decoder.forward` right after `Seam.end` with the layer index,
    /// Set by `Decoder.forward` before each layer's MLP so `sharedDown` knows which layer is running.
    current_layer: u32 = 0,
    /// the layer's MLP input (`mid.normed`), and the layer's output residual (`end.h`).
    /// Returns the updated residual (e.g. `h + gate_scale * act(u · mlp_in) * v`).
    inject_ctx: ?*anyopaque = null,
    inject_fn: ?*const fn (ctx: *anyopaque, g: *Graph, layer: u32, mlp_in: Array, h: Array) anyerror!Array = null,
};

pub const Slot = struct { hook: ?*Hook = null };
pub const active_shared = shared_util.Shared(Slot, "slide_hook", .{}, @This());

pub inline fn current() ?*Hook {
    return active_shared.get().hook;
}

pub inline fn gradMode() bool {
    const h = current() orelse return false;
    return h.grad_mode;
}

pub fn set(h: ?*Hook) ?*Hook {
    const slot = active_shared.get();
    const prev = slot.hook;
    slot.hook = h;
    return prev;
}
