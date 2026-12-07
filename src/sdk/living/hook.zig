//! Per-forward Living Weights hook carried on `abi.Forward` → `run.Run` → `block.Ctx`.
//! Never process-global: concurrent requests on other models or slots never observe another forward's hook.

const ops = @import("../../mlx/ops.zig");

pub const Array = ops.Array;
pub const Graph = ops.Graph;

pub const Hook = struct {
    /// When true, blocks bypass custom Metal kernels that lack MLX VJP rules and run their
    /// pure-MLX op chains so `mlx_value_and_grad` differentiates cleanly on the GPU.
    grad_mode: bool = false,
    /// When non-null, `Decoder.forward` keeps each layer's post-attention-layernorm MLP input
    /// (`mid.normed`) into `capture_mlp_in[layer]` (owned by the forward's graph).
    capture_mlp_in: ?[]Array = null,
    /// Set by `Decoder.forward` before each layer's MLP so `sharedDown` knows which layer is running.
    current_layer: u32 = 0,
    /// When non-null, called in `Moe.sharedDown` with the layer index, MLP input (`mid.normed`),
    /// and shared-expert output. Returns the updated output (e.g. `out + act(u · x) * v`).
    inject_ctx: ?*anyopaque = null,
    inject_fn: ?*const fn (ctx: *anyopaque, g: *Graph, layer: u32, mlp_in: Array, h: Array) anyerror!Array = null,
};

pub inline fn isGradMode(h: ?*const Hook) bool {
    return if (h) |ptr| ptr.grad_mode else false;
}
