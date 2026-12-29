//! CUDA embedding kernels on compute capability 12.x.
const mlx = @import("../../mlx/ffi.zig");
const cuda = @import("cuda_launch.zig");

// The inference thread uses the same default device for every layer.
var cached: ?bool = null;

pub fn enabled(s: mlx.mlx_stream) bool {
    if (!cuda.enabled(s)) return false;
    if (cached == null) cached = mlx.cudaComputeCapability(.major) == 12;
    return cached.?;
}
