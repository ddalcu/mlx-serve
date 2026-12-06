//! The test process's setup, the same in every test root: `build/test_runner.zig` calls each root's
//! `msv_test_process_init`, which calls `init` before the first test.

const env = @import("env.zig");
const mlx = @import("mlx/ffi.zig");

/// Sets the accounts lever, caps MLX's buffer pool and latches MLX's errors as the server's `main` does. Without the
/// latch, mlx-c's default handler prints a failed op to stdout (the runner's protocol channel, so the message is lost)
/// and exits with 255, ending every test after it unnamed.
pub fn init() void {
    // MLX v0.33 routes a large affine qmm to an int8 MMA path; the kernel contract's `replaced` baselines
    // are byte-equal to the fp NAX qmm, so pin MLX to the fp path for the whole test process.
    env.set(.MLX_ENABLE_INT8_QMM, "0");
    // The suites run main's admission unless a run asks for memv4.
    if (env.get(.MLX_SERVE_MEMV4) == null) env.set(.MLX_SERVE_MEMV4, "0");
    @import("mlx/accounts.zig").applyLever();
    @import("mlx/state.zig").applyMlxCacheLimit();
    mlx.installErrorHandler();
}

// ── tests ──

const testing = @import("std").testing;

test "the test process latches MLX errors: a failed op returns its error, and the latch names it" {
    // No handler is installed here: `init` installs it before the first test.
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const two = [_]f32{ 1, 2 };
    const three = [_]f32{ 1, 2, 3 };
    const a = mlx.mlx_array_new_data(&two, &[_]c_int{2}, 1, .float32);
    defer _ = mlx.mlx_array_free(a);
    const b = mlx.mlx_array_new_data(&three, &[_]c_int{3}, 1, .float32);
    defer _ = mlx.mlx_array_free(b);
    var sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum);
    try testing.expect(mlx.mlx_add(&sum, a, b, s) != 0);
    var buf: [512]u8 = undefined;
    const msg = mlx.takeError(&buf) orelse return error.MlxErrorNotLatched;
    try testing.expect(msg.len > 0);
}
