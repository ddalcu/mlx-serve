//! Stable counting sort of routed prompt slots and the gate/up and down tiles of the same expert runs.
const dz = @import("../deepseek_v41.zig");
const mlx = @import("../../../mlx/ffi.zig");
const source = @import("../../../mlx/kernels.zig").source;
const nax = @import("../../../sdk/blocks/moe/gather_qmm_nax.zig");

const A = mlx.mlx_array;
const Kernel = mlx.mlx_fast_metal_kernel;
const block = 256;
pub const max_experts = 2048;
pub const scatter_header = "#define kernel kernel, max_total_threads_per_threadgroup(256)\n";
pub const scatter_source = source("plugins/deepseek_v41/kernels/moe_csort.metal");
pub const inputs = [_][*:0]const u8{ "ids", "weights", "counts" };
pub const outputs = [_][*:0]const u8{ "rows", "sorted", "weight_words", "inverse", "gate_tiles", "gate_count", "down_tiles", "down_count" };

pub const Sorted = struct {
    x3: A,
    rows: A,
    sidx: A,
    w_sorted: A,
    inv: A,
    k: usize,
    gate_tiles: ?nax.Tiles = null,
    down_tiles: ?nax.Tiles = null,
};

pub const Widths = struct {
    gate: c_int,
    down: c_int,

    pub fn forBanks(n: c_int, experts: c_int, hidden: c_int, inter: c_int, paired: bool) Widths {
        return .{
            .gate = nax.plan(n, experts, hidden, inter, paired).bm,
            .down = nax.plan(n, experts, inter, hidden, false).bm,
        };
    }
};

var hist_kernel: ?Kernel = null;
var scatter_kernel: ?Kernel = null;

fn apply(sc: *dz.Scope, kern: Kernel, ins: []const A, groups: c_int, sizes: []const c_int, tmpl: []const dz.Tmpl, outs: []A) !void {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, groups * block, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, block, 1, 1));
    for (sizes) |size| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{size}, 1, .uint32));
    for (tmpl) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t.name, t.v));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    if (mlx.mlx_vector_array_size(ov) != outs.len) return error.MetalKernelBadOutputCount;
    for (outs, 0..) |*out, i| {
        var o = mlx.mlx_array_new();
        out.* = try sc.res(mlx.mlx_vector_array_get(&o, ov, i), &o);
    }
}

pub fn sort(sc: *dz.Scope, x: A, idx: A, wts: A, experts: c_int, bm: Widths) !Sorted {
    const n: c_int = @intCast(mlx.mlx_array_size(idx));
    const k = mlx.getShape(idx)[1];
    const blocks = @divTrunc(n + block - 1, block);
    const ids = try sc.reshape(try sc.astype(idx, .uint32), &.{n});
    const words = try sc.view(try sc.reshape(wts, &.{n}), .uint32);
    if (hist_kernel == null) hist_kernel = try dz.buildKernel("prefill_route_hist", &.{"ids"}, &.{"counts"}, source("kernels/moe/prefill_route_hist.metal"), "");
    if (scatter_kernel == null) scatter_kernel = try dz.buildKernel("dsv41_moe_csort", &inputs, &outputs, scatter_source, scatter_header);
    const tmpl = [_]dz.Tmpl{ .{ .name = "E", .v = experts }, .{ .name = "TOPK", .v = k }, .{ .name = "GU", .v = bm.gate }, .{ .name = "DN", .v = bm.down } };
    var counts: [1]A = undefined;
    try apply(sc, hist_kernel.?, &.{ids}, blocks, &.{blocks * experts}, tmpl[0..1], &counts);
    const gu = nax.Tiles.capacity(n, experts, bm.gate);
    const dn = nax.Tiles.capacity(n, experts, bm.down);
    var out: [outputs.len]A = undefined;
    try apply(sc, scatter_kernel.?, &.{ ids, words, counts[0] }, @min(blocks, 64), &.{ n, n, n, n, 4 * gu, 1, 4 * dn, 1 }, &tmpl, &out);
    const xs = mlx.getShape(x);
    return .{
        .x3 = try sc.reshape(x, &.{ xs[0], 1, xs[1] }),
        .rows = out[0],
        .sidx = out[1],
        .w_sorted = try sc.view(out[2], .float32),
        .inv = out[3],
        .k = @intCast(k),
        .gate_tiles = .{ .tiles = out[4], .count = out[5], .max_tiles = gu, .bm = bm.gate },
        .down_tiles = .{ .tiles = out[6], .count = out[7], .max_tiles = dn, .bm = bm.down },
    };
}
