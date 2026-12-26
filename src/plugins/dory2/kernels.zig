//! Two launches per GDP layer on decode, three for a prompt. The convolution
//! window and float state stay with the host cache between forwards.
const fused_activations = @import("../../sdk/blocks/mlp/fused_activations.zig");
const rowqmv = @import("../../sdk/blocks/qmm/rowqmv.zig");
const metal = @import("../../mlx/kernels.zig");
const kernelSource = metal.source;
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const A = ops.Array;
const Graph = ops.Graph;
const Config = mlx.mlx_fast_metal_kernel_config;
const Kernel = mlx.mlx_fast_metal_kernel;
const Output = struct { shape: []const c_int, dtype: ops.Dtype = .bfloat16 };

fn make(name: [*:0]const u8, inputs: []const [*:0]const u8, outputs: []const [*:0]const u8, comptime source: [:0]const u8) !Kernel {
    const in = mlx.mlx_vector_string_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_string_free(in);
    const out = mlx.mlx_vector_string_new_data(outputs.ptr, outputs.len);
    defer _ = mlx.mlx_vector_string_free(out);
    const k = mlx.mlx_fast_metal_kernel_new(name, in, out, source ++ metal.tg1024_tail, metal.tg1024_header, true, false);
    if (k.ctx == null) return error.DoryKernelUnavailable;
    return k;
}

fn dispatch(g: *Graph, k: Kernel, inputs: []const A, grid: [2]c_int, group: [2]c_int, comptime n: usize, outputs: [n]Output) ![n]A {
    const cfg = try configure(grid, group, &outputs);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    return invoke(g, k, inputs, cfg, n);
}

fn configure(grid: [2]c_int, group: [2]c_int, outputs: []const Output) !Config {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid[0], grid[1], 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, group[0], group[1], 1));
    for (outputs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o.shape.ptr, o.shape.len, o.dtype));
    return cfg;
}

fn invoke(g: *Graph, k: Kernel, inputs: []const A, cfg: mlx.mlx_fast_metal_kernel_config, comptime n: usize) ![n]A {
    const in = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in);
    var out = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out, k, in, cfg, g.s));
    if (mlx.mlx_vector_array_size(out) != n) return error.BadDoryKernelOutput;
    var result: [n]A = undefined;
    for (&result, 0..) |*x, i| {
        x.* = .{};
        try mlx.check(mlx.mlx_vector_array_get(x, out, i));
        _ = try g.adopt(x.*);
    }
    return result;
}

// The decode projections have fixed widths, so Metal can unroll the dot
// product without a runtime K argument. Each model owns its kernel handles.
fn matvec(comptime name: [*:0]const u8, comptime k: u32, comptime op: u32) !Kernel {
    const prefix = @import("std").fmt.comptimePrint("constexpr int K = {d}, OP = {d};\n", .{ k, op });
    return rowqmv.newKernel(name, &.{ "x", "w", "scales", "biases", "side" }, &.{"y"}, prefix ++ kernelSource("plugins/dory2/kernels/matvec.metal"));
}

pub const Kernels = struct {
    // Fixed decode geometry, immutable after load and released on unload.
    configs: [9]Config = @splat(.{}),
    gdp: Kernel = .{},
    update: Kernel = .{},
    adapter_down: Kernel = .{},
    adapter_up: Kernel = .{},
    mlp_up: Kernel = .{},
    mlp_down: Kernel = .{},
    verify: Kernel = .{},
    decode: Kernel = .{},
    capture: Kernel = .{},
    prepare: Kernel = .{},
    prepare_wide: Kernel = .{},
    scan: Kernel = .{},
    scan_wide: Kernel = .{},
    finish: Kernel = .{},
    transition: Kernel = .{},
    plain: Kernel = .{},
    relu2: Kernel = .{},
    sigtab: A = .{}, // borrowed from the SDK

    pub fn init(self: *Kernels, stream: ops.Stream) !void {
        const hidden: Output = .{ .shape = &.{ 1, 1, 3072 } };
        self.configs[0] = try configure(.{ 32, 256 }, .{ 32, 2 }, &.{.{ .shape = &.{ 1, 1, 256 } }});
        self.configs[1] = try configure(.{ 32, 3072 }, .{ 32, 2 }, &.{hidden});
        self.configs[2] = try configure(.{ 32, 12288 }, .{ 32, 2 }, &.{.{ .shape = &.{ 1, 1, 12288 } }});
        self.configs[3] = try configure(.{ 32, 3072 }, .{ 32, 32 }, &.{hidden});
        self.configs[4] = try configure(.{ 768, 1 }, .{ 768, 1 }, &.{ hidden, hidden });
        self.configs[5] = try configure(.{ 32, 768 }, .{ 32, 8 }, &.{ hidden, .{ .shape = &.{ 1, 96, 32, 64 }, .dtype = .float32 }, .{ .shape = &.{ 1, 3, 11264 } } });
        self.configs[6] = try configure(.{ 768, 1 }, .{ 96, 1 }, &.{hidden});
        self.configs[7] = try configure(.{ 32, 14720 }, .{ 32, 2 }, &.{.{ .shape = &.{ 1, 1, 14720 } }});
        self.configs[8] = try configure(.{ 3072, 1 }, .{ 256, 1 }, &.{hidden});
        self.gdp = try matvec("dory2_gdp", 3072, 0);
        self.update = try make("dory2_update", &.{ "state", "candidate", "logits", "sigtab", "alpha", "exit_gate" }, &.{"updated"}, kernelSource("plugins/dory2/kernels/update.metal"));
        self.adapter_down = try matvec("dory2_adapter_down", 3072, 1);
        self.adapter_up = try matvec("dory2_adapter_up", 256, 2);
        self.mlp_up = try matvec("dory2_mlp_up", 3072, 3);
        self.mlp_down = try make("dory2_sparse", &.{ "x", "w", "sb" }, &.{"y"}, kernelSource("plugins/dory2/kernels/sparse.metal"));
        self.plain = try make("dory2_plain", &.{ "residual", "update", "norm" }, &.{ "next_residual", "conditioned" }, "#define PLAIN\n" ++ kernelSource("plugins/dory2/kernels/transition.metal"));
        self.sigtab = try fused_activations.sigmoidTableFor(stream, .bfloat16);
        self.transition = try make("dory2_transition", &.{ "residual", "update", "gate", "norm", "scale", "shift" }, &.{ "next_residual", "conditioned" }, kernelSource("plugins/dory2/kernels/transition.metal"));
        self.relu2 = try make("dory2_relu2", &.{"activation"}, &.{"output_data"}, kernelSource("plugins/dory2/kernels/relu2.metal"));
        self.verify = try make("dory2_verify", &.{ "x", "w", "scales", "biases", "side" }, &.{"y"}, kernelSource("plugins/dory2/kernels/verify.metal"));
        self.decode = try make("dory2_decode", &.{ "packed", "history", "weights", "sigtab", "dt", "log_a", "prior" }, &.{ "result", "updated", "next_history" }, "constexpr uint ROWS = 4;\n" ++ kernelSource("plugins/dory2/kernels/decode.metal"));
        self.prepare = try make("dory2_prepare", &.{ "packed", "history", "weights", "sigtab", "dt", "log_a" }, &.{ "vkq", "next_history", "gates" }, "constexpr uint TILE = 1;\n" ++ kernelSource("plugins/dory2/kernels/prepare.metal"));
        self.prepare_wide = try make("dory2_prepare_wide", &.{ "packed", "history", "weights", "sigtab", "dt", "log_a" }, &.{ "vkq", "next_history", "gates" }, "constexpr uint TILE = 16;\n" ++ kernelSource("plugins/dory2/kernels/prepare.metal"));
        const inputs: []const [*:0]const u8 = &.{ "vkq", "gates", "prior" };
        const outputs: []const [*:0]const u8 = &.{ "result", "updated" };
        self.scan = try make("dory2_scan", inputs, outputs, "constexpr uint ROWS = 1;\n" ++ kernelSource("plugins/dory2/kernels/scan.metal"));
        self.capture = try make("dory2_capture", inputs, &.{ "result", "updated", "states" }, "#define CAPTURE\nconstexpr uint ROWS = 1;\n" ++ kernelSource("plugins/dory2/kernels/scan.metal"));
        self.scan_wide = try make("dory2_scan_wide", inputs, outputs, kernelSource("plugins/dory2/kernels/scan_wide.metal"));
        self.finish = try make("dory2_finish", &.{ "result", "packed", "norm" }, &.{"output_data"}, kernelSource("plugins/dory2/kernels/finish.metal"));
    }
    pub fn deinit(self: *Kernels) void {
        for (self.configs) |cfg| if (cfg.ctx != null) {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        };
        for ([_]Kernel{ self.gdp, self.update, self.verify, self.decode, self.capture, self.prepare_wide, self.prepare, self.scan, self.scan_wide, self.finish, self.plain, self.transition, self.relu2, self.adapter_down, self.adapter_up, self.mlp_up, self.mlp_down }) |k| if (k.ctx != null) {
            _ = mlx.mlx_fast_metal_kernel_free(k);
        };
    }

    pub fn multi(self: *const Kernels, g: *Graph, x: A, w: anytype, op: c_int, side: ?A) !A {
        const rows = ops.shape(x)[1];
        const n = ops.shape(w.w)[0];
        const tile: c_int = if (rows <= 2) 2 else if (rows <= 4) 4 else if (rows <= 6) 6 else 8;
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * @divTrunc(rows + tile - 1, tile), n, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 2, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", ops.shape(x)[2]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "B", tile));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "OP", op));
        const shape = [_]c_int{ 1, rows, n };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, 3, .bfloat16));
        const y = (try invoke(g, self.verify, &.{ x, w.w, w.scales, w.offsets, side orelse x }, cfg, 1))[0];
        return if (w.bias.ctx != null) g.add(y, w.bias) else y;
    }

    fn project(g: *Graph, kernel: Kernel, cfg: Config, x: A, w: anytype, side: ?A) !A {
        return (try invoke(g, kernel, &.{ x, w.w, w.scales, w.offsets, side orelse x }, cfg, 1))[0];
    }

    pub fn gdpProject(self: *const Kernels, g: *Graph, x: A, w: anytype, input: bool) !A {
        return project(g, self.gdp, self.configs[if (input) @as(usize, 7) else 1], x, w, null);
    }

    pub fn blend(self: *const Kernels, g: *Graph, state: A, candidate: A, logits: A, alpha: A, exit_gate: A) !A {
        const shape = ops.shape(state);
        const args = [_]A{ state, candidate, logits, self.sigtab, alpha, exit_gate };
        if (shape[1] == 1) return (try invoke(g, self.update, &args, self.configs[8], 1))[0];
        return (try dispatch(g, self.update, &args, .{ 3072, shape[1] }, .{ 256, 1 }, 1, .{.{ .shape = shape }}))[0];
    }

    pub fn adapter(self: *const Kernels, g: *Graph, x: A, down: anytype, gate: A, up: anytype) !A {
        if (ops.shape(x)[1] > 1) return self.multi(g, try self.multi(g, x, down, 1, gate), up, 2, x);
        const h = try project(g, self.adapter_down, self.configs[0], x, down, gate);
        return project(g, self.adapter_up, self.configs[1], h, up, x);
    }

    pub fn mlp(self: *const Kernels, g: *Graph, x: A, w: anytype) !A {
        if (ops.shape(x)[1] > 1) return self.multi(g, try self.multi(g, x, w.up, 3, null), w.down, 0, null);
        const h = try project(g, self.mlp_up, self.configs[2], x, w.up, null);
        return (try invoke(g, self.mlp_down, &.{ h, w.words, w.affine }, self.configs[3], 1))[0];
    }

    pub fn reluSquared(self: *const Kernels, g: *Graph, x: A) !A {
        const shape = ops.shape(x);
        return (try dispatch(g, self.relu2, &.{x}, .{ 3072, shape[1] }, .{ 256, 1 }, 1, .{.{ .shape = shape }}))[0];
    }

    pub const Boundary = struct { residual: A, conditioned: A };
    pub fn plainAdvance(self: *const Kernels, g: *Graph, x: A, y: A, norm: A) !Boundary {
        const shape = ops.shape(x);
        const inputs = [_]A{ x, y, norm };
        const pair = if (shape[1] == 1) try invoke(g, self.plain, &inputs, self.configs[4], 2) else try dispatch(g, self.plain, &inputs, .{ 768, shape[1] }, .{ 768, 1 }, 2, .{ .{ .shape = shape }, .{ .shape = shape } });
        return .{ .residual = pair[0], .conditioned = pair[1] };
    }
    pub fn advance(self: *const Kernels, g: *Graph, x: A, y: A, gate: A, norm: A, scale: A, shift: A) !Boundary {
        const shape = ops.shape(x);
        const inputs = [_]A{ x, y, gate, norm, scale, shift };
        const pair = if (shape[1] == 1) try invoke(g, self.transition, &inputs, self.configs[4], 2) else try dispatch(g, self.transition, &inputs, .{ 768, shape[1] }, .{ 768, 1 }, 2, .{
            .{ .shape = shape }, .{ .shape = shape },
        });
        return .{ .residual = pair[0], .conditioned = pair[1] };
    }

    pub const Result = struct { y: A, history: A, state: A, states: A = .{} };
    pub fn run(self: *const Kernels, g: *Graph, projection: A, history: A, prior: A, weights: A, dt: A, log_a: A, norm: A, capture_rows: bool) !Result {
        const t = ops.shape(projection)[1];
        const readout: Output = .{ .shape = &.{ 1, t, 3072 } };
        const state: Output = .{ .shape = &.{ 1, 96, 32, 64 }, .dtype = .float32 };
        if (t == 1 and !capture_rows) {
            const dec = try invoke(g, self.decode, &.{ projection, history, weights, self.sigtab, dt, log_a, prior }, self.configs[5], 3);
            const y = try invoke(g, self.finish, &.{ dec[0], projection, norm }, self.configs[6], 1);
            return .{ .y = y[0], .history = dec[2], .state = dec[1] };
        }
        const wide = t >= 128;
        const prep = try dispatch(g, if (wide) self.prepare_wide else self.prepare, &.{ projection, history, weights, self.sigtab, dt, log_a }, .{ 2816, if (wide) @divTrunc(t + 15, 16) else t }, .{ if (wide) 32 else 128, 1 }, 3, .{
            .{ .shape = &.{ 1, t, 11264 } },
            .{ .shape = &.{ 1, 3, 11264 } },
            .{ .shape = &.{ 1, t, 384 }, .dtype = .float32 },
        });
        const args = [_]A{ prep[0], prep[2], prior };
        const scan_out = if (capture_rows)
            try dispatch(g, self.capture, &args, .{ 32, 3072 }, .{ 32, 4 }, 3, .{ readout, state, .{ .shape = &.{ t, 1, 96, 32, 64 }, .dtype = .float32 } })
        else
            (try dispatch(g, if (wide) self.scan_wide else self.scan, &args, .{ 32, if (wide) 768 else 3072 }, .{ 32, if (wide) 2 else 4 }, 2, .{ readout, state })) ++ [_]A{.{}};
        const y = try dispatch(g, self.finish, &.{ scan_out[0], projection, norm }, .{ 768, t }, .{ 96, 1 }, 1, .{.{ .shape = &.{ 1, t, 3072 } }});
        return .{ .y = y[0], .history = prep[1], .state = scan_out[1], .states = scan_out[2] };
    }
};
