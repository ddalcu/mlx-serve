//! Native Metal dispatch for DeepSeek-V4.1 BF16, MXFP4 and MXFP8 models.
//! From botdevhq/mlx-serve (MIT); see NOTICE.
const std = @import("std");

fn ci(x: usize) c_int {
    return @intCast(x);
}

pub fn section(comptime bundle: []const u8, comptime key: []const u8) [:0]const u8 {
    @setEvalBranchQuota(5_000_000);
    const tag = "// @section " ++ key ++ "\n";
    const start = (std.mem.indexOf(u8, bundle, tag) orelse @compileError("missing Metal section: " ++ key)) + tag.len;
    const stop = std.mem.indexOfPos(u8, bundle, start, "// @section ") orelse @compileError("unterminated Metal section");
    return bundle[start..stop] ++ "\n";
}

pub fn Backend(comptime mlx: type, comptime ds: type, comptime bundle: []const u8) type {
    return struct {
        const A = mlx.mlx_array;
        const K = mlx.mlx_fast_metal_kernel;
        const Cfg = mlx.mlx_fast_metal_kernel_config;
        const Scope = ds.Scope;
        const Model = ds.Dsv41Model;
        const common = section(bundle, "common");

        pub const Kernels = struct {
            topk_fast: K = .{},
            wide_red1_hc: K = .{},

            pub fn init() !Kernels {
                var self: Kernels = .{};
                errdefer self.deinit();
                self.topk_fast = try ds.buildKernel(
                    "dsv41_lossless_topk",
                    &.{"x"},
                    &.{"out"},
                    comptime section(bundle, "lossless_topk"),
                    common,
                );
                self.wide_red1_hc = try ds.buildKernel(
                    "dsv41_lossless_wide_reduce_1_hc",
                    &.{ "p0", "inv", "sh", "res", "post", "comb" },
                    &.{"y"},
                    comptime section(bundle, "lossless_wide_reduce_1_hc"),
                    "",
                );
                return self;
            }

            pub fn deinit(self: Kernels) void {
                for ([_]K{ self.topk_fast, self.wide_red1_hc }) |k| {
                    if (k.ctx != null) _ = mlx.mlx_fast_metal_kernel_free(k);
                }
            }
        };

        fn launch(sc: *Scope, kernel: K, inputs: []const A, cfg: Cfg, comptime n_out: usize) ![n_out]A {
            const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
            defer _ = mlx.mlx_vector_array_free(iv);
            var ov = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ov);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg, sc.s));
            var out: [n_out]A = undefined;
            for (&out, 0..) |*o, i| {
                var a = mlx.mlx_array_new();
                o.* = try sc.res(mlx.mlx_vector_array_get(&a, ov, i), &a);
            }
            return out;
        }

        /// Bit-exact 2-pass 10-bit 4-banked radix + bitonic top-k selection for long index scans.
        pub fn topkFast(sc: *Scope, m: *const Model, x: A, k: usize) !?A {
            const kernels = m.lossless orelse return null;
            if (kernels.topk_fast.ctx == null or !mlx.streamIsGpu(sc.s)) return null;
            if (mlx.mlx_array_ndim(x) != 2 or k == 0 or k > 512) return null;
            const xs = mlx.getShape(x);
            if (xs[0] <= 0 or xs[1] < 4096 or @as(usize, @intCast(xs[1])) < k) return null;
            const tg: usize = if (m.topk_tg >= 512) 512 else if (m.topk_tg >= 256) 256 else return null;
            const xf = if (mlx.mlx_array_dtype(x) == .float32) x else try sc.astype(x, .float32);
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ xs[0], ci(k) }, 2, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(tg), xs[0], 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", ci(tg)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", ci(k)));
            return (try launch(sc, kernels.topk_fast, &.{xf}, cfg, 1))[0];
        }

        /// Fused vectorized (vec4) MoE routed combine + shared add + HC expand.
        pub fn wideReduce1Hc(sc: *Scope, m: *const Model, dn: A, inv: A, sh: A, x1: A, sp: *const ds.Split, topk: usize) !?A {
            const kernels = m.lossless orelse return null;
            if (kernels.wide_red1_hc.ctx == null or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            if (mlx.mlx_array_dtype(x1) != .bfloat16 or mlx.mlx_array_dtype(sp.post) != .float32 or mlx.mlx_array_dtype(sp.comb) != .float32) return null;
            const x1s = mlx.getShape(x1);
            if (x1s.len != 3 or x1s[0] <= 0 or x1s[1] <= 0 or x1s[1] > 8 or x1s[2] <= 0 or @mod(x1s[2], 4) != 0) return null;
            const rows: usize = @intCast(x1s[0]);
            const hc: usize = @intCast(x1s[1]);
            const d: usize = @intCast(x1s[2]);
            const n = rows * topk;
            if (mlx.mlx_array_size(inv) != n or mlx.mlx_array_size(dn) != n * d or mlx.mlx_array_size(sh) != rows * d) return null;
            const dn2 = try sc.reshape(if (mlx.mlx_array_dtype(dn) == .bfloat16) dn else try sc.astype(dn, .bfloat16), &.{ ci(n), ci(d) });
            const sh2 = if (mlx.mlx_array_dtype(sh) == .bfloat16) sh else try sc.astype(sh, .bfloat16);
            const inv_u = if (mlx.mlx_array_dtype(inv) == .uint32) inv else try sc.astype(inv, .uint32);
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(hc), ci(d) }, 3, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(d / 4), ci(rows), 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", ci(d)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", ci(topk)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", ci(hc)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
            return (try launch(sc, kernels.wide_red1_hc, &.{ dn2, inv_u, sh2, x1, sp.post, sp.comb }, cfg, 1))[0];
        }

        /// Native wide prefill MoE + HC expand using sorted gather_qmm_nax + fused vec4 wideReduce1Hc.
        pub const Routed = struct { dn: A, inv: A, topk: usize };

        /// The wide native-MXFP4 routed MoE's sorted gather down to its sorted `[n, d]` rows and inverse permutation,
        /// without the reduce/shared/HC tail (so a caller can join its own shared expert at `wideReduce1Hc`).
        pub fn moeWideRouted(sc: *Scope, m: *const Model, ly: *const ds.Layer, x: A, idx: A, wts: A) !?Routed {
            if (m.lossless == null or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            const e = &ly.experts;
            if (e.gu == null or e.down.qp.mode != .mxfp4 or e.down.s.ctx == null) return null;
            const gu = e.gu.?;
            if (gu.qp.mode != .mxfp4 or gu.s.ctx == null) return null;
            const xs = mlx.getShape(x);
            const is_ = mlx.getShape(idx);
            if (xs.len != 2 or is_.len != 2 or xs[0] != is_[0]) return null;
            const L: usize = @intCast(xs[0]);
            const d: usize = @intCast(xs[1]);
            const k: usize = @intCast(is_[1]);
            const n = L * k;
            if (L <= ds.region_rows or d % 4 != 0) return null;

            const flat = try sc.reshape(try sc.astype(idx, .uint32), &.{ci(n)});
            var oo = mlx.mlx_array_new();
            const order = try sc.res(mlx.mlx_argsort_axis(&oo, flat, 0, sc.s), &oo);
            var oi = mlx.mlx_array_new();
            const inv = try sc.res(mlx.mlx_argsort_axis(&oi, order, 0, sc.s), &oi);
            const rows = try sc.op2(mlx.mlx_floor_divide, order, try sc.u(@intCast(k)));
            const sidx = try sc.take(flat, order, 0);
            const x3 = try sc.reshape(x, &.{ ci(L), 1, ci(d) });
            const w_sorted = try sc.take(try sc.reshape(wts, &.{ci(n)}), order, 0);
            const act = (try ds.sortedGateUpPaired(sc, m, &gu, x3, rows, sidx, w_sorted)) orelse blk: {
                const y = try ds.sortedBank(sc, x3, rows, &gu, sidx);
                const inter = @as(usize, @intCast(mlx.getShape(y)[2])) / 2;
                const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.dsv4_swiglu_limit}, &[_]c_int{1}, 1, .float32));
                break :blk try ds.flatKernel(sc, m.moe_act_kernel, &.{ try sc.reshape(y, &.{ ci(n), ci(2 * inter) }), w_sorted, lim }, &.{ ci(n), 1, ci(inter) }, .bfloat16, n * inter, &.{.{ .name = "N", .v = ci(inter) }});
            };
            const dn = try ds.sortedBank(sc, act, null, &e.down, sidx);
            return .{ .dn = dn, .inv = inv, .topk = k };
        }

        pub fn moeWideNativeHc(sc: *Scope, m: *const Model, ly: *const ds.Layer, x: A, idx: A, wts: A, sh: A, x1: A, sp: *const ds.Split) !?A {
            const rr = (try moeWideRouted(sc, m, ly, x, idx, wts)) orelse return null;
            return try wideReduce1Hc(sc, m, rr.dn, rr.inv, sh, x1, sp, rr.topk);
        }
    };
}
