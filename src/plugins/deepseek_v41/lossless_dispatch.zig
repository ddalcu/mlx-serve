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
        const none: A = .{ .ctx = null };
        const common = section(bundle, "common");
        const mpp_hdr = section(bundle, "mpp_hdr");

        pub const Kernels = struct {
            woa_bf16: K = .{},
            woa_bf16_mgk: K = .{},
            lin_bf16_sg8: K = .{},
            topk_fast: K = .{},
            wide_red1_hc: K = .{},
            moe_sort: K = .{},
            fp4_mma: K = .{},
            nax: bool = false,

            pub fn init(nax: bool, mma: bool) !Kernels {
                var self: Kernels = .{ .nax = nax };
                errdefer self.deinit();
                if (mma and !nax) self.fp4_mma = try ds.buildKernel("dsv41_m3_fp4_mma", &.{ "x", "w", "scales", "ids", "rowmap" }, &.{"y"}, ds.M3_FP4_MMA, "#include <metal_simdgroup_matrix>\n");
                if (nax) {
                    self.woa_bf16 = try ds.buildKernel(
                        "dsv41_lossless_woa_bf16",
                        &.{ "x", "w", "meta" },
                        &.{"y"},
                        comptime section(bundle, "lossless_woa_bf16"),
                        mpp_hdr,
                    );
                    self.woa_bf16_mgk = try ds.buildKernel(
                        "dsv41_lossless_woa_bf16_mgk",
                        &.{ "x", "w", "meta" },
                        &.{"y"},
                        comptime section(bundle, "lossless_woa_bf16_mgk"),
                        mpp_hdr,
                    );
                    self.lin_bf16_sg8 = try ds.buildKernel(
                        "dsv41_lossless_lin_bf16_sg8",
                        &.{ "x", "w", "meta" },
                        &.{"y"},
                        comptime section(bundle, "lossless_lin_bf16_sg8"),
                        mpp_hdr,
                    );
                }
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
                self.moe_sort = try ds.buildKernel(
                    "dsv41_lossless_moe_sort",
                    &.{ "idx", "wts" },
                    &.{ "rows", "sidx", "inv", "ws" },
                    comptime section(bundle, "lossless_moe_sort"),
                    "",
                );
                return self;
            }

            pub fn deinit(self: Kernels) void {
                for ([_]K{ self.woa_bf16, self.woa_bf16_mgk, self.lin_bf16_sg8, self.topk_fast, self.wide_red1_hc, self.moe_sort, self.fp4_mma }) |k| {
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

        fn u32Arr(sc: *Scope, data: []const u32) !A {
            return sc.keep(mlx.mlx_array_new_data(data.ptr, &[_]c_int{ci(data.len)}, 1, .uint32));
        }

        /// Grouped BF16 wo_a on Metal 4 NAX (execution_simdgroups<8>, 128x128 dynamic_extent) with
        /// order1 group-interleaved grid and fused [G, M, N] -> [M, G*N] output store (zero transpose).
        pub fn woaGroupedBf16(sc: *Scope, m: *const Model, ob: A, w_dense: A) !?A {
            const kernels = m.lossless orelse return null;
            if (!kernels.nax or kernels.woa_bf16.ctx == null or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            if (mlx.mlx_array_dtype(ob) != .bfloat16 or mlx.mlx_array_dtype(w_dense) != .bfloat16) return null;
            const xs = mlx.getShape(ob);
            const ws = mlx.getShape(w_dense);
            if (xs.len != 3 or ws.len != 3 or xs[1] < 1024) return null;
            if (xs[0] != ws[0] or xs[2] != ws[2]) return null;
            const g: usize = @intCast(xs[0]);
            const rows: usize = @intCast(xs[1]);
            const k: usize = @intCast(xs[2]);
            const n: usize = @intCast(ws[1]);
            if (g == 0 or n == 0 or n % 128 != 0 or k == 0 or k % 64 != 0) return null;

            const meta = try u32Arr(sc, &[_]u32{ @intCast(rows), @intCast(n), @intCast(g), @intCast(k) });
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(g * n) }, 2, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(g * (n / 128) * 256), ci((rows + 127) / 128), 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
            return (try launch(sc, kernels.woa_bf16, &.{ ob, w_dense, meta }, cfg, 1))[0];
        }

        /// Zero-concat grouped BF16 wo_a on Metal 4 NAX reading direct [M, G, K] heads region
        /// (produced by sat pv_heads) and storing [M, G*N] bf16.
        pub fn woaGroupedBf16Mgk(sc: *Scope, m: *const Model, x_mgk: A, w_dense: A) !?A {
            const kernels = m.lossless orelse return null;
            if (!kernels.nax or kernels.woa_bf16_mgk.ctx == null or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            if (mlx.mlx_array_dtype(x_mgk) != .bfloat16 or mlx.mlx_array_dtype(w_dense) != .bfloat16) return null;
            const xs = mlx.getShape(x_mgk);
            const ws = mlx.getShape(w_dense);
            if (xs.len != 3 or ws.len != 3 or xs[0] < 1024) return null;
            if (xs[1] != ws[0] or xs[2] != ws[2]) return null;
            const rows: usize = @intCast(xs[0]);
            const g: usize = @intCast(xs[1]);
            const k: usize = @intCast(xs[2]);
            const n: usize = @intCast(ws[1]);
            if (g == 0 or n == 0 or n % 128 != 0 or k == 0 or k % 64 != 0) return null;

            const meta = try u32Arr(sc, &[_]u32{ @intCast(rows), @intCast(n), @intCast(g), @intCast(k) });
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(g * n) }, 2, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(g * (n / 128) * 256), ci((rows + 127) / 128), 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K_DIM", ci(k)));
            return (try launch(sc, kernels.woa_bf16_mgk, &.{ x_mgk, w_dense, meta }, cfg, 1))[0];
        }

        /// BF16 dense linear y = x @ w^T via Metal 4 NAX sg8 128x128 for wide projections
        /// (wq_b, wo_b, shared_gu/down, engram wkv at M >= 2048, N >= 4096).
        pub fn linearBf16Sg8Dense(sc: *Scope, m: *const Model, x: A, w_dense: A) !?A {
            const kernels = m.lossless orelse return null;
            if (!kernels.nax or kernels.lin_bf16_sg8.ctx == null or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w_dense) != .bfloat16) return null;
            const xs = mlx.getShape(x);
            const ws = mlx.getShape(w_dense);
            if (xs.len != 2 or ws.len != 2 or xs[0] < 1024 or xs[1] != ws[1]) return null;
            const rows: usize = @intCast(xs[0]);
            const n: usize = @intCast(ws[0]);
            const k: usize = @intCast(xs[1]);
            if (n == 0 or n % 128 != 0 or k == 0 or k % 64 != 0) return null;

            const meta = try u32Arr(sc, &[_]u32{ @intCast(rows), @intCast(n), @intCast(k) });
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(n) }, 2, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(((n + 127) / 128) * 256), ci((rows + 127) / 128), 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
            return (try launch(sc, kernels.lin_bf16_sg8, &.{ x, w_dense, meta }, cfg, 1))[0];
        }

        pub fn linearBf16Sg8(sc: *Scope, m: *const Model, l: *const ds.Lin, x: A) !?A {
            const kernels = m.lossless orelse return null;
            if (!kernels.nax or kernels.lin_bf16_sg8.ctx == null or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            if (l.ext != null or l.qp.mode == .fitq or mlx.mlx_array_dtype(x) != .bfloat16) return null;
            const xs = mlx.getShape(x);
            if (xs.len != 2 or xs[0] < 2048) return null;
            const wd = if (l.s.ctx != null) blk: {
                if (l.qp.mode != .mxfp8) return null;
                const ws = mlx.getShape(l.w);
                if (ws.len != 2 or ws[0] < 4096 or @mod(ws[0], 128) != 0) return null;
                break :blk try l.dense(sc, .bfloat16);
            } else blk: {
                if (mlx.mlx_array_dtype(l.w) != .bfloat16) return null;
                const ws = mlx.getShape(l.w);
                if (ws.len != 2 or ws[0] < 4096 or @mod(ws[0], 128) != 0) return null;
                break :blk l.w;
            };
            return linearBf16Sg8Dense(sc, m, x, wd);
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

        pub const SortOut = struct { rows: A, sidx: A, inv: A, ws: A };

        /// Single-TG stable GPU counting sort for decode MoE batches (n <= 512, E <= 384).
        pub fn moeSortSmall(sc: *Scope, m: *const Model, idx_flat: A, wts_flat: A, num_experts: usize, topk: usize) !?SortOut {
            const kernels = m.lossless orelse return null;
            if (kernels.moe_sort.ctx == null or !mlx.streamIsGpu(sc.s)) return null;
            const n = mlx.mlx_array_size(idx_flat);
            if (n == 0 or n > 512 or num_experts == 0 or num_experts > 384 or topk == 0 or mlx.mlx_array_size(wts_flat) != n) return null;
            const idx_u = if (mlx.mlx_array_dtype(idx_flat) == .uint32) idx_flat else try sc.astype(idx_flat, .uint32);
            const wts_f = if (mlx.mlx_array_dtype(wts_flat) == .float32) wts_flat else try sc.astype(wts_flat, .float32);
            const e_cap: usize = num_experts;
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(n)}, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(n)}, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(n)}, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(n)}, 1, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E_MAX", ci(e_cap)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", ci(topk)));
            const outs = try launch(sc, kernels.moe_sort, &.{ idx_u, wts_f }, cfg, 4);
            return .{ .rows = outs[0], .sidx = outs[1], .inv = outs[2], .ws = outs[3] };
        }

        /// Native MXFP4 decode-width NAX MoE (L <= region_rows, n <= 512) using single-launch
        /// GPU counting sort + exact sortedGateUpPaired/sortedBank + fused vec4 wideReduce1Hc.
        pub fn moeNaxSortedHc(sc: *Scope, m: *const Model, ly: *const ds.Layer, x: A, idx: A, wts: A, sh: A, x1: A, sp: *const ds.Split) !?A {
            if (m.lossless == null or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            const e = &ly.experts;
            const gu = e.gu orelse return null;
            if (gu.qp.mode != .mxfp4 or e.down.qp.mode != .mxfp4 or gu.s.ctx == null or e.down.s.ctx == null) return null;
            const xs = mlx.getShape(x);
            const is_ = mlx.getShape(idx);
            if (xs.len != 2 or is_.len != 2 or xs[0] != is_[0]) return null;
            const L: usize = @intCast(xs[0]);
            const d: usize = @intCast(xs[1]);
            const k: usize = @intCast(is_[1]);
            const n = L * k;
            const num_experts: usize = @intCast(mlx.getShape(gu.w)[0]);
            if (L == 0 or L > ds.region_rows or n > 512 or num_experts > 384 or d % 4 != 0) return null;
            const flat = try sc.reshape(if (mlx.mlx_array_dtype(idx) == .uint32) idx else try sc.astype(idx, .uint32), &.{ci(n)});
            const wflat = try sc.reshape(if (mlx.mlx_array_dtype(wts) == .float32) wts else try sc.astype(wts, .float32), &.{ci(n)});
            const sr = (try moeSortSmall(sc, m, flat, wflat, num_experts, k)) orelse return null;
            const x3 = try sc.reshape(x, &.{ ci(L), 1, ci(d) });
            const act = (try ds.sortedGateUpPaired(sc, m, &gu, x3, sr.rows, sr.sidx, sr.ws)) orelse blk: {
                const y = try ds.sortedBank(sc, x3, sr.rows, &gu, sr.sidx);
                const inter = @as(usize, @intCast(mlx.getShape(y)[2])) / 2;
                const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.dsv4_swiglu_limit}, &[_]c_int{1}, 1, .float32));
                break :blk try ds.flatKernel(sc, m.moe_act_kernel, &.{ try sc.reshape(y, &.{ ci(n), ci(2 * inter) }), sr.ws, lim }, &.{ ci(n), 1, ci(inter) }, .bfloat16, n * inter, &.{.{ .name = "N", .v = ci(inter) }});
            };
            const dn = try ds.sortedBank(sc, act, null, &e.down, sr.sidx);
            return try wideReduce1Hc(sc, m, dn, sr.inv, sh, x1, sp, k);
        }

        const MmaLayout = struct { rows: c_int, cols: c_int, depth: c_int, experts: c_int };

        /// Validate the packed MXFP4 bank and output geometry for the M3 MMA kernel; null declines to MLX.
        fn mmaLayout(x: A, map: ?A, bank: *const ds.Bank, ids: A) ?MmaLayout {
            if (bank.qp.mode != .mxfp4 or bank.qp.bits != 4 or bank.qp.group_size != 32 or bank.s.ctx == null or bank.b.ctx != null) return null;
            if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(bank.w) != .uint32 or mlx.mlx_array_dtype(bank.s) != .uint8 or mlx.mlx_array_dtype(ids) != .uint32) return null;
            const xs = mlx.getShape(x);
            const ws = mlx.getShape(bank.w);
            const ss = mlx.getShape(bank.s);
            const rs = mlx.getShape(ids);
            if (xs.len != 3 or xs[1] != 1 or ws.len != 3 or ss.len != 3 or rs.len != 1 or rs[0] <= 0) return null;
            if (ws[0] <= 0 or ws[1] <= 0 or xs[2] <= 0 or @mod(ws[1], 64) != 0 or @mod(xs[2], 64) != 0) return null;
            if (ws[2] * 8 != xs[2] or ss[0] != ws[0] or ss[1] != ws[1] or ss[2] * 32 != xs[2]) return null;
            if (map) |rows| {
                if (mlx.mlx_array_dtype(rows) != .uint32 or mlx.mlx_array_size(rows) != mlx.mlx_array_size(ids)) return null;
            } else if (xs[0] != rs[0]) return null;
            return .{ .rows = rs[0], .cols = ws[1], .depth = xs[2], .experts = ws[0] };
        }

        fn mmaBank(sc: *Scope, kernel: K, x: A, map: ?A, bank: *const ds.Bank, ids: A) !?A {
            if (kernel.ctx == null) return null;
            const l = mmaLayout(x, map, bank, ids) orelse return null;
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ l.rows, 1, l.cols }, 3, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divExact(l.cols, 64) * 128, @divTrunc(l.rows + 31, 32) + l.experts - 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", l.depth));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", l.cols));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MAPPED", @intFromBool(map != null)));
            return (try launch(sc, kernel, &.{ x, bank.w, bank.s, ids, map orelse ids }, cfg, 1))[0];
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
                const y = (try mmaBank(sc, m.lossless.?.fp4_mma, x3, rows, &gu, sidx)) orelse try ds.sortedBank(sc, x3, rows, &gu, sidx);
                const inter = @as(usize, @intCast(mlx.getShape(y)[2])) / 2;
                const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.dsv4_swiglu_limit}, &[_]c_int{1}, 1, .float32));
                break :blk try ds.flatKernel(sc, m.moe_act_kernel, &.{ try sc.reshape(y, &.{ ci(n), ci(2 * inter) }), w_sorted, lim }, &.{ ci(n), 1, ci(inter) }, .bfloat16, n * inter, &.{.{ .name = "N", .v = ci(inter) }});
            };
            const dn = (try mmaBank(sc, m.lossless.?.fp4_mma, act, null, &e.down, sidx)) orelse try ds.sortedBank(sc, act, null, &e.down, sidx);
            return .{ .dn = dn, .inv = inv, .topk = k };
        }

        pub fn moeWideNativeHc(sc: *Scope, m: *const Model, ly: *const ds.Layer, x: A, idx: A, wts: A, sh: A, x1: A, sp: *const ds.Split) !?A {
            const rr = (try moeWideRouted(sc, m, ly, x, idx, wts)) orelse return null;
            return try wideReduce1Hc(sc, m, rr.dn, rr.inv, sh, x1, sp, rr.topk);
        }
    };
}
