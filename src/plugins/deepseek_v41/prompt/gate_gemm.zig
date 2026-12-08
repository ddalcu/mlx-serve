//! The wide router's f32 logits as one launch of MLX's fused NAX GEMM body at this machine's tile (the pick on the M5
//! Max).
//!
//! The model's `gateLogits` past the decode width runs `matmul(astype(x, f32), transpose(astype(gate_w, f32)))`,
//! x bf16 [rows, 5,120] and gate_w [384, 5,120] (F16 on the pack): two casts and MLX's NAX matmul (MLX_ENABLE_TF32
//! unset: 1), its regular fused kernel from 1,707 rows (K < 3 max(M, N)), its split K below. This runs the chain as
//! one launch: MLX's fused NAX GEMM kernel at nt (steel/gemm/kernels/steel_gemm_fused_nax.h `gemm`, MLX 0.32.3:
//! kernels/gate_gemm_nt.metal) and its gemm_loop (kernels/gate_gemm_loop.metal: verbatim but A's and B's memory
//! types), reading x and gate_w in their stored types and static_casting each element to float as it loads (the values
//! astype makes, bf16 and f16 alike: no cast passes), the statements of MLX's kernel at this machine's tile (bm 64, bn 128,
//! bk 256, wm 2, wn 4, swizzle 1; MLX's own here is swizzle 2): each simdgroup's tile whole 16-row fragments and N pairs
//! of 16 columns and BK whole SK 32 steps, so every output's k order is MLX's (the 16 x 32 x 16 MMA from k = 0, whatever
//! the tile) and the words are the chain's. Measured (bf16 operands): 0 differing words at 16,383, 4,097 and 2,048 rows; per call 1.773x at 16,383 rows (the chain 2,719 us, the
//! launch 1,536), 1.731x at 4,097 and 1.525x at 2,048. A call is taken only where MLX runs its regular kernel on the NAX
//! path; elsewhere (fewer rows: decode's GEMV and the CED decoder's 128 rows on MLX's split K; no NAX; other shapes or
//! types) the chain. 21 calls a 16K card, every word the chain's; cold prefill +0.65%, new text +0.21%.
//!
//! A whole tile of bf16 x by f16 gate_w skips the fragment loads: each 32-deep K step is one matrix-unit call reading
//! both operands from memory in those types (`header`). Every product is exact in f32 either way, in the same K order.

const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const steel = @import("mlx_steel_sources");

const A = mlx.mlx_array;

const dense = @import("dense_tiles.zig");
pub const Tile = dense.Tile;

/// hgf3u's pick (w-hgf3u-20261103-1359): the widening launch at this tile.
pub const tile: Tile = .{ .bm = 64, .bn = 128, .bk = 256, .wm = 2, .wn = 4, .swz = 1 };
// Both schedules assign a SIMD group 32 rows by 32 columns and advance K in the same 32-element steps.
pub const route32 = dense.Variant.route32.tile().?;

pub var engaged = std.EnumSet(dense.Variant).empty;

pub fn note(v: dense.Variant, m: usize, n: usize, k: usize) void {
    if (engaged.contains(v)) return;
    engaged.insert(v);
    @import("../../../sdk/util/log.zig").info("[dsv41] {s} engaged for M={d} N={d} K={d}\n", .{ @tagName(v), m, n, k });
}

/// Exact by construction: each simdgroup's tile whole 16-row fragments and N pairs (SN a multiple of 32: the MMA's
/// 16 x 32 pairs as MLX's), BK whole SK 32 steps, within 1,024 threads.
pub fn admitted(t: Tile) bool {
    if (t.wm == 0 or t.wn == 0 or t.bm % t.wm != 0 or t.bn % t.wn != 0) return false;
    const sm = t.bm / t.wm;
    const sn = t.bn / t.wn;
    return sm % 16 == 0 and sn % 32 == 0 and t.bk % 32 == 0 and t.bk > 0 and @as(u32, t.wm) * t.wn * 32 <= 1024 and t.swz <= 4;
}

comptime {
    if (!admitted(tile)) @compileError("invalid router tile");
    for (std.enums.values(dense.Variant)) |v| if (v.tile()) |t| {
        if (!admitted(t) or t.bm / t.wm != 32 or t.bn / t.wn != 32) @compileError("invalid dense SIMD tile");
    };
}

pub const mlxRegular = dense.mlxRegular;

fn kept(line: []const u8) bool {
    return !std.mem.startsWith(u8, line, "#pragma once") and !std.mem.startsWith(u8, line, "#include \"mlx/");
}

/// turboexl3's steel.zig `inlined`: `texts` in order, one line at a time, without the include guards and MLX's own
/// includes.
fn inlined(comptime texts: []const []const u8) []const u8 {
    comptime {
        @setEvalBranchQuota(20_000_000);
        var n: usize = 0;
        for (texts) |text| {
            var it = std.mem.splitScalar(u8, text, '\n');
            while (it.next()) |line| {
                if (kept(line)) n += line.len + 1;
            }
        }
        var out: [n]u8 = undefined;
        var at: usize = 0;
        for (texts) |text| {
            var it = std.mem.splitScalar(u8, text, '\n');
            while (it.next()) |line| {
                if (!kept(line)) continue;
                @memcpy(out[at..][0..line.len], line);
                out[at + line.len] = '\n';
                at += line.len + 1;
            }
        }
        const final = out;
        return &final;
    }
}

fn sentinel(comptime s: []const u8) [:0]const u8 {
    comptime {
        var buf: [s.len:0]u8 = undefined;
        @memcpy(buf[0..s.len], s);
        const final = buf;
        return &final;
    }
}

/// pg2's arrangement: MLX's steel NAX headers (the kit's), the loop, then MLX's kernel attribute on the generated
/// definition (`[[kernel]]` becomes `[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]]`); the body's last line
/// undefines the macro, so the explicit instantiation MLX appends keeps its plain `[[kernel]]`.
const frag_header: [:0]const u8 = sentinel(inlined(&.{ steel.defines, steel.type_traits, steel.integral_constant, steel.nax }) ++ "using namespace mlx::steel;\n" ++ kernelSource("plugins/deepseek_v41/kernels/gate_gemm_loop.metal") ++ "\n#define kernel kernel, max_total_threads_per_threadgroup(WM * WN * 32)\n");
/// The shipped launch: a whole tile of bf16 x by f16 gate_w goes to the matrix unit from memory in those types
/// (gate_gemm_loop.metal `DSV41_ROUTER_MEM16`); other types and ragged tiles load fragments as `frag_header` does.
pub const header: [:0]const u8 = sentinel("#define DSV41_ROUTER_MEM16 1\n" ++ frag_header);
const planted_header: [:0]const u8 = sentinel("#define DSV41_ROUTER_MEM16 2\n" ++ frag_header);
/// The bf16 launches load fragments: the memory-fed calls take an f32 MMA only.
pub const dense_header: [:0]const u8 = sentinel("#define DSV41_DENSE_BF16 1\n" ++ frag_header);
pub const body: [:0]const u8 = sentinel(kernelSource("plugins/deepseek_v41/kernels/gate_gemm_nt.metal") ++ "\n#undef kernel\n");
/// MLX_SERVE_DSV41_COMBINE_EPI: the dense launch's body with the prompt MoE's combine after its store
/// (kernels/combine_epi.metal), over `a`, `b`, the routed rows `dn` and their order `inv` (template `TOPK`).
pub const combine_body: [:0]const u8 = sentinel(kernelSource("plugins/deepseek_v41/kernels/gate_gemm_nt.metal") ++ kernelSource("plugins/deepseek_v41/kernels/combine_epi.metal") ++ "\n#undef kernel\n");
pub const combine_ins = [_][*:0]const u8{ "a", "b", "dn", "inv" };

/// `router`'s launch over a header: `.frag` (a test's) loads every operand as a fragment, the words the memory-fed
/// calls must give; `.planted` (a test's control) hands back the memory-fed calls' destination halves swapped.
pub const Arm = enum { shipped, frag, planted };
var kernels: [3]?mlx.mlx_fast_metal_kernel = @splat(null);
const Kind = enum { dense, combine };
var dense_kernels: [2]?mlx.mlx_fast_metal_kernel = @splat(null);

fn kernel(arm: Arm) !mlx.mlx_fast_metal_kernel {
    // MLX caches a custom kernel's library by name: each header needs its own.
    const name: [*:0]const u8, const hdr: [:0]const u8 = switch (arm) {
        .shipped => .{ "dsv41_gate_gemm", header },
        .frag => .{ "dsv41_gate_gemm_frag", frag_header },
        .planted => .{ "dsv41_gate_gemm_planted", planted_header },
    };
    return cached(&kernels[@backingInt(arm)], name, &.{ "a", "b" }, body, hdr);
}

fn denseKernel(kind: Kind) !mlx.mlx_fast_metal_kernel {
    const slot = &dense_kernels[@backingInt(kind)];
    return switch (kind) {
        .dense => cached(slot, "dsv41_dense_gemm", &.{ "a", "b" }, body, dense_header),
        .combine => cached(slot, "dsv41_combine_epi_gemm", &combine_ins, combine_body, dense_header),
    };
}

fn cached(slot: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, ins: []const [*:0]const u8, src: [:0]const u8, hdr: [:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const outs = [_][*:0]const u8{"y"};
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src.ptr, hdr.ptr, true, false);
    if (k.ctx == null) return error.GateGemmKernel;
    slot.* = k;
    return k;
}

/// A type the launch reads and widens to float exactly as astype does (`static_cast<float>`).
fn floatType(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// `a` [M, K] and `b` [N, K] (2-D, K equal, each in a float type of its own): (M, N, K); null otherwise.
fn shapeOf(a: A, b: A) ?[3]u32 {
    if (!floatType(mlx.mlx_array_dtype(a)) or !floatType(mlx.mlx_array_dtype(b))) return null;
    const as_ = mlx.getShape(a);
    const bs = mlx.getShape(b);
    if (as_.len != 2 or bs.len != 2 or as_[1] != bs[1] or as_[0] < 1 or bs[0] < 1 or as_[1] < 1) return null;
    return .{ @intCast(as_[0]), @intCast(bs[0]), @intCast(as_[1]) };
}

/// Regular NAX NT matmul. Each SIMD group accumulates its 32-by-32 tile in f32 and stores it in the MMA dtype.
pub fn launch(s: mlx.mlx_stream, a: A, b: A, mma: mlx.mlx_dtype, t: Tile, mnk: [3]u32) !A {
    return launchWith(s, try if (mma == .bfloat16) denseKernel(.dense) else kernel(.shipped), &.{ a, b }, mma, t, mnk, null);
}

/// MLX_SERVE_DSV41_COMBINE_EPI: the bf16 launch of `a` [M, K] by `b` [N, K] whose store then adds, to each output,
/// the `topk` routed rows of `dn` [M topk, N] that `inv` [M topk] names, as moe_combine.metal adds them to the shared
/// expert's output (kernels/combine_epi.metal): `[M, N]` bf16, the combine's words.
pub fn launchCombine(s: mlx.mlx_stream, a: A, b: A, dn: A, inv: A, t: Tile, mnk: [3]u32, topk: u32) !A {
    return launchWith(s, try denseKernel(.combine), &.{ a, b, dn, inv }, .bfloat16, t, mnk, topk);
}

/// MLX_SERVE_DSV41_COMBINE_EPI's tile: the dense plan's where it serves (`shd1`, `shd2`), else MLX's own pick on the
/// Ultra (`steel_matmul_regular_axpby_nax`: 64 x 128 rows by columns, 128 x 64 where N > M, K step 512). Words do not
/// depend on it.
pub fn combineTile(plan: ?dense.Variant, m: usize, n: usize, k: usize) Tile {
    if (plan) |v| if (v.op() == .shared_down and v.serves(m, n, k)) return v.tile().?;
    return if (n > m) .{ .bm = 128, .bn = 64, .bk = 512, .wm = 4, .wn = 2, .swz = 2 } else .{ .bm = 64, .bn = 128, .bk = 512, .wm = 2, .wn = 4, .swz = 0 };
}

fn launchWith(s: mlx.mlx_stream, kern: mlx.mlx_fast_metal_kernel, ins: []const A, mma: mlx.mlx_dtype, t: Tile, mnk: [3]u32, topk: ?u32) !A {
    const m, const n, const kd = mnk;
    const swz: u32 = @as(u32, 1) << @intCast(t.swz);
    const tiles_m = (m + t.bm - 1) / t.bm;
    const tiles_n = (n + t.bn - 1) / t.bn;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const ys = [_]c_int{ @intCast(m), @intCast(n) };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ys, ys.len, mma));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(tiles_n * swz * 32), @intCast(((tiles_m + swz - 1) / swz) * t.wn), @intCast(t.wm)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, @intCast(t.wn), @intCast(t.wm)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", mma));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TA", mlx.mlx_array_dtype(ins[0])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TB", mlx.mlx_array_dtype(ins[1])));
    if (mma == .float32) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OUT_R", .float32));
    const ints = [_]struct { [*:0]const u8, u32 }{
        .{ "BM", t.bm },                         .{ "BN", t.bn },                         .{ "BK", t.bk },
        .{ "WM", t.wm },                         .{ "WN", t.wn },                         .{ "SWZ", t.swz },
        .{ "AM", @intFromBool(m % t.bm == 0) }, .{ "AN", @intFromBool(n % t.bn == 0) }, .{ "AK", @intFromBool(kd % t.bk == 0) },
    };
    for (ints) |p| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, p[0], @intCast(p[1])));
    if (topk) |kk| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", @intCast(kk)));
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var y = mlx.mlx_array_new();
    mlx.check(mlx.mlx_vector_array_get(&y, ov, 0)) catch |e| {
        _ = mlx.mlx_array_free(y);
        return e;
    };
    return y;
}

/// The router's f32 logits [rows, E] for x [rows, K] by gate_w [E, K] (each in its stored float type: x bf16 and gate_w
/// f16 on the pack) as the launch (lazy, the caller owns them); null where it declines (no NAX, fewer rows than MLX's
/// regular kernel takes, other shapes or types: the chain).
pub fn router(s: mlx.mlx_stream, x: A, w: A, nax: bool) !?A {
    return routerPlanned(s, x, w, nax, null);
}

/// `router` on `arm`'s kernel.
pub fn routerArm(s: mlx.mlx_stream, x: A, w: A, nax: bool, arm: Arm) !?A {
    return routerOn(s, x, w, nax, null, arm);
}

pub fn routerPlanned(s: mlx.mlx_stream, x: A, w: A, nax: bool, plan: ?dense.Variant) !?A {
    return routerOn(s, x, w, nax, plan, .shipped);
}

fn routerOn(s: mlx.mlx_stream, x: A, w: A, nax: bool, plan: ?dense.Variant, arm: Arm) !?A {
    if (!nax or !mlx.streamIsGpu(s)) return null;
    const mnk = shapeOf(x, w) orelse return null;
    if (!mlxRegular(mnk[0], mnk[1], mnk[2])) return null;
    const v = if (mnk[0] >= 1707 and mnk[2] == 5120) plan else null;
    const y = try launchWith(s, try kernel(arm), &.{ x, w }, .float32, if (v) |p| p.tile().? else tile, mnk, null);
    if (v) |p| note(p, mnk[0], mnk[1], mnk[2]);
    return y;
}

test "gate_gemm tiles: MLX's own and the pick are exact by construction; SN must be N pairs, BK whole steps" {
    try std.testing.expect(admitted(tile));
    try std.testing.expect(admitted(.{ .bm = 64, .bn = 128, .bk = 256, .wm = 2, .wn = 4, .swz = 2 }));
    try std.testing.expect(admitted(.{ .bm = 32, .bn = 384, .bk = 256, .wm = 1, .wn = 6, .swz = 2 }));
    try std.testing.expect(!admitted(.{ .bm = 64, .bn = 64, .bk = 256, .wm = 2, .wn = 4, .swz = 2 }));
    try std.testing.expect(!admitted(.{ .bm = 64, .bn = 128, .bk = 48, .wm = 2, .wn = 4, .swz = 2 }));
    try std.testing.expect(!admitted(.{ .bm = 8, .bn = 128, .bk = 256, .wm = 1, .wn = 4, .swz = 2 }));
}

test "gate_gemm: MLX's regular kernel from 1,707 rows at K 5,120 and N 384; its split K below" {
    try std.testing.expect(mlxRegular(16383, 384, 5120));
    try std.testing.expect(mlxRegular(2048, 384, 5120));
    try std.testing.expect(mlxRegular(1707, 384, 5120));
    try std.testing.expect(!mlxRegular(1706, 384, 5120));
    try std.testing.expect(!mlxRegular(128, 384, 5120));
}

test "dsv41 combine epi: the tile is the dense plan's where it serves, else MLX's Ultra pick, each exact by construction" {
    try std.testing.expectEqualDeep(dense.Variant.shd1.tile().?, combineTile(.shd1, 16384, 5120, 1152));
    try std.testing.expectEqualDeep(dense.Variant.shd2.tile().?, combineTile(.shd2, 16384, 5120, 1152));
    try std.testing.expectEqual(@as(u16, 64), combineTile(null, 16384, 5120, 1152).bm);
    try std.testing.expectEqual(@as(u16, 128), combineTile(null, 4096, 5120, 1152).bm);
    // A plan for another projection, or a shape the plan does not serve, keeps MLX's pick.
    try std.testing.expectEqualDeep(combineTile(null, 16384, 5120, 1152), combineTile(.wqb2, 16384, 5120, 1152));
    try std.testing.expectEqualDeep(combineTile(null, 512, 5120, 1152), combineTile(.shd1, 512, 5120, 1152));
    for ([_]usize{ 512, 4096, 16384 }) |m| try std.testing.expect(admitted(combineTile(null, m, 5120, 1152)));
}

test "dsv41 dense route32 increases threadgroup count with the same SIMD tile" {
    try std.testing.expect(admitted(route32));
    try std.testing.expectEqual(tile.bm / tile.wm, route32.bm / route32.wm);
    try std.testing.expectEqual(tile.bn / tile.wn, route32.bn / route32.wn);
    try std.testing.expectEqual(tile.bm * tile.bn, 4 * route32.bm * route32.bn);
}
