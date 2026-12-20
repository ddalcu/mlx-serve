//! CUDA reductions for independently positioned Qwen4 requests.
const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const source = @import("../../mlx/kernels.zig").source;
const cuda = @import("../../sdk/blocks/cuda_launch.zig");
const Trunk = @import("trunk.zig").Trunk;
const Array = mlx.mlx_array;

pub const dot_kernel: cuda.Kernel = .{
    .name = "msv_qwen4_row_dot",
    .body = source("plugins/qwen4_exp/kernels/row_dot.cu"),
    .header = "#include \"mlx/backend/cuda/device/row_dot_ops.cuh\"\n",
    .inputs = &.{ "x", "weight" },
    .outputs = &.{"out"},
};

pub const rope_kernel: cuda.Kernel = .{
    .name = "msv_qwen4_row_rope",
    .body = source("plugins/qwen4_exp/kernels/row_rope.cu"),
    .inputs = &.{ "x", "pos" },
    .outputs = &.{"out"},
};

pub const Plan = struct { width: c_int = 0, cols: c_int = 0, threads: ?c_int = null, prompt: c_int = 0, split: bool = false };
const Role = enum { router, shared_gate, injection };

fn probe(g: *ops.Graph, markers: []const f32, m: c_int, k: c_int, n: c_int) ![*]const f32 {
    const x = try g.astype(try g.fromSlice(f32, markers, &.{ m, k }), .bfloat16);
    const w = try g.transpose(try g.ones(&.{ n, k }, .bfloat16), &.{ 1, 0 });
    const result = try g.astype(try g.matmul(x, w), .float32);
    try ops.eval(result);
    return mlx.mlx_array_data_float32(result) orelse error.NoData;
}

/// Detect 16 BF16 partial sums in the solo HC projection. At each split,
/// 257 rounds to 256 before the subtraction. A midpoint must still return one.
fn hcSplits(plan: *Plan, g: *ops.Graph, m: c_int) !bool {
    if (plan.prompt == m) return plan.split;
    const markers = try g.a.alloc(f32, @intCast(m * 8192));
    defer g.a.free(markers);
    @memset(markers, 0);
    for (1..17) |i| {
        const p = (i - 1) * 8192 + (if (i == 16) 256 else i * 512);
        markers[p - 16] = 256;
        markers[p - 8] = 1;
        markers[p] = -256;
    }
    const v = try probe(g, markers, m, 8192, 4);
    plan.prompt = m;
    plan.split = std.mem.allEqual(f32, v[0..60], 0) and v[60] == 1;
    return plan.split;
}

/// Measure the device-dependent lane stride once per projection. Each warp reads
/// 32 vectors of eight BF16 values. Warp zero loses its markers to cancellation.
/// For W marked warp spans and P warps per output the surviving sum is W - W/P.
fn soloThreads(plan: *Plan, g: *ops.Graph, k: c_int, n: c_int) !?c_int {
    if (plan.width == k and plan.cols == n) return plan.threads;
    const span = 32 * 8;
    var spans: usize = 1;
    while (spans < 8 and spans * 2 * span <= k) spans *= 2;
    const markers = try g.a.alloc(f32, @intCast(k));
    defer g.a.free(markers);
    @memset(markers, 0);
    markers[0] = 0x1p40;
    markers[8] = -0x1p40;
    for (1..spans) |i| markers[i * span] = 1;
    const observed = (try probe(g, markers, 1, k, n))[0];
    plan.width = k;
    plan.cols = n;
    plan.threads = null;
    var p: usize = 1;
    while (p <= spans) : (p *= 2) {
        if (observed == @as(f32, @floatFromInt(spans - spans / p))) plan.threads = @intCast(32 * p);
    }
    return plan.threads;
}

pub fn dot(comptime role: Role, t: *Trunk, x: Array, w: Array, scales: Array) !?Array {
    if (!cuda.enabled(t.s)) return null;
    const xs = mlx.getShape(x);
    if (xs.len == 3 and xs[0] == 1 and (t.cuda_prompts.len == 0 or scales.ctx != null)) return null;
    const name = switch (role) {
        .router => "Qwen4 router",
        .shared_gate => "Qwen4 shared gate",
        .injection => "Qwen4 HC injection",
    };
    if (scales.ctx != null or mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16)
        return cuda.decline(name, "requires dense BF16 inputs and weights");
    const ws = mlx.getShape(w);
    if (xs.len != 3 or xs[0] <= 0 or xs[1] <= 0 or ws.len != 2 or xs[2] != ws[0] or ws[1] <= 0)
        return cuda.decline(name, "expected [batch, tokens, K] and [K, N]");
    const k = ws[0];
    const n = ws[1];
    if (k < 2 * 32 * 8 or @rem(k, 8) != 0) return cuda.decline(name, "K needs two full warps and whole BF16 vectors");
    if (mlx.mlx_array_size(x) / @as(usize, @intCast(k)) > @as(usize, std.math.maxInt(c_int)) / 256 / @as(usize, @intCast(n)))
        return cuda.decline(name, "output exceeds the CUDA grid");
    var g = ops.Graph.init(t.allocator, t.s);
    defer g.deinit();
    const plan = &t.cuda_dot_plans[@backingInt(role)];
    if (xs[0] == 1) {
        const m = t.cuda_prompts[0];
        if (role == .injection and k == 8192 and n == 4 and m >= 17 and m <= 8192 and t.cuda_prompts.len > 1 and
            std.mem.allEqual(c_int, t.cuda_prompts, m) and try hcSplits(plan, &g, m))
        {
            const a = try g.transpose(try g.reshape(x, &.{ -1, 16, 512 }), &.{ 1, 0, 2 });
            const b = try g.reshape(w, &.{ 16, 512, 4 });
            const partials = try g.astype(try g.matmul(a, b), .float32);
            return g.escape(try g.astype(try g.sum(partials, 0, true), .bfloat16));
        }
        // Unrecognized split-K orders require the original matrix geometry.
        var parts: [@import("../../engines/mlx/batched/layered.zig").MAX_BATCH_ROWS]Array = undefined;
        var start: c_int = 0;
        for (t.cuda_prompts, 0..) |len, i| {
            parts[i] = try g.matmul(try g.sliceAxis(x, 1, start, start + len), w);
            start += len;
        }
        return g.escape(try g.concat(parts[0..t.cuda_prompts.len], 1));
    }
    const threads = try soloThreads(plan, &g, k, n) orelse return cuda.decline(name, "unknown solo reduction");
    const y = try cuda.launchGraph(&g, dot_kernel, .{ x, try g.transpose(w, &.{ 1, 0 }) }, .{
        .{ .shape = &.{ xs[0], xs[1], n }, .dtype = .bfloat16 },
    }, .{ xs[0] * xs[1] * n * threads, 1, 1 }, .{ threads, 1, 1 }, &.{}, "[cuda] Qwen4 row dots engaged\n", .{});
    return g.escape(y[0]);
}

pub fn rotate(t: *const Trunk, x: Array, dims: c_int, base: mlx.mlx_optional_float, pos: Array) !?Array {
    if (!cuda.enabled(t.s)) return null;
    const name = "Qwen4 per-row RoPE";
    const xs = mlx.getShape(x);
    const offsets = mlx.getShape(pos);
    if (xs.len != 4 or xs[0] <= 0 or xs[1] <= 0 or xs[2] != 1 or mlx.mlx_array_dtype(x) != .bfloat16)
        return cuda.decline(name, "requires BF16 [batch, heads, 1, width]");
    if (offsets.len != 1 or offsets[0] != xs[0] or mlx.mlx_array_dtype(pos) != .int32)
        return cuda.decline(name, "requires one int32 offset per slot");
    if (!base.has_value or !(base.value > 0) or !std.math.isFinite(base.value))
        return cuda.decline(name, "requires a positive scalar base");
    if (dims <= 0 or dims > xs[3] or @rem(dims, 2) != 0 or @rem(xs[3], 2) != 0 or mlx.mlx_array_size(x) > std.math.maxInt(c_int))
        return cuda.decline(name, "invalid rotary span or head width");
    var g = ops.Graph.init(t.allocator, t.s);
    defer g.deinit();
    const y = try cuda.launchGraph(&g, rope_kernel, .{ x, pos }, .{
        .{ .shape = xs, .dtype = .bfloat16 },
    }, .{ @intCast(mlx.mlx_array_size(x) / 2), 1, 1 }, .{ 256, 1, 1 }, &.{
        .{ "D", xs[3] }, .{ "HALF", @divExact(dims, 2) }, .{ "LOG_BASE", @bitCast(@log2(base.value)) },
    }, "[cuda] Qwen4 per-row RoPE engaged\n", .{});
    return g.escape(y[0]);
}

pub const affine_kernel: cuda.Kernel = .{
    .name = "msv_qwen4_row_affine",
    .body = source("plugins/qwen4_exp/kernels/row_affine.cu"),
    .header = source("kernels/moe/moe_prefill_cuda_header.cu"),
    .inputs = &.{ "x", "weight", "scales", "bias", "ids" },
    .outputs = &.{"out"},
};

/// Mirror the sorted MLX gather's matrix threshold on the original assignment count.
pub fn expertMatrix(rows: c_int, experts: c_int) bool {
    return rows >= 16 and experts > 0 and @divTrunc(rows, experts) >= 4;
}

pub fn affine(g: *ops.Graph, x: Array, w: Array, sc: Array, bi: Array, ids: ?Array, bits: u32, group: u32) !?Array {
    if (!cuda.enabled(g.s)) return null;
    const name = "Qwen4 affine rows";
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    if (xs.len != 3 or xs[1] != 1 or xs[0] <= 0 or ws.len != 2 + @as(usize, @intFromBool(ids != null)) or ws[0] <= 0 or sc.ctx == null or bi.ctx == null)
        return cuda.decline(name, "expected [rows, 1, K] and an affine matrix or bank");
    if ((bits != 4 and bits != 6 and bits != 8) or (group != 32 and group != 64 and group != 128))
        return cuda.decline(name, "requires 4, 6 or 8 bits in groups of 32, 64 or 128");
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(sc) != .bfloat16 or mlx.mlx_array_dtype(bi) != .bfloat16)
        return cuda.decline(name, "requires BF16 data and uint32 codes");
    const k = xs[2];
    const n = ws[ws.len - 2];
    // A single warp span needs no loop-carried sums, leaving room for more columns.
    const cols: c_int = if (ids == null) 1 else if (k == 32 * 16) 4 else 2;
    if (ids) |indices| {
        if (bits != 4 or @rem(n, cols * 4) != 0 or ws[0] > 65535 or mlx.mlx_array_dtype(indices) != .uint32 or !std.mem.eql(c_int, mlx.getShape(indices), &.{xs[0]}))
            return cuda.decline(name, "expected sorted uint32 assignments and whole four-bit column tiles");
    }
    const ss = mlx.getShape(sc);
    const gs: c_int = @intCast(group);
    if (k <= 0 or @rem(k, if (bits == 4) @as(c_int, 512) else 256) != 0 or @as(i64, ws[ws.len - 1]) * 32 != @as(i64, k) * bits or
        ss.len != ws.len or !std.mem.eql(c_int, ss[0 .. ss.len - 1], ws[0 .. ws.len - 1]) or ss[ss.len - 1] != @divExact(k, gs) or !std.mem.eql(c_int, mlx.getShape(bi), ss))
        return cuda.decline(name, "incomplete warp or inconsistent packed widths");
    const grouped = ids != null and expertMatrix(xs[0], ws[0]);
    const tile: c_int = if (grouped and cols == 2) 6 else if (bits == 4) 4 else 8;
    if (n <= 0 or n > (std.math.maxInt(c_int) - 127) / 32 or xs[0] > tile * 65535 or @as(i64, xs[0]) * @max(n, k) > std.math.maxInt(c_int))
        return cuda.decline(name, "matrix exceeds grid or indexing limit");
    const grid = [3]c_int{ n * @divExact(32, cols), if (grouped) ws[0] else @divTrunc(xs[0] + tile - 1, tile), 1 };
    const y = try cuda.launchGraph(g, affine_kernel, .{ x, w, sc, bi, ids orelse w }, .{
        .{ .shape = &.{ xs[0], 1, n }, .dtype = .bfloat16 },
    }, grid, .{ 128, 1, 1 }, &.{
        .{ "K", k }, .{ "GROUP", gs }, .{ "BITS", @intCast(bits) }, .{ "TILE", tile }, .{ "EXPERT_N", if (ids != null) n else 0 }, .{ "COLS", cols }, .{ "GROUPED", @intFromBool(grouped) },
    }, "[cuda] Qwen4 affine rows engaged\n", .{});
    return y[0];
}

/// Only the bounded HC and GDN launches split along B. Rejoin their outputs before
/// the next operation so attention, route selection and rollback see the full group.
pub fn Parts(comptime T: type) type {
    return struct {
        const max = @import("../../engines/mlx/batched/layered.zig").MAX_BATCH_ROWS;
        items: [max]T = undefined,
        len: usize = 0,

        pub fn deinit(self: *@This()) void {
            for (self.items[0..self.len]) |part| inline for (@typeInfo(T).@"struct".field_names) |f| {
                const x = @field(part, f);
                if (x.ctx != null) _ = mlx.mlx_array_free(x);
            };
        }

        pub fn add(self: *@This(), part: T) void {
            self.items[self.len] = part;
            self.len += 1;
        }

        pub fn join(self: *@This(), g: *ops.Graph) !?T {
            var out: T = undefined;
            var col: [max]Array = undefined;
            inline for (@typeInfo(T).@"struct".field_names) |f| {
                for (self.items[0..self.len], 0..) |item, i| col[i] = @field(item, f);
                @field(out, f) = if (col[0].ctx == null) .{} else try g.concat(col[0..self.len], 0);
            }
            inline for (@typeInfo(T).@"struct".field_names) |f| {
                const x = &@field(out, f);
                if (x.ctx != null) x.* = g.escape(x.*);
            }
            return out;
        }
    };
}

pub const head_kernel: cuda.Kernel = .{
    .name = "msv_qwen4_prompt_head",
    .body = source("plugins/qwen4_exp/kernels/prompt_head.cu"),
    .header = source("kernels/qmm/qmv_cuda_header.cu"),
    .inputs = &.{ "x", "weight", "scales", "bias" },
    .outputs = affine_kernel.outputs,
};

fn declineHead(comptime reason: []const u8) bool {
    _ = cuda.decline("Qwen4 prompt head", reason);
    return false;
}

/// Check before dropping the other prompt states. A different layout needs the full sequence.
pub fn canProjectLast(x: Array, w: Array, sc: Array, bi: Array, bits: u32, group: u32) bool {
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    if (bits != 6 or (group != 32 and group != 64 and group != 128) or sc.ctx == null or bi.ctx == null)
        return declineHead("requires affine six-bit groups of 32, 64 or 128");
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(sc) != .bfloat16 or mlx.mlx_array_dtype(bi) != .bfloat16)
        return declineHead("requires BF16 data and uint32 codes");
    if (xs.len != 3 or xs[0] != 1 or xs[1] < 1 or xs[1] > 65535 * 8 or ws.len != 2 or ws[0] <= 0 or @rem(ws[0], 16) != 0)
        return declineHead("requires [1, slots, K] and whole tiles of 16 words");
    const gs: c_int = @intCast(group);
    const n = ws[0];
    const k = xs[2];
    if (k <= 0 or @rem(k, gs) != 0 or @as(i64, ws[1]) * 32 != @as(i64, k) * 6 or @as(i64, @max(2, xs[1])) * @max(n, k) > std.math.maxInt(c_int) or
        !std.mem.eql(c_int, mlx.getShape(sc), &.{ n, @divExact(k, gs) }) or !std.mem.eql(c_int, mlx.getShape(bi), mlx.getShape(sc)))
        return declineHead("inconsistent or oversized matrix");
    return true;
}

pub fn promptHead(g: *ops.Graph, x: Array, w: Array, sc: Array, bi: Array, bits: u32, group: u32) !?Array {
    if (!cuda.enabled(g.s) or !canProjectLast(x, w, sc, bi, bits, group)) return null;
    const xs = mlx.getShape(x);
    const n = mlx.getShape(w)[0];
    const gs: c_int = @intCast(group);
    const y = try cuda.launchGraph(g, head_kernel, .{ x, w, sc, bi }, .{
        .{ .shape = &.{ 1, xs[1], n }, .dtype = .bfloat16 },
    }, .{ n * 2, @divTrunc(xs[1] + 7, 8), 1 }, .{ 128, 1, 1 }, &.{.{ "GROUP", gs }}, "[cuda] Qwen4 prompt head engaged\n", .{});
    return y[0];
}
