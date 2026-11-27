//! Runtime (unfused) LoRA for TEXT projections: one mlx-lm adapter, fixed at server start (`--text-lora`), so every
//! request and the prefix cache see the same weights. The image backends' per-request stack is `lora.zig`.
//!
//! The file is mlx-lm's own: `<prefix>.layers.N.<module>.lora_a` `[in, r]` / `.lora_b` `[r, out]`, the scale from the
//! `adapter_config.json` beside it (`lora_parameters.scale`). A projection computes `y = base(x) + scale·(x·A)·B`,
//! never folded into the base, so a 2-bit pack stays lossless.
//!
//! A Hadamard (Prism) projection reads `xr = H(signs⊙x)`, H the orthonormal block transform, and the fused seams and
//! the GDN decode step often hand it ONLY `xr`. Since `H(signs⊙·)` is orthogonal, `x·a = xr·(H(signs⊙a))`: each
//! column of A is rotated once at load (`build`), and the delta reads the rotated activation every path already has.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../util/log.zig");
const rht = @import("../quant/hadamard/rht.zig");

/// The process's one adapter (`--text-lora`); null = none, and every projection keeps its exact base bytes.
pub const Cli = struct {
    path: ?[]const u8 = null,
    /// The one model the adapter is for (the server's `--model`, symlinks resolved); null = every model must take it.
    target: ?[]const u8 = null,
    /// Set by the plugin that attached it; a load that leaves it false with a path set is refused.
    attached: bool = false,
    /// The delta's arithmetic: `.f32` as mlx-lm's `LoRALinear` (f32 adapter, the delta rounded to the activation
    /// dtype, then added); `.act` with A and scale·B in the activation dtype, one GEMM and one `addmm` per projection.
    math: Math = .act,
};
pub const Math = enum { f32, act };

/// Records the server's `--model` as the adapter's model; false when the path does not resolve.
pub fn setTarget(a: std.mem.Allocator, dir: []const u8) bool {
    var buf: [4096]u8 = undefined;
    const c = canonical(dir, &buf) orelse return false;
    cli().target = a.dupe(u8, c) catch return false;
    return true;
}

/// Does the adapter apply to the model at `dir`? Every other model a server loads stays bare.
pub fn appliesTo(dir: []const u8) bool {
    const c = cli();
    if (c.path == null) return false;
    const t = c.target orelse return true;
    var buf: [4096]u8 = undefined;
    const d = canonical(dir, &buf) orelse return false;
    return std.mem.eql(u8, d, t);
}

fn canonical(path: []const u8, out: *[4096]u8) ?[]const u8 {
    var z: [4096]u8 = undefined;
    if (path.len >= z.len) return null;
    @memcpy(z[0..path.len], path);
    z[path.len] = 0;
    const r = std.c.realpath(@ptrCast(&z), out) orelse return null;
    return std.mem.sliceTo(r, 0);
}

/// Process-wide under `-Dunits` (`sdk/util/shared.zig`): the host's `main` sets it, the plugin unit attaches it.
pub const cli_shared = @import("../util/shared.zig").Shared(Cli, "text_lora_cli", .{});
pub inline fn cli() *Cli {
    return cli_shared.get();
}

/// One projection's adapter, as its forward reads it. `a` is Aᵀ, `[r, in]` contiguous, in the projection's INPUT basis
/// (rotated for a Hadamard projection), read through a transposed view: at one decode row that takes MLX's row GEMV,
/// where A stored `[in, r]` takes its far slower column-reduction GEMV. `b` `[r, out]`, the scale folded in under `.act`.
pub const Pair = struct {
    a: mlx.mlx_array,
    b: mlx.mlx_array,
    scale: f32,
    math: Math,
};

/// `y + scale·(x·a)·b` as a NEW handle in y's dtype; `y` and `x` borrowed. `x` must already be in a's basis.
pub fn apply(y: mlx.mlx_array, x: mlx.mlx_array, p: *const Pair, s: mlx.mlx_stream) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(y);
    var xa = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xa);
    var a_view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_view);
    try mlx.check(mlx.mlx_transpose(&a_view, p.a, s));
    try mlx.check(mlx.mlx_matmul(&xa, x, a_view, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    switch (p.math) {
        .act => try mlx.check(mlx.mlx_addmm(&out, y, xa, p.b, 1.0, 1.0, s)),
        .f32 => {
            var z = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(z);
            try mlx.check(mlx.mlx_matmul(&z, xa, p.b, s));
            const sc = mlx.mlx_array_new_float(p.scale);
            defer _ = mlx.mlx_array_free(sc);
            var zs = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(zs);
            try mlx.check(mlx.mlx_multiply(&zs, z, sc, s));
            var zc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(zc);
            try mlx.check(mlx.mlx_astype(&zc, zs, dt, s));
            try mlx.check(mlx.mlx_add(&out, y, zc, s));
        },
    }
    return out;
}

/// The pair a projection reads from the file's `a_raw` `[in, r]` / `b_raw` `[r, out]` (borrowed): A rotated into the
/// projection's basis when `signs` is set (`H(signs⊙column)`, the same transform its input takes), then both cast as
/// `math` wants. The returned arrays are new handles, evaluated.
pub fn build(a_raw: mlx.mlx_array, b_raw: mlx.mlx_array, signs: ?mlx.mlx_array, block: c_int, scale: f32, math: Math, act: mlx.mlx_dtype, s: mlx.mlx_stream) !Pair {
    var a32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a32);
    try mlx.check(mlx.mlx_astype(&a32, a_raw, .float32, s));
    // Aᵀ `[r, in]`: its rows are A's columns, so a Hadamard projection's rotation runs along `in` as on its input.
    var at = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(at);
    try mlx.check(mlx.mlx_transpose(&at, a32, s));
    var atc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(atc);
    try mlx.check(mlx.mlx_contiguous(&atc, at, false, s));
    var a_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_in);
    if (signs) |sg| {
        const rot = try rht.transform(atc, sg, block, false, s);
        defer _ = mlx.mlx_array_free(rot);
        try mlx.check(mlx.mlx_array_set(&a_in, rot));
    } else try mlx.check(mlx.mlx_array_set(&a_in, atc));
    var out: Pair = .{ .a = mlx.mlx_array_new(), .b = mlx.mlx_array_new(), .scale = scale, .math = math };
    errdefer {
        _ = mlx.mlx_array_free(out.a);
        _ = mlx.mlx_array_free(out.b);
    }
    switch (math) {
        .f32 => {
            try mlx.check(mlx.mlx_array_set(&out.a, a_in));
            try mlx.check(mlx.mlx_astype(&out.b, b_raw, .float32, s));
        },
        .act => {
            try mlx.check(mlx.mlx_astype(&out.a, a_in, act, s));
            var b32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(b32);
            try mlx.check(mlx.mlx_astype(&b32, b_raw, .float32, s));
            const sc = mlx.mlx_array_new_float(scale);
            defer _ = mlx.mlx_array_free(sc);
            var bs = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(bs);
            try mlx.check(mlx.mlx_multiply(&bs, b32, sc, s));
            try mlx.check(mlx.mlx_astype(&out.b, bs, act, s));
            out.scale = 1.0;
        },
    }
    try evalPair(&out);
    return out;
}

fn evalPair(p: *const Pair) !void {
    const arrs = [_]mlx.mlx_array{ p.a, p.b };
    const v = mlx.mlx_vector_array_new_data(&arrs, arrs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_eval(v));
}

/// One pair over a row-joined group (`[p0 | p1 | ...]` along out, part `i` `widths[i]` wide): Aᵀ's ranks stacked,
/// B block-diagonal with zero rows and columns where a part has no adapter, so each part's slice of the joined delta
/// is exactly its own. Null = no part has one. Every pair must share one `math` and `scale`; new handles, evaluated.
pub fn join(parts: []const ?*const Pair, widths: []const c_int, act: mlx.mlx_dtype, s: mlx.mlx_stream) !?Pair {
    std.debug.assert(parts.len == widths.len);
    var first: ?*const Pair = null;
    var total: c_int = 0;
    for (parts, widths) |p, w| {
        total += w;
        const q = p orelse continue;
        if (first) |f| if (f.math != q.math or f.scale != q.scale) return error.TextLoraJoinMismatch;
        if (first == null) first = q;
    }
    const f = first orelse return null;
    const in = mlx.getShape(f.a)[1];
    const bdt: mlx.mlx_dtype = if (f.math == .f32) .float32 else act;
    const av = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(av);
    for (parts) |p| if (p) |q| {
        if (mlx.getShape(q.a)[1] != in) return error.TextLoraShape;
        try mlx.check(mlx.mlx_vector_array_append_value(av, q.a));
    };
    // B: one row band per adapter, each band [r_i, total] = zeros | b_i | zeros.
    const bands = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(bands);
    var at: c_int = 0;
    for (parts, widths) |p, w| {
        defer at += w;
        const q = p orelse continue;
        const r = mlx.getShape(q.a)[0];
        if (mlx.getShape(q.b)[1] != w) return error.TextLoraShape;
        const row = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(row);
        var lo = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lo);
        var hi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(hi);
        if (at > 0) {
            try mlx.check(mlx.mlx_zeros(&lo, &[_]c_int{ r, at }, 2, bdt, s));
            try mlx.check(mlx.mlx_vector_array_append_value(row, lo));
        }
        try mlx.check(mlx.mlx_vector_array_append_value(row, q.b));
        if (total - at - w > 0) {
            try mlx.check(mlx.mlx_zeros(&hi, &[_]c_int{ r, total - at - w }, 2, bdt, s));
            try mlx.check(mlx.mlx_vector_array_append_value(row, hi));
        }
        var band = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(band);
        try mlx.check(mlx.mlx_concatenate_axis(&band, row, 1, s));
        try mlx.check(mlx.mlx_vector_array_append_value(bands, band));
    }
    var out: Pair = .{ .a = mlx.mlx_array_new(), .b = mlx.mlx_array_new(), .scale = f.scale, .math = f.math };
    errdefer {
        _ = mlx.mlx_array_free(out.a);
        _ = mlx.mlx_array_free(out.b);
    }
    try mlx.check(mlx.mlx_concatenate_axis(&out.a, av, 0, s));
    try mlx.check(mlx.mlx_concatenate_axis(&out.b, bands, 0, s));
    try evalPair(&out);
    return out;
}

/// A loaded adapter file: its tensors by name, the scale, and how many tensors a model has taken.
pub const Adapter = struct {
    tensors: mlx.mlx_map_string_to_array,
    scale: f32,
    rank: u32,
    total: usize,
    taken: usize = 0,

    /// `path` is the `.safetensors` file or the directory holding `adapters.safetensors`; `adapter_config.json` sits
    /// beside it either way.
    pub fn open(a: std.mem.Allocator, path: []const u8) !Adapter {
        const is_file = std.mem.endsWith(u8, path, ".safetensors");
        const dir = if (is_file) (std.fs.path.dirname(path) orelse ".") else path;
        const file = if (is_file) try a.dupeSentinel(u8, path, 0) else try std.fmt.allocPrintSentinel(a, "{s}/adapters.safetensors", .{path}, 0);
        defer a.free(file);
        const cfg_path = try std.fmt.allocPrintSentinel(a, "{s}/adapter_config.json", .{dir}, 0);
        defer a.free(cfg_path);
        const cfg = try readSmall(a, cfg_path);
        defer a.free(cfg);
        const lp = try parseConfig(a, cfg);

        var tensors = mlx.mlx_map_string_to_array_new();
        errdefer _ = mlx.mlx_map_string_to_array_free(tensors);
        var meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        // The file reads on the load stream (a GPU stream cannot run `Load`).
        const ls = mlx.weightLoadStream();
        defer _ = mlx.mlx_stream_free(ls);
        try mlx.check(mlx.mlx_load_safetensors(&tensors, &meta, file, ls));
        var total: usize = 0;
        const it = mlx.mlx_map_string_to_array_iterator_new(tensors);
        defer _ = mlx.mlx_map_string_to_array_iterator_free(it);
        while (true) {
            var key: ?[*:0]const u8 = null;
            var v = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v);
            if (mlx.mlx_map_string_to_array_iterator_next(&key, &v, it) != 0 or key == null) break;
            total += 1;
        }
        log.info("[text-lora] {s}: {d} tensors, rank {d}, scale {d}\n", .{ file, total, lp.rank, lp.scale });
        return .{ .tensors = tensors, .scale = lp.scale, .rank = lp.rank, .total = total };
    }

    /// Every tensor of the file found its projection; else the load fails, never a silently unadapted layer.
    pub fn finish(self: *const Adapter, path: []const u8) !void {
        if (self.taken == self.total) return;
        log.err("[text-lora] {s}: {d} of {d} tensors name no projection of this pack\n", .{ path, self.total - self.taken, self.total });
        return error.TextLoraUnmatched;
    }

    pub fn close(self: *Adapter) void {
        _ = mlx.mlx_map_string_to_array_free(self.tensors);
    }

    /// The `.lora_a` / `.lora_b` pair for `module` (e.g. `language_model.model.layers.3.self_attn.q_proj`), new
    /// handles; null = the file has neither. One without the other is an error.
    pub fn take(self: *Adapter, module: []const u8) !?[2]mlx.mlx_array {
        var nb: [256]u8 = undefined;
        const ka = try keyZ(&nb, module, ".lora_a");
        var a = mlx.mlx_array_new();
        const ha = mlx.mlx_map_string_to_array_get(&a, self.tensors, ka.ptr) == 0 and a.ctx != null;
        var nb2: [256]u8 = undefined;
        const kb = try keyZ(&nb2, module, ".lora_b");
        var b = mlx.mlx_array_new();
        const hb = mlx.mlx_map_string_to_array_get(&b, self.tensors, kb.ptr) == 0 and b.ctx != null;
        if (!ha and !hb) {
            _ = mlx.mlx_array_free(a);
            _ = mlx.mlx_array_free(b);
            return null;
        }
        if (!ha or !hb) {
            _ = mlx.mlx_array_free(a);
            _ = mlx.mlx_array_free(b);
            log.err("[text-lora] {s}: lora_a and lora_b must come together\n", .{module});
            return error.TextLoraHalfPair;
        }
        self.taken += 2;
        return .{ a, b };
    }
};

fn keyZ(buf: []u8, module: []const u8, suffix: []const u8) ![:0]const u8 {
    const t = try std.fmt.bufPrint(buf, "{s}{s}\x00", .{ module, suffix });
    return t[0 .. t.len - 1 :0];
}

/// Does the file's pair (A `[in, r]`, B `[r, out]`) fit a projection reading `in` and writing `out`?
pub fn fits(a: mlx.mlx_array, b: mlx.mlx_array, in: c_int, out: c_int) bool {
    const ash = mlx.getShape(a);
    const bsh = mlx.getShape(b);
    return ash.len == 2 and bsh.len == 2 and ash[0] == in and bsh[0] == ash[1] and bsh[1] == out;
}

const LoraParams = struct { scale: f32, rank: u32 };

fn parseConfig(a: std.mem.Allocator, text: []const u8) !LoraParams {
    const P = struct {
        fine_tune_type: ?[]const u8 = null,
        lora_parameters: ?struct { rank: ?u32 = null, scale: ?f32 = null } = null,
    };
    const parsed = std.json.parseFromSlice(P, a, text, .{ .ignore_unknown_fields = true }) catch return error.TextLoraBadConfig;
    defer parsed.deinit();
    if (parsed.value.fine_tune_type) |t| if (!std.mem.eql(u8, t, "lora")) {
        log.err("[text-lora] fine_tune_type '{s}' is not served (lora only)\n", .{t});
        return error.TextLoraBadConfig;
    };
    const lp = parsed.value.lora_parameters orelse return error.TextLoraBadConfig;
    return .{ .scale = lp.scale orelse return error.TextLoraBadConfig, .rank = lp.rank orelse 0 };
}

fn readSmall(a: std.mem.Allocator, path: [:0]const u8) ![]u8 {
    const f = std.c.fopen(path.ptr, "rb") orelse {
        log.err("[text-lora] cannot open {s}\n", .{path});
        return error.TextLoraNoConfig;
    };
    defer _ = std.c.fclose(f);
    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(a);
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = std.c.fread(&buf, 1, buf.len, f);
        if (n == 0) break;
        try list.appendSlice(a, buf[0..n]);
        if (list.items.len > 1 << 20) return error.TextLoraBadConfig;
    }
    return list.toOwnedSlice(a);
}

// ── tests ──

const testing = std.testing;

fn arr(buf: []const f32, shape: []const c_int) mlx.mlx_array {
    return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
}

fn toF32(a: mlx.mlx_array, out: []f32, s: mlx.mlx_stream) !void {
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_astype(&c, a, .float32, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const p = mlx.mlx_array_data_float32(c).?;
    @memcpy(out, p[0..out.len]);
}

test "text_lora: the adapter config's scale and rank, and a non-lora type refused" {
    const p = try parseConfig(testing.allocator, "{\"fine_tune_type\":\"lora\",\"lora_parameters\":{\"rank\":16,\"scale\":20.0,\"keys\":[\"q\"]}}");
    try testing.expectEqual(@as(f32, 20.0), p.scale);
    try testing.expectEqual(@as(u32, 16), p.rank);
    try testing.expectError(error.TextLoraBadConfig, parseConfig(testing.allocator, "{\"fine_tune_type\":\"dora\",\"lora_parameters\":{\"scale\":2}}"));
    try testing.expectError(error.TextLoraBadConfig, parseConfig(testing.allocator, "{\"lora_parameters\":{\"rank\":8}}"));
}

test "text_lora: a pre-rotated A reads the rotated activation as the plain A reads x (f32 and activation math)" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const in: usize = 2048;
    const r: usize = 4;
    const out: usize = 24;
    const rows: usize = 3;
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    var xb: [rows * in]f32 = undefined;
    for (&xb) |*v| v.* = rnd.floatNorm(f32);
    var ab: [in * r]f32 = undefined;
    for (&ab) |*v| v.* = rnd.floatNorm(f32) * 0.02;
    var bb: [r * out]f32 = undefined;
    for (&bb) |*v| v.* = rnd.floatNorm(f32) * 0.02;
    var sb: [in]f32 = undefined;
    for (&sb) |*v| v.* = if (rnd.boolean()) 1.0 else -1.0;
    const x = arr(&xb, &.{ 1, @intCast(rows), @intCast(in) });
    defer _ = mlx.mlx_array_free(x);
    const a_raw = arr(&ab, &.{ @intCast(in), @intCast(r) });
    defer _ = mlx.mlx_array_free(a_raw);
    const b_raw = arr(&bb, &.{ @intCast(r), @intCast(out) });
    defer _ = mlx.mlx_array_free(b_raw);
    const signs = arr(&sb, &.{@intCast(in)});
    defer _ = mlx.mlx_array_free(signs);
    const scale: f32 = 20.0;
    // Dense reference on the host: scale * (x·A)·B.
    var want: [rows * out]f32 = @splat(0);
    for (0..rows) |i| {
        var h: [r]f32 = @splat(0);
        for (0..r) |k| for (0..in) |j| {
            h[k] += xb[i * in + j] * ab[j * r + k];
        };
        for (0..out) |o| for (0..r) |k| {
            want[i * out + o] += scale * h[k] * bb[k * out + o];
        };
    }
    const xr = try rht.transform(x, signs, 1024, false, s);
    defer _ = mlx.mlx_array_free(xr);
    const zero_buf: [rows * out]f32 = @splat(0);
    inline for (.{ Math.f32, Math.act }) |math| {
        const p = try build(a_raw, b_raw, signs, 1024, scale, math, .float32, s);
        defer {
            _ = mlx.mlx_array_free(p.a);
            _ = mlx.mlx_array_free(p.b);
        }
        const y0 = arr(&zero_buf, &.{ 1, @intCast(rows), @intCast(out) });
        defer _ = mlx.mlx_array_free(y0);
        const y = try apply(y0, xr, &p, s);
        defer _ = mlx.mlx_array_free(y);
        var got: [rows * out]f32 = undefined;
        try toF32(y, &got, s);
        for (got, want) |g, w| try testing.expectApproxEqAbs(w, g, 2e-3 + 1e-3 * @abs(w));
        // And the unrotated pair on x is the same delta: the rotation is the only difference.
        const pu = try build(a_raw, b_raw, null, 1024, scale, math, .float32, s);
        defer {
            _ = mlx.mlx_array_free(pu.a);
            _ = mlx.mlx_array_free(pu.b);
        }
        const yu = try apply(y0, x, &pu, s);
        defer _ = mlx.mlx_array_free(yu);
        var gu: [rows * out]f32 = undefined;
        try toF32(yu, &gu, s);
        for (gu, want) |g, w| try testing.expectApproxEqAbs(w, g, 2e-3 + 1e-3 * @abs(w));
    }
}

test "text_lora: a joined group's delta slices into each part's own delta, zeros where a part has none" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const in: usize = 64;
    const widths = [_]c_int{ 8, 4, 2, 6 };
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    var xb: [2 * in]f32 = undefined;
    for (&xb) |*v| v.* = rnd.floatNorm(f32);
    const x = arr(&xb, &.{ 1, 2, @intCast(in) });
    defer _ = mlx.mlx_array_free(x);
    var pairs: [2]Pair = undefined;
    var bufs: [2][2][in * 8]f32 = undefined;
    for (&pairs, 0..) |*p, k| {
        const w: usize = @intCast(widths[k * 3]); // parts 0 and 3 carry adapters
        for (&bufs[k][0]) |*v| v.* = rnd.floatNorm(f32) * 0.1;
        for (&bufs[k][1]) |*v| v.* = rnd.floatNorm(f32) * 0.1;
        const ar = arr(bufs[k][0][0 .. in * 3], &.{ @intCast(in), 3 });
        defer _ = mlx.mlx_array_free(ar);
        const br = arr(bufs[k][1][0 .. 3 * w], &.{ 3, @intCast(w) });
        defer _ = mlx.mlx_array_free(br);
        p.* = try build(ar, br, null, 0, 2.0, .f32, .float32, s);
    }
    defer for (&pairs) |*p| {
        _ = mlx.mlx_array_free(p.a);
        _ = mlx.mlx_array_free(p.b);
    };
    const j = (try join(&.{ &pairs[0], null, null, &pairs[1] }, &widths, .float32, s)).?;
    defer {
        _ = mlx.mlx_array_free(j.a);
        _ = mlx.mlx_array_free(j.b);
    }
    const zeros20: [2 * 20]f32 = @splat(0);
    const y0 = arr(&zeros20, &.{ 1, 2, 20 });
    defer _ = mlx.mlx_array_free(y0);
    const yj = try apply(y0, x, &j, s);
    defer _ = mlx.mlx_array_free(yj);
    var got: [2 * 20]f32 = undefined;
    try toF32(yj, &got, s);
    var own: [2][2 * 8]f32 = undefined;
    for (&pairs, 0..) |*p, k| {
        const w: usize = @intCast(widths[k * 3]);
        const zb: [2 * 8]f32 = @splat(0);
        const z = arr(zb[0 .. 2 * w], &.{ 1, 2, @intCast(w) });
        defer _ = mlx.mlx_array_free(z);
        const y = try apply(z, x, p, s);
        defer _ = mlx.mlx_array_free(y);
        try toF32(y, own[k][0 .. 2 * w], s);
    }
    for (0..2) |row| {
        const g = got[row * 20 ..][0..20];
        for (0..8) |c| try testing.expectApproxEqAbs(own[0][row * 8 + c], g[c], 1e-5);
        for (8..14) |c| try testing.expectEqual(@as(f32, 0), g[c]);
        for (0..6) |c| try testing.expectApproxEqAbs(own[1][row * 6 + c], g[14 + c], 1e-5);
    }
    try testing.expect((try join(&.{ null, null }, widths[0..2], .float32, s)) == null);
}

test "text_lora: a half pair, a stray tensor and a wrong shape are each refused, never served unadapted" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const zeros: [64 * 8]f32 = @splat(0);
    const m = "language_model.model.layers.0.self_attn.q_proj";
    var ad: Adapter = .{ .tensors = mlx.mlx_map_string_to_array_new(), .scale = 20, .rank = 4, .total = 0 };
    defer ad.close();
    const entries = [_]struct { key: [*:0]const u8, shape: [2]c_int }{
        .{ .key = m ++ ".lora_a", .shape = .{ 64, 4 } },
        .{ .key = m ++ ".lora_b", .shape = .{ 4, 32 } },
        .{ .key = "language_model.model.layers.0.self_attn.k_proj.lora_a", .shape = .{ 64, 4 } }, // its B is missing
        .{ .key = "language_model.model.layers.9.mlp.stray.lora_a", .shape = .{ 64, 4 } }, // no projection takes it
    };
    for (entries) |e| {
        const t = arr(zeros[0..@intCast(e.shape[0] * e.shape[1])], &e.shape);
        defer _ = mlx.mlx_array_free(t);
        try mlx.check(mlx.mlx_map_string_to_array_insert(ad.tensors, e.key, t));
        ad.total += 1;
    }
    const q = (try ad.take(m)).?;
    defer for (q) |t| {
        _ = mlx.mlx_array_free(t);
    };
    try testing.expect(fits(q[0], q[1], 64, 32));
    try testing.expect(!fits(q[0], q[1], 64, 33)); // B too narrow for the projection
    try testing.expect(!fits(q[0], q[1], 128, 32)); // A reads the wrong width
    try testing.expect(!fits(q[1], q[0], 64, 32)); // A and B swapped
    try testing.expectError(error.TextLoraHalfPair, ad.take("language_model.model.layers.0.self_attn.k_proj"));
    try testing.expect((try ad.take("language_model.model.layers.0.self_attn.v_proj")) == null);
    try testing.expectError(error.TextLoraUnmatched, ad.finish("test"));
}
