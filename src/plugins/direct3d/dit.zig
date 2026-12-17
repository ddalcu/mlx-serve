//! Direct3D-V3's denoiser (DreamTechAI/Direct3D-V3 `SparseDiT` + `PixelAttentionDecoder`): x0 prediction of the
//! signed distance in the 8^3 voxel patches near a coarse surface, one token per patch. Self attention runs inside 3D
//! windows, half the heads on the plain grid and half on the grid shifted by half a window, RoPE over the patch
//! coordinates applied before the q/k RMS norms; cross attention reads four DINOv3 layers; U-ViT skips. The decoder
//! turns each token back into its 512 voxels through a compact window attention and a per-voxel MLP.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const scope_mod = @import("../../mlx/scope.zig");
const resident = @import("../../sdk/weights/resident.zig");
const timestep = @import("../../sdk/blocks/dit/timestep.zig");

const S = mlx.mlx_stream;
const A = mlx.mlx_array;
const Scope = scope_mod.Scope;
const Linear = scope_mod.Linear;
const Weights = resident.Weights;

const EPS: f32 = 1e-6;
const ROPE_THETA: f32 = 10000;
/// Decoder rows per pass: its per-voxel modulation is `512 * 6 * C` wide per token.
const DEC_CHUNK: usize = 8192;

/// One stage's `denoiser` config.
pub const Cfg = struct {
    hidden: u32 = 1536,
    context: u32 = 5120,
    depth: u32,
    heads: u32 = 16,
    patch: u32 = 8,
    dec_hidden: u32,
    dec_blocks: u32 = 2,
    window: u32,
    shift: u32,
    time_factor: f32 = 1000,

    pub fn headDim(self: Cfg) u32 {
        return self.hidden / self.heads;
    }

    pub fn voxels(self: Cfg) u32 {
        return self.patch * self.patch * self.patch;
    }
};

// ── windows and rotary tables (host) ──────────────────────────────────────────

/// The tokens grouped by window, windows in the reference's order (batch, x, y, z of the window): `order` lists them
/// window by window (`lens` each), `inverse` puts them back. Inside a window attention is order-free.
pub const Partition = struct {
    order: []i32,
    inverse: []i32,
    lens: []u32,

    /// `coords` `[N, 4]` (batch, x, y, z) in patches.
    pub fn init(gpa: std.mem.Allocator, coords: []const i32, window: u32, shift: u32) !Partition {
        const n = coords.len / 4;
        var hi = [3]u32{ 0, 0, 0 };
        var batches: u32 = 1;
        for (0..n) |i| {
            batches = @max(batches, @as(u32, @intCast(coords[i * 4])) + 1);
            for (0..3) |a| hi[a] = @max(hi[a], @as(u32, @intCast(coords[i * 4 + 1 + a])) + shift);
        }
        var nw: [3]u32 = undefined;
        for (0..3) |a| nw[a] = (hi[a] + window) / window;
        const windows: usize = @as(usize, batches) * nw[0] * nw[1] * nw[2];
        const ids = try gpa.alloc(u32, n);
        defer gpa.free(ids);
        const count = try gpa.alloc(u32, windows + 1);
        defer gpa.free(count);
        @memset(count, 0);
        for (0..n) |i| {
            const c = coords[i * 4 ..][0..4];
            var id: u32 = @intCast(c[0]);
            for (0..3) |a| id = id * nw[a] + (@as(u32, @intCast(c[1 + a])) + shift) / window;
            ids[i] = id;
            count[id + 1] += 1;
        }
        var nonempty: usize = 0;
        for (count[1..]) |k| nonempty += @intFromBool(k != 0);
        const lens = try gpa.alloc(u32, nonempty);
        errdefer gpa.free(lens);
        var j: usize = 0;
        for (count[1..]) |k| if (k != 0) {
            lens[j] = k;
            j += 1;
        };
        for (1..count.len) |w| count[w] += count[w - 1];
        const order = try gpa.alloc(i32, n);
        errdefer gpa.free(order);
        const inverse = try gpa.alloc(i32, n);
        for (0..n) |i| {
            const at = count[ids[i]];
            count[ids[i]] += 1;
            order[at] = @intCast(i);
            inverse[i] = @intCast(at);
        }
        return .{ .order = order, .inverse = inverse, .lens = lens };
    }

    pub fn deinit(self: *Partition, gpa: std.mem.Allocator) void {
        gpa.free(self.order);
        gpa.free(self.inverse);
        gpa.free(self.lens);
    }
};

/// What a forward reads of the token set: both window grids and the rotary tables, built once per stage.
pub const Plan = struct {
    n: usize,
    order: [2]A,
    inverse: [2]A,
    lens: [2][]u32,
    /// `[N, 1, D/2, 1]` f32: each pair's angle, the x axis's D/6 frequencies first, then y, then z.
    cos: A,
    sin: A,

    pub fn init(gpa: std.mem.Allocator, coords: []const i32, cfg: Cfg) !Plan {
        const n = coords.len / 4;
        var p: Plan = .{ .n = n, .order = undefined, .inverse = undefined, .lens = undefined, .cos = undefined, .sin = undefined };
        var built: usize = 0;
        errdefer for (0..built) |g| {
            _ = mlx.mlx_array_free(p.order[g]);
            _ = mlx.mlx_array_free(p.inverse[g]);
            gpa.free(p.lens[g]);
        };
        for (0..2) |g| {
            const part = try Partition.init(gpa, coords, cfg.window, if (g == 0) 0 else cfg.shift);
            defer {
                gpa.free(part.order);
                gpa.free(part.inverse);
            }
            const shape = [_]c_int{@intCast(n)};
            p.order[g] = mlx.mlx_array_new_data(part.order.ptr, &shape, 1, .int32);
            p.inverse[g] = mlx.mlx_array_new_data(part.inverse.ptr, &shape, 1, .int32);
            p.lens[g] = part.lens;
            built += 1;
        }
        const pairs = cfg.headDim() / 2;
        const per_axis = pairs / 3;
        const cos_t = try gpa.alloc(f32, n * pairs);
        defer gpa.free(cos_t);
        const sin_t = try gpa.alloc(f32, n * pairs);
        defer gpa.free(sin_t);
        for (0..n) |l| for (0..pairs) |q| {
            var phase: f32 = 0;
            if (q < 3 * per_axis) {
                const e = @as(f32, @floatFromInt(q % per_axis)) / @as(f32, @floatFromInt(per_axis));
                const freq = 1.0 / std.math.pow(f32, ROPE_THETA, e);
                phase = @as(f32, @floatFromInt(coords[l * 4 + 1 + q / per_axis])) * freq;
            }
            cos_t[l * pairs + q] = @cos(phase);
            sin_t[l * pairs + q] = @sin(phase);
        };
        const shape = [_]c_int{ @intCast(n), 1, @intCast(pairs), 1 };
        p.cos = mlx.mlx_array_new_data(cos_t.ptr, &shape, 4, .float32);
        p.sin = mlx.mlx_array_new_data(sin_t.ptr, &shape, 4, .float32);
        return p;
    }

    pub fn deinit(self: *Plan, gpa: std.mem.Allocator) void {
        for (0..2) |g| {
            _ = mlx.mlx_array_free(self.order[g]);
            _ = mlx.mlx_array_free(self.inverse[g]);
            gpa.free(self.lens[g]);
        }
        _ = mlx.mlx_array_free(self.cos);
        _ = mlx.mlx_array_free(self.sin);
    }
};

// ── weights ───────────────────────────────────────────────────────────────────

/// Self attention over the windows: q/k/v without bias, RoPE then RMS norms on q and k.
const Attn = struct {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    q_norm: A,
    k_norm: A,

    fn load(w: *const Weights, comptime pre: []const u8, args: anytype, hidden: u32) !Attn {
        return .{
            .q = try scope_mod.linear(w, pre ++ ".to_q", args, hidden),
            .k = try scope_mod.linear(w, pre ++ ".to_k", args, hidden),
            .v = try scope_mod.linear(w, pre ++ ".to_v", args, hidden),
            .out = try scope_mod.linear(w, pre ++ ".out_proj", args, hidden),
            .q_norm = try scope_mod.getW(w, pre ++ ".q_norm.weight", args),
            .k_norm = try scope_mod.getW(w, pre ++ ".k_norm.weight", args),
        };
    }
};

const Skip = struct { lin: Linear, norm_w: A, norm_b: A };

const Block = struct {
    norm1_w: A,
    norm1_b: A,
    norm2_w: A,
    norm2_b: A,
    norm3_w: A,
    norm3_b: A,
    attn: Attn,
    cross_q: Linear,
    cross_k: Linear,
    cross_v: Linear,
    cross_out: Linear,
    cross_q_norm: A,
    cross_k_norm: A,
    fc1: Linear,
    fc2: Linear,
    ada: Linear,
    skip: ?Skip,

    fn load(w: *const Weights, i: usize, cfg: Cfg) !Block {
        const h = cfg.hidden;
        return .{
            .norm1_w = try scope_mod.getW(w, "blocks.{d}.norm1.weight", .{i}),
            .norm1_b = try scope_mod.getW(w, "blocks.{d}.norm1.bias", .{i}),
            .norm2_w = try scope_mod.getW(w, "blocks.{d}.norm2.weight", .{i}),
            .norm2_b = try scope_mod.getW(w, "blocks.{d}.norm2.bias", .{i}),
            .norm3_w = try scope_mod.getW(w, "blocks.{d}.norm3.weight", .{i}),
            .norm3_b = try scope_mod.getW(w, "blocks.{d}.norm3.bias", .{i}),
            .attn = try Attn.load(w, "blocks.{d}.attn1", .{i}, h),
            .cross_q = try scope_mod.linear(w, "blocks.{d}.attn2.to_q", .{i}, h),
            .cross_k = try scope_mod.linear(w, "blocks.{d}.attn2.to_k", .{i}, cfg.context),
            .cross_v = try scope_mod.linear(w, "blocks.{d}.attn2.to_v", .{i}, cfg.context),
            .cross_out = try scope_mod.linear(w, "blocks.{d}.attn2.out_proj", .{i}, h),
            .cross_q_norm = try scope_mod.getW(w, "blocks.{d}.attn2.q_norm.weight", .{i}),
            .cross_k_norm = try scope_mod.getW(w, "blocks.{d}.attn2.k_norm.weight", .{i}),
            .fc1 = try scope_mod.linear(w, "blocks.{d}.mlp.fc1", .{i}, h),
            .fc2 = try scope_mod.linear(w, "blocks.{d}.mlp.fc2", .{i}, 4 * h),
            .ada = try scope_mod.linear(w, "blocks.{d}.adaLN_modulation.1", .{i}, h),
            .skip = if (i > cfg.depth / 2) .{
                .lin = try scope_mod.linear(w, "blocks.{d}.skip_linear", .{i}, 2 * h),
                .norm_w = try scope_mod.getW(w, "blocks.{d}.skip_norm.weight", .{i}),
                .norm_b = try scope_mod.getW(w, "blocks.{d}.skip_norm.bias", .{i}),
            } else null,
        };
    }
};

const DecBlock = struct {
    norm1_w: A,
    norm1_b: A,
    norm2_w: A,
    norm2_b: A,
    compact_proj: Linear,
    compact_unproj: Linear,
    attn: Attn,
    fc1: Linear,
    fc2: Linear,
    ada: Linear,

    fn load(w: *const Weights, i: usize, cfg: Cfg) !DecBlock {
        const h = cfg.hidden;
        const c = cfg.dec_hidden;
        return .{
            .norm1_w = try scope_mod.getW(w, "decoder.res_blocks.{d}.norm1.weight", .{i}),
            .norm1_b = try scope_mod.getW(w, "decoder.res_blocks.{d}.norm1.bias", .{i}),
            .norm2_w = try scope_mod.getW(w, "decoder.res_blocks.{d}.norm2.weight", .{i}),
            .norm2_b = try scope_mod.getW(w, "decoder.res_blocks.{d}.norm2.bias", .{i}),
            .compact_proj = try scope_mod.linear(w, "decoder.res_blocks.{d}.compact_proj", .{i}, cfg.voxels() * c),
            .compact_unproj = try scope_mod.linear(w, "decoder.res_blocks.{d}.compact_unproj", .{i}, h),
            .attn = try Attn.load(w, "decoder.res_blocks.{d}.attn1", .{i}, h),
            .fc1 = try scope_mod.linear(w, "decoder.res_blocks.{d}.mlp.fc1", .{i}, c),
            .fc2 = try scope_mod.linear(w, "decoder.res_blocks.{d}.mlp.fc2", .{i}, 4 * c),
            .ada = try scope_mod.linear(w, "decoder.res_blocks.{d}.adaLN_modulation.1", .{i}, h),
        };
    }
};

/// One block's cross-attention keys and values over the conditioning, heads-major `[1, H, Lc, D]`, K normed.
pub const CrossKv = struct { k: A, v: A };

pub fn freeKv(gpa: std.mem.Allocator, kv: []CrossKv) void {
    for (kv) |p| {
        _ = mlx.mlx_array_free(p.k);
        _ = mlx.mlx_array_free(p.v);
    }
    gpa.free(kv);
}

/// Intermediate activations of one forward, for the oracle.
pub const Taps = struct {
    temb: ?A = null,
    xemb: ?A = null,
    blk0: ?A = null,
    blk_last: ?A = null,
    dec0: ?A = null,

    pub fn deinit(self: *Taps) void {
        inline for (@typeInfo(Taps).@"struct".field_names) |name| if (@field(self, name)) |a| {
            _ = mlx.mlx_array_free(a);
        };
    }
};

pub const Dit = struct {
    gpa: std.mem.Allocator,
    cfg: Cfg,
    act: mlx.mlx_dtype,
    w: Weights,
    x_emb: Linear,
    t_fc0: Linear,
    t_fc2: Linear,
    blocks: []Block,
    dec_in: Linear,
    dec_blocks: []DecBlock,
    dec_out: Linear,

    /// Takes `w`. Float weights are cast to `act` once (the reference loads every tensor in the inference dtype);
    /// a packed (affine) projection keeps its codes, scales and biases.
    pub fn load(gpa: std.mem.Allocator, w_in: Weights, cfg: Cfg, act: mlx.mlx_dtype) !Dit {
        var d = Dit{ .gpa = gpa, .cfg = cfg, .act = act, .w = w_in, .x_emb = undefined, .t_fc0 = undefined, .t_fc2 = undefined, .blocks = &.{}, .dec_in = undefined, .dec_blocks = &.{}, .dec_out = undefined };
        errdefer d.deinit();
        if (cfg.heads % 2 != 0 or cfg.hidden % cfg.heads != 0 or (cfg.headDim() / 2) % 3 != 0) return error.UnsupportedDirect3dConfig;
        const s = mlx.gpuStream();
        defer _ = mlx.mlx_stream_free(s);
        var it = d.w.map.iterator();
        while (it.next()) |e| {
            const v = e.value_ptr;
            const dt = mlx.mlx_array_dtype(v.*);
            if (dt == act or (dt != .float32 and dt != .float16 and dt != .bfloat16)) continue;
            // A packed projection's scales and biases stay as stored.
            if (std.mem.endsWith(u8, e.key_ptr.*, ".scales") or std.mem.endsWith(u8, e.key_ptr.*, ".biases")) continue;
            var o = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(o);
            try mlx.check(mlx.mlx_astype(&o, v.*, act, s));
            try mlx.check(mlx.mlx_array_eval(o));
            _ = mlx.mlx_array_free(v.*);
            v.* = o;
        }
        d.x_emb = try scope_mod.linear(&d.w, "x_embedder", .{}, cfg.voxels());
        d.t_fc0 = try scope_mod.linear(&d.w, "t_embedder.mlp.0", .{}, cfg.hidden);
        d.t_fc2 = try scope_mod.linear(&d.w, "t_embedder.mlp.2", .{}, 4 * cfg.hidden);
        d.blocks = try gpa.alloc(Block, cfg.depth);
        for (d.blocks, 0..) |*b, i| b.* = try Block.load(&d.w, i, cfg);
        d.dec_in = try scope_mod.linear(&d.w, "decoder.input_proj", .{}, 1);
        d.dec_blocks = try gpa.alloc(DecBlock, cfg.dec_blocks);
        for (d.dec_blocks, 0..) |*b, i| b.* = try DecBlock.load(&d.w, i, cfg);
        d.dec_out = try scope_mod.linear(&d.w, "decoder.final_layer.linear", .{}, cfg.dec_hidden);
        return d;
    }

    pub fn deinit(self: *Dit) void {
        self.gpa.free(self.blocks);
        self.gpa.free(self.dec_blocks);
        self.w.deinit();
    }

    // ── pieces ──

    fn asAct(self: *const Dit, sc: *Scope, x: A) !A {
        return if (mlx.mlx_array_dtype(x) == self.act) x else sc.astype(x, self.act);
    }

    fn ln(sc: *Scope, x: A, w: A, b: A) !A {
        return sc.layerNorm(x, w, b, EPS);
    }

    fn rmsHeads(sc: *Scope, x: A, w: A) !A {
        return sc.rms(x, w, EPS);
    }

    /// `x * (1 + scale) + shift`, the 1 in the modulation's dtype.
    fn modulate(sc: *Scope, x: A, scale: A, shift: A) !A {
        return sc.add(try sc.mul(x, try sc.add(scale, try sc.scalarLike(scale, 1))), shift);
    }

    /// `[N, H, D]` rotated pair by pair in f32, cast back to `x`'s dtype.
    fn rope(sc: *Scope, x: A, plan: *const Plan) !A {
        const sh = mlx.getShape(x);
        const pairs = @divExact(sh[2], 2);
        const xr = try sc.reshape(try sc.astype(x, .float32), &.{ sh[0], sh[1], pairs, 2 });
        const a = try sc.slice(xr, 3, 0, 1);
        const b = try sc.slice(xr, 3, 1, 2);
        const o0 = try sc.sub(try sc.mul(a, plan.cos), try sc.mul(b, plan.sin));
        const o1 = try sc.add(try sc.mul(a, plan.sin), try sc.mul(b, plan.cos));
        const o = try sc.reshape(try sc.concat(&.{ o0, o1 }, 3), &.{ sh[0], sh[1], sh[2] });
        return sc.astype(o, mlx.mlx_array_dtype(x));
    }

    /// Windowed self attention of `h` `[N, C]`, before the output projection: heads `[0, H/2)` over the plain grid,
    /// the rest over the shifted one.
    fn selfAttention(self: *const Dit, sc: *Scope, at: *const Attn, h: A, plan: *const Plan) !A {
        const n: c_int = @intCast(plan.n);
        const hd: c_int = @intCast(self.cfg.heads);
        const d: c_int = @intCast(self.cfg.headDim());
        const q = try rmsHeads(sc, try rope(sc, try sc.reshape(try at.q.forward(sc, h), &.{ n, hd, d }), plan), at.q_norm);
        const k = try rmsHeads(sc, try rope(sc, try sc.reshape(try at.k.forward(sc, h), &.{ n, hd, d }), plan), at.k_norm);
        const v = try sc.reshape(try at.v.forward(sc, h), &.{ n, hd, d });
        const half = @divExact(hd, 2);
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        var outs: [2]A = undefined;
        for (0..2) |g| {
            const lo: c_int = @as(c_int, @intCast(g)) * half;
            const heads = [3]A{ try sc.slice(q, 1, lo, lo + half), try sc.slice(k, 1, lo, lo + half), try sc.slice(v, 1, lo, lo + half) };
            var sorted: [3]A = undefined;
            for (heads, &sorted) |x, *o| o.* = try sc.transpose(try sc.reshape(try sc.takeAxis(x, plan.order[g], 0), &.{ 1, n, half, d }), &.{ 0, 2, 1, 3 });
            const parts = try sc.a.alloc(A, plan.lens[g].len);
            defer sc.a.free(parts);
            var start: c_int = 0;
            for (plan.lens[g], parts) |len, *part| {
                const end = start + @as(c_int, @intCast(len));
                part.* = try sc.sdpa(try sc.slice(sorted[0], 2, start, end), try sc.slice(sorted[1], 2, start, end), try sc.slice(sorted[2], 2, start, end), scale);
                start = end;
            }
            const joined = if (parts.len == 1) parts[0] else try sc.concat(parts, 2);
            const rows = try sc.reshape(try sc.transpose(joined, &.{ 0, 2, 1, 3 }), &.{ n, half, d });
            outs[g] = try sc.takeAxis(rows, plan.inverse[g], 0);
        }
        return at.out.forward(sc, try sc.reshape(try sc.concat(&outs, 1), &.{ n, hd * d }));
    }

    /// Cross attention of `h` over one block's keys and values; null `kv` = the all-zero (unconditional) context,
    /// whose keys and values are zero (no bias, and an RMS norm of zero is zero), so the output is the bias alone.
    fn crossAttention(self: *const Dit, sc: *Scope, b: *const Block, h: A, kv: ?CrossKv) !A {
        const p = kv orelse return b.cross_out.bias orelse return error.MissingWeight;
        const n: c_int = @intCast(mlx.getShape(h)[0]);
        const hd: c_int = @intCast(self.cfg.heads);
        const d: c_int = @intCast(self.cfg.headDim());
        const q = try rmsHeads(sc, try sc.reshape(try b.cross_q.forward(sc, h), &.{ n, hd, d }), b.cross_q_norm);
        const qh = try sc.transpose(try sc.reshape(q, &.{ 1, n, hd, d }), &.{ 0, 2, 1, 3 });
        const o = try sc.sdpa(qh, p.k, p.v, 1.0 / @sqrt(@as(f32, @floatFromInt(d))));
        return b.cross_out.forward(sc, try sc.reshape(try sc.transpose(o, &.{ 0, 2, 1, 3 }), &.{ n, hd * d }));
    }

    fn block(self: *const Dit, sc: *Scope, b: *const Block, x_in: A, c_silu: A, skip: ?A, kv: ?CrossKv, plan: *const Plan) !A {
        var x = x_in;
        if (b.skip) |sk| x = try ln(sc, try sk.lin.forward(sc, try sc.concat(&.{ skip.?, x }, 1)), sk.norm_w, sk.norm_b);
        const mod = try b.ada.forward(sc, c_silu);
        const hdim: c_int = @intCast(self.cfg.hidden);
        var m: [6]A = undefined;
        for (&m, 0..) |*p, i| p.* = try sc.slice(mod, 1, @as(c_int, @intCast(i)) * hdim, @as(c_int, @intCast(i + 1)) * hdim);
        // Each part builds in its own scope and hands back only its result, so its temporaries are the graph's
        // alone and MLX frees them as it runs it; one scope over the block holds them all to its end.
        const attn = blk: {
            var ps = Scope.init(self.gpa, sc.s);
            defer ps.deinit();
            break :blk try sc.keep(ps.out(try self.selfAttention(&ps, &b.attn, try modulate(&ps, try ln(&ps, x, b.norm1_w, b.norm1_b), m[1], m[0]), plan)));
        };
        x = try sc.add(x, try sc.mul(attn, m[2]));
        const cross = blk: {
            var ps = Scope.init(self.gpa, sc.s);
            defer ps.deinit();
            break :blk try sc.keep(ps.out(try self.crossAttention(&ps, b, try ln(&ps, x, b.norm2_w, b.norm2_b), kv)));
        };
        x = try sc.add(x, cross);
        const mlp = blk: {
            var ps = Scope.init(self.gpa, sc.s);
            defer ps.deinit();
            const hm = try modulate(&ps, try ln(&ps, x, b.norm3_w, b.norm3_b), m[4], m[3]);
            break :blk try sc.keep(ps.out(try b.fc2.forward(&ps, try ps.geluErf(try b.fc1.forward(&ps, hm)))));
        };
        return sc.add(x, try sc.mul(mlp, m[5]));
    }

    /// `t` in [0, 1] through the sinusoid (sin half first) and the time MLP: `[1, C]`. In bf16 the reference rounds
    /// `t` to bf16 and then `t * time_factor` again before the sinusoid; the f32 path keeps it exact.
    fn timeEmbedding(self: *const Dit, sc: *Scope, t: f32) !A {
        const tm = if (self.act == .bfloat16) roundBf16(roundBf16(t) * self.cfg.time_factor) else t * self.cfg.time_factor;
        const buf = try sc.a.alloc(f32, self.cfg.hidden);
        defer sc.a.free(buf);
        timestep.sinusoid(f32, buf, tm, .sin_first);
        const e = try self.asAct(sc, try sc.fromF32(buf, &.{ 1, @intCast(self.cfg.hidden) }));
        return self.t_fc2.forward(sc, try sc.geluErf(try self.t_fc0.forward(sc, e)));
    }

    /// Every block's cross-attention keys and values over `cond` `[1, Lc, context]`, evaluated once per stage.
    pub fn crossKv(self: *const Dit, s: S, cond: A) ![]CrossKv {
        const out = try self.gpa.alloc(CrossKv, self.blocks.len);
        var done: usize = 0;
        errdefer freeKv(self.gpa, out[0..done]);
        const lc: c_int = mlx.getShape(cond)[1];
        const hd: c_int = @intCast(self.cfg.heads);
        const d: c_int = @intCast(self.cfg.headDim());
        for (self.blocks, out) |*b, *kv| {
            var sc = Scope.init(self.gpa, s);
            defer sc.deinit();
            const c = try self.asAct(&sc, cond);
            const k = try rmsHeads(&sc, try sc.reshape(try b.cross_k.forward(&sc, c), &.{ lc, hd, d }), b.cross_k_norm);
            const v = try sc.reshape(try b.cross_v.forward(&sc, c), &.{ lc, hd, d });
            const kh = try sc.transpose(try sc.reshape(k, &.{ 1, lc, hd, d }), &.{ 0, 2, 1, 3 });
            const vh = try sc.transpose(try sc.reshape(v, &.{ 1, lc, hd, d }), &.{ 0, 2, 1, 3 });
            try mlx.check(mlx.mlx_array_eval(kh));
            try mlx.check(mlx.mlx_array_eval(vh));
            kv.* = .{ .k = sc.out(kh), .v = sc.out(vh) };
            done += 1;
        }
        return out;
    }

    /// One denoiser call: `x` `[N, 512]` (the noisy SDF of each patch), `t` in [0, 1], the conditioning's `kv` (null =
    /// unconditional). Returns `[N, 512]` f32, clamped to [-1, 1].
    pub fn forward(self: *const Dit, s: S, x: A, t: f32, kv: ?[]const CrossKv, plan: *const Plan, taps: ?*Taps) !A {
        var sc = Scope.init(self.gpa, s);
        defer sc.deinit();
        const temb = try self.timeEmbedding(&sc, t);
        const c_silu = try sc.silu(temb);
        const xa = try self.asAct(&sc, x);
        var cur = sc.out(try self.x_emb.forward(&sc, xa));
        var skips: [64]A = undefined;
        var n_skips: usize = 0;
        defer {
            _ = mlx.mlx_array_free(cur);
            for (skips[0..n_skips]) |a| _ = mlx.mlx_array_free(a);
        }
        if (taps) |tp| {
            tp.temb = sc.out(temb);
            tp.xemb = sc.out(cur);
        }
        const half = self.cfg.depth / 2;
        for (self.blocks, 0..) |*b, i| {
            var bs = Scope.init(self.gpa, s);
            defer bs.deinit();
            var skip: ?A = null;
            if (i > half) {
                n_skips -= 1;
                skip = skips[n_skips];
            }
            defer if (skip) |a| {
                _ = mlx.mlx_array_free(a);
            };
            const y = try self.block(&bs, b, cur, c_silu, skip, if (kv) |k| k[i] else null, plan);
            try scope_mod.queue(y, cur);
            _ = mlx.mlx_array_free(cur);
            cur = bs.out(y);
            // Blocks before the middle push their output; the ones after it pop them in reverse.
            if (i < half) {
                skips[n_skips] = bs.out(y);
                n_skips += 1;
            }
            if (taps) |tp| {
                if (i == 0) tp.blk0 = bs.out(y);
                if (i + 1 == self.blocks.len) tp.blk_last = bs.out(y);
            }
        }
        const sdf = try self.decode(&sc, xa, cur, plan, taps);
        var o = mlx.mlx_array_new();
        const clamped = try sc.res(mlx.mlx_clip(&o, sdf, try sc.scalarLike(sdf, -1), try sc.scalarLike(sdf, 1), sc.s), &o);
        const out = try sc.astype(clamped, .float32);
        try mlx.check(mlx.mlx_array_eval(out));
        return sc.out(out);
    }

    /// The per-voxel decoder: `x` `[N, 512]` the denoiser's input, `y` `[N, C]` the DiT's output. Returns `[N, 512]`.
    fn decode(self: *const Dit, sc: *Scope, x: A, y: A, plan: *const Plan, taps: ?*Taps) !A {
        const n = plan.n;
        const vox: c_int = @intCast(self.cfg.voxels());
        const y_silu = try sc.silu(y);
        try mlx.check(mlx.mlx_array_eval(y_silu));
        var h = try self.dec_in.forward(sc, try sc.reshape(x, &.{ @intCast(n), vox, 1 }));
        try mlx.check(mlx.mlx_array_eval(h));
        for (self.dec_blocks, 0..) |*b, bi| {
            const compact = try self.decChunks(sc, b, h, y_silu, null);
            const attended = blk: {
                var asc = Scope.init(self.gpa, sc.s);
                defer asc.deinit();
                break :blk try sc.keep(asc.out(try self.selfAttention(&asc, &b.attn, compact, plan)));
            };
            try mlx.check(mlx.mlx_array_eval(attended));
            h = try self.decChunks(sc, b, h, y_silu, attended);
            if (bi == 0) if (taps) |tp| {
                tp.dec0 = sc.out(h);
            };
        }
        const z = try sc.layerNorm(h, .{ .ctx = null }, .{ .ctx = null }, EPS);
        return sc.reshape(try self.dec_out.forward(sc, z), &.{ @intCast(n), vox });
    }

    /// One decoder block's per-voxel half, `DEC_CHUNK` tokens at a time: with `attended` null, the compact tokens
    /// `[N, C]` its attention reads; with it, the block's output `[N, 512, c]`. The modulation is rebuilt per pass, as
    /// the reference does, rather than held whole (`512 * 6 * c` per token).
    fn decChunks(self: *const Dit, sc: *Scope, b: *const DecBlock, h: A, y_silu: A, attended: ?A) !A {
        const n = rowsOf(h);
        const vox: c_int = @intCast(self.cfg.voxels());
        const c: c_int = @intCast(self.cfg.dec_hidden);
        const chunks = (n + DEC_CHUNK - 1) / DEC_CHUNK;
        const parts = try sc.a.alloc(A, chunks);
        defer sc.a.free(parts);
        var made: usize = 0;
        defer for (parts[0..made]) |p| {
            _ = mlx.mlx_array_free(p);
        };
        for (0..chunks) |ci| {
            var cs = Scope.init(self.gpa, sc.s);
            defer cs.deinit();
            const lo: c_int = @intCast(ci * DEC_CHUNK);
            const hi: c_int = @intCast(@min(n, (ci + 1) * DEC_CHUNK));
            const rows = hi - lo;
            const hc = try cs.slice(h, 0, lo, hi);
            const mod = try cs.reshape(try b.ada.forward(&cs, try cs.slice(y_silu, 0, lo, hi)), &.{ rows, vox, 6, c });
            var m: [6]A = undefined;
            for (&m, 0..) |*p, i| p.* = try cs.reshape(try cs.slice(mod, 2, @intCast(i), @intCast(i + 1)), &.{ rows, vox, c });
            const out = if (attended) |att| blk: {
                const up = try cs.reshape(try b.compact_unproj.forward(&cs, try cs.slice(att, 0, lo, hi)), &.{ rows, vox, c });
                const res = try cs.add(hc, try cs.mul(m[2], up));
                const z = try modulate(&cs, try ln(&cs, res, b.norm2_w, b.norm2_b), m[4], m[3]);
                const mlp = try b.fc2.forward(&cs, try cs.geluErf(try b.fc1.forward(&cs, z)));
                break :blk try cs.add(res, try cs.mul(m[5], mlp));
            } else blk: {
                const z = try modulate(&cs, try ln(&cs, hc, b.norm1_w, b.norm1_b), m[1], m[0]);
                break :blk try b.compact_proj.forward(&cs, try cs.reshape(z, &.{ rows, vox * c }));
            };
            try mlx.check(mlx.mlx_array_eval(out));
            parts[ci] = cs.out(out);
            made += 1;
        }
        return if (chunks == 1) sc.keep(sc.out(parts[0])) else sc.concat(parts, 0);
    }

    fn rowsOf(h: A) usize {
        return @intCast(mlx.getShape(h)[0]);
    }
};

/// `x` rounded to the nearest bf16 (ties to even), as f32.
pub fn roundBf16(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    const rounded = bits +% (0x7FFF + ((bits >> 16) & 1));
    return @bitCast(rounded & 0xFFFF0000);
}

// ── tests ─────────────────────────────────────────────────────────────────────

const testing = std.testing;

test "direct3d partition: windows in (x, y, z) order, a token's window from its shifted cell" {
    const gpa = testing.allocator;
    // Six tokens on an 8-wide grid, windows of 4: (0,0,0) (5,0,0) (1,1,1) (0,6,0) (7,7,7) (3,3,4).
    const coords = [_]i32{ 0, 0, 0, 0, 0, 5, 0, 0, 0, 1, 1, 1, 0, 0, 6, 0, 0, 7, 7, 7, 0, 3, 3, 4 };
    var p = try Partition.init(gpa, &coords, 4, 0);
    defer p.deinit(gpa);
    // Windows: (0,0,0) holds tokens 0 and 2; (0,0,1) token 5; (0,1,0) token 3; (1,0,0) token 1; (1,1,1) token 4.
    try testing.expectEqualSlices(u32, &.{ 2, 1, 1, 1, 1 }, p.lens);
    try testing.expectEqualSlices(i32, &.{ 0, 2, 5, 3, 1, 4 }, p.order);
    for (p.order, 0..) |tok, at| try testing.expectEqual(@as(i32, @intCast(at)), p.inverse[@intCast(tok)]);
    // Shifted by 2: token 5 at (5,5,6) joins token 4's window (2,2,2) is (9,9,9)/4: windows (1,1,1) and (2,2,2).
    var q = try Partition.init(gpa, &coords, 4, 2);
    defer q.deinit(gpa);
    var total: u32 = 0;
    for (q.lens) |l| total += l;
    try testing.expectEqual(@as(u32, 6), total);
}

test "direct3d roundBf16: ties to even, exact values kept" {
    try testing.expectEqual(@as(f32, 400.0), roundBf16(400.390625));
    try testing.expectEqual(@as(f32, 1.0), roundBf16(1.0));
    try testing.expectEqual(@as(f32, 0.400390625), roundBf16(0.4));
}
