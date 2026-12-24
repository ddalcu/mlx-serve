//! Dory 2.0 4B. See NOTICE for the reference implementation.
//! The host owns sampling, scheduling and each slot's attention and GDP state.
const base = @import("../../sdk/bases/run.zig");
const row_exact = @import("../../sdk/bases/blocks/row_exact.zig");
const fused_rows = @import("../../sdk/blocks/linear/fused_rows.zig");
const log = @import("../../sdk/util/log.zig");
const quant = @import("../../abi/quant.zig");
const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const Graph = ops.Graph;
const A = ops.Array;
const Kernels = @import("kernels.zig").Kernels;
const gpa = std.heap.c_allocator;
pub const config = @import("config.zig");
pub const plugin = config.plugin;
pub const table = abi.ModelTable{
    .name = .of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .cache = &.{ .layout = &config.layout },
    .weights = &.{ .resident_bytes = &residentBytes },
};
pub const conformanceFixture = @import("fixture.zig").make;

fn bill(p: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    const c = config.of(p);
    out.* = .{
        .kv_per_token = (3 + 3 * c.loops) * 2 * 8 * 128 * 2,
        .ssm_checkpoint = c.stateBytes(),
        // A partial acceptance can retain a view into the previous capture
        // while the next verification writes all sixteen rows.
        .fixed_slot_bytes = c.stateBytes() + (if (c.quantized) 2 * c.verifyBytes() else 0),
        .load_bytes = 14720 * 3072 * 2, // one dense projection while joining its rows
    };
}

fn residentBytes(p: *const abi.Parsed, _: abi.Str, _: abi.Str, shards: u64, out: *u64) callconv(.c) abi.Verdict {
    const c = config.of(p);
    // Persistent derived tensors are BF16 FiLM, adapter
    // gates, seam vectors and softplus(alpha). The scan retains a float32 state.
    const vectors: u64 = (c.depth() - 14) * (3 * 3072 + 256) + c.loops * 4 * 3072 + 3072;
    const mlps = comptime std.mem.countScalar(u8, config.pattern, 'm');
    // Transposed packed words and interleaved affine metadata for sparse decode.
    const extra: u64 = if (c.quantized) mlps * 3072 * (12288 + 192 * 4) else 0;
    out.* = shards +| extra +| 2 * vectors +| 65536 * 2; // BF16 sigmoid table
    return .ok;
}

const Linear = struct {
    w: A,
    scales: A = .{},
    offsets: A = .{},
    bias: A = .{},
    fn apply(l: Linear, g: *Graph, x: A) !A {
        if (l.scales.ctx == null) return g.linear(x, l.w, if (l.bias.ctx != null) l.bias else null);
        const y = try g.qmm(x, l.w, l.scales, l.offsets, 64, 8);
        return if (l.bias.ctx != null) g.add(y, l.bias) else y;
    }
    fn project(l: Linear, g: *Graph, x: A, kernels: *const Kernels, verify: bool) !A {
        return if (verify and ops.shape(x)[1] > 1) kernels.multi(g, x, l, 0, null) else l.apply(g, x);
    }
    fn embed(l: Linear, g: *Graph, ids: A) !A {
        const w = try g.contiguous(try g.take(l.w, ids, 0));
        if (l.scales.ctx == null) return w;
        return g.call(mlx.mlx_dequantize, .{ w, try g.contiguous(try g.take(l.scales, ids, 0)), try g.contiguous(try g.take(l.offsets, ids, 0)), mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", A{}, mlx.mlx_optional_dtype.none() });
    }
};

// The two singleton-axis orders have the same flat four-tap layout.
fn matchesShape(name: []const u8, got: []const c_int, want: []const c_int) bool {
    return std.mem.eql(c_int, got, want) or (std.mem.eql(u8, name, "mixer.conv1d.weight") and std.mem.eql(c_int, got, &.{ 11264, 1, 4 }));
}

const Reader = struct {
    src: *const quant.Source,
    owned: *Graph,
    quantized: bool,
    prefix: []const u8 = "",
    fn tensor(r: Reader, suffix: []const u8, shape: []const c_int, dt: ops.Dtype) !A {
        var buf: [160]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, "{s}{s}", .{ r.prefix, suffix });
        const x = A{ .ctx = r.src.tensor(key).ctx };
        if (x.ctx == null or !matchesShape(suffix, ops.shape(x), shape) or ops.dtype(x) != dt) {
            log.err("[dory2] missing or incompatible tensor {s}, expected {s} {any}\n", .{ key, @tagName(dt), shape });
            return error.InvalidDory2Weight;
        }
        return r.owned.keep(x);
    }
    fn vec(r: Reader, name: []const u8, d: c_int) !A {
        return r.tensor(name, &.{d}, .bfloat16);
    }
    fn proj(r: Reader, comptime name: []const u8, cols: c_int, rows: c_int, b: bool) !Linear {
        var l = Linear{ .w = if (r.quantized) try r.tensor(name ++ ".weight", &.{ rows, @divExact(cols, 4) }, .uint32) else try r.tensor(name ++ ".weight", &.{ rows, cols }, .bfloat16) };
        if (r.quantized) {
            l.scales = try r.tensor(name ++ ".scales", &.{ rows, @divExact(cols, 64) }, .bfloat16);
            l.offsets = try r.tensor(name ++ ".biases", &.{ rows, @divExact(cols, 64) }, .bfloat16);
        }
        if (b) l.bias = try r.vec(name ++ ".bias", rows);
        return l;
    }
};

// One projection per GDP input. As each joined tensor becomes resident,
// replace its source leaves with row views so no second copy survives load.
pub const projections = [_][]const u8{ "v_proj", "k_proj", "q_proj", "z_proj", "a_proj", "b_proj" };
pub const widths = [_]c_int{ 9216, 1536, 512, 3072, 96, 288 };

const qkv_names = [_][]const u8{ "q_proj", "k_proj", "v_proj" };
const qkv_widths = [_]c_int{ 3072, 1024, 1024 };

fn join(r: Reader, comptime names: []const []const u8, comptime dims: []const c_int, comptime suffix: []const u8, cols: c_int, dt: ops.Dtype) !A {
    var parts: [names.len]A = undefined;
    var source: [names.len]A = undefined;
    inline for (names, 0..) |name, i| {
        const leaf = "mixer." ++ name ++ "." ++ suffix;
        parts[i] = try r.tensor(leaf, &.{ dims[i], cols }, dt);
        var buf: [160]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, "{s}{s}", .{ r.prefix, leaf });
        source[i] = .{ .ctx = r.src.tensor(key).ctx };
    }
    const combined = try r.owned.concat(&parts, 0);
    try ops.eval(combined);
    // The SDK accepts up to four source handles per call.
    const replace = fused_rows.releaseToRows;
    _ = try replace(r.src, source[0..3], dims[0..3], 0, combined, r.owned.s);
    if (names.len == 6) _ = try replace(r.src, source[3..6], dims[3..6], 11264, combined, r.owned.s);
    for (parts) |part| r.owned.drop(part);
    return combined;
}

const GDP = struct {
    input: Linear,
    out: Linear,
    conv: A,
    log_a: A,
    dt: A,
    norm: A,
    fn read(r: Reader) !GDP {
        return .{
            .input = if (r.quantized) .{
                .w = try join(r, &projections, &widths, "weight", 768, .uint32),
                .scales = try join(r, &projections, &widths, "scales", 48, .bfloat16),
                .offsets = try join(r, &projections, &widths, "biases", 48, .bfloat16),
            } else .{ .w = try join(r, &projections, &widths, "weight", 3072, .bfloat16) },
            .out = try r.proj("mixer.out_proj", 3072, 3072, false),
            .conv = try r.tensor("mixer.conv1d.weight", &.{ 11264, 4, 1 }, .bfloat16),
            .log_a = try r.vec("mixer.A_log", 96),
            .dt = try r.vec("mixer.dt_bias", 96),
            .norm = try r.vec("mixer.norm.weight", 3072),
        };
    }
    fn run(w: *const GDP, g: *Graph, x: A, cache: Cache, kernels: *const Kernels) !A {
        const prev = cache.get(.conv);
        const prior = cache.get(.ssm);
        const history = if (prev.ctx != null) prev else try g.zeros(&.{ 1, 3, 11264 }, .bfloat16);
        const state = if (prior.ctx != null) prior else try g.zeros(&.{ 1, 96, 32, 64 }, .float32);
        const single = ops.shape(x)[1] == 1 and w.input.scales.ctx != null;
        const projection = if (single) try kernels.gdpProject(g, x, w.input, true) else try w.input.project(g, x, kernels, cache.verify);
        const result = try kernels.run(g, projection, history, state, w.conv, w.dt, w.log_a, w.norm, cache.verify);
        if (cache.verify) {
            const raw = try g.sliceAxis(projection, 2, 0, 11264);
            try cache.put(.conv_input, try g.concat(&.{ history, raw }, 1));
            try cache.put(.state_seq, result.states);
        }
        try cache.put(.conv, result.history);
        try cache.put(.ssm, result.state);
        return if (single) kernels.gdpProject(g, result.y, w.out, false) else w.out.project(g, result.y, kernels, cache.verify);
    }
};

const Cache = struct {
    ops_ptr: *const abi.CacheOps,
    handle: abi.Handle,
    layer: u32,
    verify: bool,
    fn get(c: Cache, slot: abi.StateSlot) A {
        return .{ .ctx = c.ops_ptr.state(c.handle, c.layer, slot).ctx };
    }
    fn put(c: Cache, slot: abi.StateSlot, x: A) !void {
        if (!c.ops_ptr.set_state(c.handle, c.layer, slot, .{ .ctx = x.ctx }).isOk()) return error.StateRefused;
    }
};
const Attention = struct {
    joined: ?Linear,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    fn read(r: Reader) !Attention {
        // Replace each source with a row view before taking prefill handles.
        const joined: ?Linear = if (r.quantized) .{
            .w = try join(r, &qkv_names, &qkv_widths, "weight", 768, .uint32),
            .scales = try join(r, &qkv_names, &qkv_widths, "scales", 48, .bfloat16),
            .offsets = try join(r, &qkv_names, &qkv_widths, "biases", 48, .bfloat16),
        } else null;
        return .{
            .joined = joined,
            .q = try r.proj("mixer.q_proj", 3072, 3072, false),
            .k = try r.proj("mixer.k_proj", 3072, 1024, false),
            .v = try r.proj("mixer.v_proj", 3072, 1024, false),
            .o = try r.proj("mixer.o_proj", 3072, 3072, false),
        };
    }
    fn run(w: *const Attention, g: *Graph, x: A, cache: Cache, kernels: *const Kernels) !A {
        const rows = ops.shape(x)[1];
        const fused: ?A = if ((rows == 1 or cache.verify) and w.joined != null) try w.joined.?.project(g, x, kernels, cache.verify) else null;
        const q = try g.splitHeads(if (fused) |z| try g.sliceAxis(z, 2, 0, 3072) else try w.q.apply(g, x), 24, 128);
        const k = try g.splitHeads(if (fused) |z| try g.sliceAxis(z, 2, 3072, 4096) else try w.k.apply(g, x), 8, 128);
        const v = try g.splitHeads(if (fused) |z| try g.sliceAxis(z, 2, 4096, 5120) else try w.v.apply(g, x), 8, 128);
        var view: abi.KvView = .{};
        if (!cache.ops_ptr.append(cache.handle, cache.layer, .{ .ctx = k.ctx }, .{ .ctx = v.ctx }, 0, .{ .ctx = g.s.ctx }, &view).isOk()) return error.AppendRefused;
        defer cache.ops_ptr.release(&view);
        const keys = A{ .ctx = view.k.ctx };
        const values = A{ .ctx = view.v.ctx };
        const scale = 1.0 / @sqrt(128.0);
        const exact = try row_exact.attend(if (cache.verify) .rows else .off, g, q, keys, values, scale, rows);
        const a = exact orelse try g.sdpa(q, keys, values, scale, if (rows > 1) .causal else .none);
        return w.o.project(g, try g.mergeHeads(a), kernels, cache.verify);
    }
};

const Vectors = struct { scale: A, shift: A, adapter: A, gate: A };
const Mlp = struct {
    up: Linear,
    down: Linear,
    words: A = .{},
    affine: A = .{},

    fn read(r: Reader) !Mlp {
        var m = Mlp{ .up = try r.proj("mixer.up_proj", 3072, 12288, false), .down = try r.proj("mixer.down_proj", 12288, 3072, false) };
        if (r.quantized) {
            var g = r.owned.scope();
            defer g.deinit();
            const tiles = try g.reshape(m.down.w, &.{ 24, 128, 3072 });
            m.words = try r.owned.contiguous(try g.transpose(tiles, &.{ 0, 2, 1 }));
            const scales = try g.expandDims(try g.transpose(m.down.scales, &.{ 1, 0 }), 2);
            const biases = try g.expandDims(try g.transpose(m.down.offsets, &.{ 1, 0 }), 2);
            const pairs = try g.reshape(try g.concat(&.{ scales, biases }, 2), &.{ 192, 24, 128, 2 });
            m.affine = try r.owned.contiguous(try g.transpose(pairs, &.{ 1, 0, 2, 3 }));
            try ops.evalMany(&.{ m.words, m.affine });
        }
        return m;
    }
};
const Layer = struct {
    norm: A,
    mixer: union(enum) { gdp: GDP, attn: Attention, mlp: Mlp },
    up: Linear = undefined,
    down: Linear = undefined,
    fn read(r: Reader, i: usize) !Layer {
        var l = Layer{ .norm = try r.vec("norm.weight", 3072), .mixer = switch (config.pattern[i]) {
            'l' => .{ .gdp = try GDP.read(r) },
            'f' => .{ .attn = try Attention.read(r) },
            else => .{ .mlp = try Mlp.read(r) },
        } };
        if (i >= 14) {
            l.up = try r.proj("loop_conditioning.up_proj", 256, 3072, false);
            l.down = try r.proj("loop_conditioning.down_proj", 3072, 256, false);
        }
        return l;
    }
    fn mix(l: *const Layer, g: *Graph, x: A, ready: ?A, vec: ?Vectors, cache: Cache, kernels: *const Kernels) !A {
        var h = ready orelse try g.rmsNorm(x, l.norm, 1e-5);
        if (vec) |c| {
            if (ready == null) h = try g.add(try g.mul(c.scale, h), c.shift);
            h = if ((ops.shape(h)[1] == 1 or cache.verify) and l.down.scales.ctx != null)
                try kernels.adapter(g, h, l.down, c.adapter, l.up)
            else
                try g.add(h, try l.up.apply(g, try g.mul(c.adapter, try l.down.apply(g, h))));
        }
        return switch (l.mixer) {
            .gdp => |*w| w.run(g, h, cache, kernels),
            .attn => |*w| w.run(g, h, cache, kernels),
            .mlp => |w| if ((ops.shape(h)[1] == 1 or cache.verify) and w.up.scales.ctx != null)
                kernels.mlp(g, h, w)
            else
                w.down.apply(g, try kernels.reluSquared(g, try w.up.apply(g, h))),
        };
    }
};

const Seam = struct { scale: A, shift: A, mix: A, exit: A };
const Model = struct {
    owned: Graph,
    owns_stream: bool,
    kernels: Kernels,
    overlap_prefill: bool,
    cfg: config.Config,
    caps: abi.Caps,
    embedding: Linear,
    head: Linear,
    final_norm: A,
    entry_norm: A,
    update: Linear,
    alpha: A,
    layers: [52]Layer,
    vectors: [124]Vectors,
    seams: [4]Seam,

    fn init(m: *Model, src: *const quant.Source) !void {
        const r = Reader{ .src = src, .owned = &m.owned, .quantized = m.cfg.quantized };
        const gpu = @import("../../mlx/device.zig").device();
        m.overlap_prefill = m.cfg.quantized and gpu.nax and gpu.dies == 2 and gpu.ram_bytes >= 128 << 30;
        try m.kernels.init(m.owned.s);
        m.embedding = try r.proj("model.embed_tokens", 3072, m.cfg.vocab, false);
        m.head = try r.proj("lm_head", 3072, m.cfg.vocab, false);
        m.final_norm = try r.vec("model.norm_f.weight", 3072);
        m.entry_norm = try r.vec("model.loop_seam.entry_norm.weight", 3072);
        m.update = try r.proj("model.state_update.proj", 3072, 3072, true);
        const raw = try r.vec("model.state_update.base_alpha_raw", 3072);
        var tmp = m.owned.scope();
        defer tmp.deinit();
        m.alpha = try m.owned.call(mlx.mlx_logaddexp, .{ raw, try tmp.scalarLike(raw, 0) });
        try ops.eval(m.alpha);
        for (&m.layers, 0..) |*layer, i| {
            var buf: [64]u8 = undefined;
            var lr = r;
            lr.prefix = try std.fmt.bufPrint(&buf, "model.layers.{d}.", .{i});
            layer.* = try Layer.read(lr, i);
        }
        try m.condition(r);
    }

    // Budget and progress depend only on the selected pass count. Evaluate their
    // FiLM heads once at load, outside the token loop.
    fn condition(m: *Model, r: Reader) !void {
        const fc1 = try r.proj("model.loop_conditioner.mlp.0", 512, 256, true);
        const fc2 = try r.proj("model.loop_conditioner.mlp.2", 256, 256, true);
        const gamma = try r.proj("model.loop_seam.entry_gamma", 256, 3072, true);
        const beta = try r.proj("model.loop_seam.entry_beta", 256, 3072, true);
        const mix = try r.proj("model.loop_seam.input_mix", 256, 3072, true);
        const exit = try r.proj("model.loop_seam.exit_gate", 256, 3072, true);
        const n = m.cfg.loops;
        const budget: f32 = @floatFromInt(n);
        for (0..n) |pass| {
            var g = m.owned.scope();
            defer g.deinit();
            const progress = @as(f32, @floatFromInt(pass + 1)) / budget;
            const freq = try g.exp(try g.mulScalar(try g.arange(0, 128, 1, .float32), -@log(100.0) / 128.0));
            const p = try g.mulScalar(try g.mulScalar(freq, progress), 100);
            const b = try g.mulScalar(try g.mulScalar(freq, budget / 4), 100);
            const sinusoid = try g.concat(&.{ try g.cos(p), try g.sin(p), try g.cos(b), try g.sin(b) }, 0);
            const input = try g.astype(try g.reshape(sinusoid, &.{ 1, 512 }), .bfloat16);
            const c = try fc2.apply(&g, try g.silu(try fc1.apply(&g, input)));
            const s = &m.seams[pass];
            s.* = .{
                .scale = try m.owned.keep(try g.addScalar(try gamma.apply(&g, c), 1)),
                .shift = try m.owned.keep(try beta.apply(&g, c)),
                .mix = try m.owned.keep(try mix.apply(&g, c)),
                .exit = try m.owned.keep(try g.addScalar(try exit.apply(&g, c), if (pass == 0) 1 else 0)),
            };
            try ops.evalMany(&.{ s.scale, s.shift, s.mix, s.exit });
            const stop: usize = if (pass + 1 == n) 52 else 38;
            for (14..stop) |i| {
                var buf: [80]u8 = undefined;
                var lr = r;
                lr.prefix = try std.fmt.bufPrint(&buf, "model.layers.{d}.loop_conditioning.", .{i});
                const v = &m.vectors[i + pass * 24];
                v.* = .{
                    .scale = try vector(lr, &g, c, "gamma_head", 3072, true),
                    .shift = try vector(lr, &g, c, "beta_head", 3072, false),
                    .gate = try vector(lr, &g, c, "gate_head", 3072, true),
                    .adapter = try vector(lr, &g, c, "adapter_gate", 256, false),
                };
                try ops.evalMany(&.{ v.scale, v.shift, v.gate, v.adapter });
            }
        }
    }
    fn vector(r: Reader, g: *Graph, c: A, comptime name: []const u8, width: c_int, plus_one: bool) !A {
        const l = try r.proj(name, 256, width, true);
        const y = try l.apply(g, c);
        return r.owned.keep(if (plus_one) try g.addScalar(y, 1) else y);
    }
    // Queue the graph and its convolution tails together. Limit the number of
    // outstanding submissions even if the CPU gets far ahead of the GPU.
    fn checkpoint(m: *const Model, run: *const base.Run, i: u32, depth: u32, h: A) !void {
        const stride = run.eval_every;
        if (!m.overlap_prefill or run.mode != .prefill or stride <= 1 or stride > 4 or i + 1 == depth)
            return run.cadence(i, depth, h);
        if ((i + 1) % stride != 0) return;
        if ((i + 1) % (4 * stride) == 0) return run.cadence(i, depth, h);

        var pending: [5]A = undefined;
        pending[0] = h;
        var n: usize = 1;
        for (i + 1 - stride..i + 1) |layer| {
            if (config.pattern[config.Config.physical(@intCast(layer), m.cfg.loops)] != 'l') continue;
            const state = run.cache_ops.?.state(run.caches[0], @intCast(layer), .conv);
            if (state.ctx != null) {
                pending[n] = .{ .ctx = state.ctx };
                n += 1;
            }
        }
        try ops.asyncMany(pending[0..n]);
    }

    fn block(m: *const Model, g: *Graph, run: *const base.Run, x: A, start: u32, end: u32) !A {
        var h = x;
        var ready: ?A = null;
        for (start..end) |idx| {
            var step = g.scope();
            defer step.deinit();
            const i: u32 = @intCast(idx);
            const layer = &m.layers[config.Config.physical(i, m.cfg.loops)];
            const cache = Cache{ .ops_ptr = run.cache_ops.?, .handle = run.caches[0], .layer = i, .verify = run.capture_spec };
            const vec = if (i < 14) null else m.vectors[i];
            const y = try layer.mix(&step, h, ready, vec, cache, &m.kernels);
            if (ready) |prev| g.drop(prev);
            ready = null;
            const prev_h = h;
            // A loop seam changes the residual, so only fuse within each block.
            if (i < 14 and i + 1 < end) {
                const pair = try m.kernels.plainAdvance(g, h, y, m.layers[i + 1].norm);
                h = pair.residual;
                ready = pair.conditioned;
            } else if (i >= 14 and i + 1 < end) {
                const next = &m.layers[config.Config.physical(i + 1, m.cfg.loops)];
                const v = m.vectors[i + 1];
                const pair = try m.kernels.advance(g, h, y, m.vectors[i].gate, next.norm, v.scale, v.shift);
                h = pair.residual;
                ready = pair.conditioned;
            } else {
                h = try g.add(h, if (vec) |c| try step.mul(c.gate, y) else y);
            }
            if (i != start) g.drop(prev_h);
            try m.checkpoint(run, i, outputDepth(m.cfg.depth(), run), h);
        }
        return h;
    }

    fn decode(m: *const Model, g: *Graph, run: *const base.Run, ids: A) !A {
        const embed = try g.reshape(try m.embedding.embed(g, ids), &.{ 1, run.rows, 3072 });
        const anchor = try m.block(g, run, embed, 0, 14);
        var state = anchor;
        for (0..m.cfg.loops) |pass| {
            var inner = g.scope();
            defer inner.deinit();
            const s = m.seams[pass];
            const input = try inner.add(state, anchor);
            var x = input;
            if (pass > 0) {
                const norm = try inner.rmsNorm(input, m.entry_norm, 1e-5);
                x = try inner.add(try inner.add(try inner.mul(s.scale, norm), s.shift), try inner.mul(s.mix, anchor));
            }
            const start: u32 = @intCast(14 + 24 * pass);
            const candidate = try m.block(&inner, run, x, start, start + 24);
            const logits = try m.update.project(&inner, input, &m.kernels, run.capture_spec);
            state = try m.kernels.blend(g, state, candidate, logits, m.alpha, s.exit);
        }
        const end = outputDepth(m.cfg.depth(), run);
        const y = try m.block(g, run, state, m.cfg.depth() - 14, end);
        if (end < m.cfg.depth()) return y;
        return g.rmsNorm(y, m.final_norm, 1e-5);
    }
};

// A cache-only prompt chunk ends at the final GDP. The trailing MLP and
// final norm are pointwise and cannot contribute to any future token.
fn outputDepth(depth: u32, run: *const base.Run) u32 {
    comptime std.debug.assert(std.mem.endsWith(u8, config.pattern, "lm"));
    return if (run.mode == .prefill and run.logits == .none and !run.want_hidden) depth - 1 else depth;
}

test "dory2: only cache-only prompt chunks can skip the final MLP" {
    var run = base.Run{ .mode = .prefill, .positions = &.{0}, .rows = 8192, .logits = .none };
    for ([_]u32{ 52, 76, 100, 124 }) |depth| {
        try std.testing.expectEqual(depth - 1, outputDepth(depth, &run));
        run.want_hidden = true;
        try std.testing.expectEqual(depth, outputDepth(depth, &run));
        run.want_hidden = false;
        for ([_]abi.Logits{ .last_row, .all_rows }) |kind| {
            run.logits = kind;
            try std.testing.expectEqual(depth, outputDepth(depth, &run));
        }
        run.logits = .none;
    }
}

fn load(ctx: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) {
        out.* = abi.Verdict.refuse(.unsupported, "dory2 requires a physical Apple GPU");
        return null;
    }
    const src = ctx.weights orelse {
        out.* = abi.Verdict.refuse(.failed, "dory2: weights required");
        return null;
    };
    const m = gpa.create(Model) catch {
        out.* = abi.Verdict.refuse(.failed, "dory2: out of memory");
        return null;
    };
    m.kernels = .{};
    m.owns_stream = ctx.stream_kind != .gpu;
    m.owned = Graph.init(gpa, if (m.owns_stream) mlx.gpuStream() else .{ .ctx = ctx.stream.ctx });
    m.cfg = config.of(ctx.parsed).*;
    m.caps = ctx.parsed.caps;
    m.init(src) catch |err| {
        unload(m);
        log.err("[dory2] load: {s}\n", .{@errorName(err)});
        out.* = abi.Verdict.named(.failed, @errorName(err));
        return null;
    };
    out.* = .ok;
    return m;
}
fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Model = @ptrCast(@alignCast(mp));
    m.kernels.deinit();
    m.owned.deinit();
    if (m.owns_stream) _ = mlx.mlx_stream_free(m.owned.s);
    gpa.destroy(m);
}

fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const m: *Model = @ptrCast(@alignCast(mp));
    if (f.mode == .batched_rows and f.rows != 1) return abi.Verdict.refuse(.unsupported, "dory2: batched verification");
    if (f.mode == .verify and (f.rows > config.max_verify or f.caches.len != 1)) return abi.Verdict.refuse(.unsupported, "dory2: verification shape");
    if (!abi.declaresMode(m.caps, f.mode) or f.capture_layers.len != 0 or f.tree.table.ctx != null)
        return abi.Verdict.refuse(.unsupported, "dory2: unsupported forward mode");
    const slots = f.caches.len;
    if (f.cache_ops == null or slots == 0 or f.rows == 0 or f.positions.len != slots or f.rows > 262144)
        return abi.Verdict.refuse(.failed, "dory2: invalid cache or rows");
    if (f.ids.ctx == null) {
        if (f.tokens.len != slots * f.rows) return abi.Verdict.refuse(.failed, "dory2: invalid token count");
        for (f.tokens.slice()) |id| if (id >= @as(u32, @intCast(m.cfg.vocab))) return abi.Verdict.refuse(.failed, "dory2: token outside vocabulary");
    }
    execute(m, f, out) catch |err| {
        log.err("[dory2] forward: {s}\n", .{@errorName(err)});
        return abi.Verdict.named(.failed, @errorName(err));
    };
    return .ok;
}
fn execute(m: *const Model, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    var g = m.owned.scope();
    defer g.deinit();
    const rows: c_int = @intCast(f.rows);
    const verify = f.mode == .verify and m.cfg.quantized;
    const hidden = try gpa.alloc(A, f.caches.len);
    defer gpa.free(hidden);
    for (hidden, 0..) |*h, i| {
        const slot: c_int = @intCast(i);
        const ids = if (f.ids.ctx != null)
            try g.reshape(try g.sliceAxis(.{ .ctx = f.ids.ctx }, 0, slot, slot + 1), &.{rows})
        else
            try g.fromSlice(u32, f.tokens.slice()[i * f.rows ..][0..f.rows], &.{rows});
        const run = base.Run{
            .mode = f.mode,
            .capture_spec = verify,
            .logits = f.logits,
            .want_hidden = f.want_hidden,
            .rows = rows,
            .positions = f.positions.slice()[i..][0..1],
            .caches = f.caches.slice()[i..][0..1],
            .cache_ops = f.cache_ops,
            .eval_every = if (rows > 1) f.eval_every else 0,
            .pipeline_every = if (verify and f.pipeline_every == 0) 12 else f.pipeline_every,
        };
        h.* = try m.decode(&g, &run, ids);
    }
    const x = if (hidden.len == 1) hidden[0] else try g.concat(hidden, 0);
    if (f.logits != .none) {
        // A single-row matvec rounds differently from the prompt GEMM. Keep
        // the prompt tile, then select the final row after projection.
        const last = f.logits == .last_row;
        const count = if (last and hidden.len == 1 and m.cfg.quantized) @min(rows, base.head_tail_rows) else rows;
        const input = if (count < rows) try g.sliceAxis(x, 1, rows - count, rows) else x;
        var logits = if (verify and count > 1)
            try g.reshape(try m.head.project(&g, input, &m.kernels, true), &.{ -1, m.cfg.vocab })
        else
            try m.head.apply(&g, try g.reshape(input, &.{ -1, 3072 }));
        if (last and count > 1) {
            const scores = try g.reshape(logits, &.{ -1, count, m.cfg.vocab });
            logits = try g.reshape(try g.sliceAxis(scores, 1, count - 1, count), &.{ -1, m.cfg.vocab });
        }
        out.logits = .{ .ctx = g.escape(logits).ctx };
    }
    if (f.want_hidden) out.hidden = .{ .ctx = g.escape(x).ctx };
}

test "dory2: multi-row batched verification is refused before touching slot state" {
    var model: Model = undefined;
    model.caps = .{ .batches_decode = true, .spec_rollback = true };
    var out: abi.ForwardOut = .{};
    const verdict = table.forward(&model, &.{ .mode = .batched_rows, .rows = 2, .tokens = .of(&.{ 1, 2, 3, 4 }) }, &out);
    try std.testing.expectEqual(abi.Verdict.Code.unsupported, verdict.code);
    try std.testing.expect(out.logits.ctx == null);
}
