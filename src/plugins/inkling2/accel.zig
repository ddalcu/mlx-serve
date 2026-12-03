//! Inkling 2's accelerator (`abi/accel.zig`): the one owner of the outside plugin that serves its inexact paths (the
//! relative read and message gates in another order; int8 projections and experts, an 8-bit trunk, an int8 drafter
//! fold; the prompt-tail schedule). Core stays exact: a site runs only where `kernels.takes(.accel_*)` holds (an
//! accelerator claims the model, serves the site, NAX is present) and the accelerator answers; anywhere else, and on a
//! decline, core runs its own code. One load's accelerator is the process's (`current`).
//!
//! Inkling 2's numbering (`docs/plugin-accel.md`): slots 0-6 a layer's trunk projections in `layers.TrunkSlot` order,
//! 7 its gate_up bank, 8 its down bank; 9 the bundled drafter's Markov fold and 10 its Markov RNN weight (layer 0).

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const abi = @import("../../abi/accel.zig");
const plugin_abi = @import("../../abi/plugin.zig");
const outside = @import("../../sdk/accel/outside.zig");
const log = @import("../../sdk/util/log.zig");
const config = @import("config.zig");
const layers = @import("layers.zig");
const kernels = @import("kernels.zig");

const Graph = ops.Graph;
const Array = ops.Array;
const Config = config.Config;
const Layer = layers.Layer;
const Linear = layers.Linear;
const Slot = layers.TrunkSlot;
const gpa = std.heap.c_allocator;

pub const model_type = "inkling2_loop";
pub const slot_gate_up: u32 = 7;
pub const slot_down: u32 = 8;
pub const slot_markov: u32 = 9;
pub const slot_markov_rnn: u32 = 10;

/// What a site is: one per `abi.Site`, and the prompt-tail schedule.
pub const Site = enum { attn_read, gates, project, experts, dense, markov, prompt_tail };

pub const Open = struct {
    t: *const abi.AccelTable,
    geo: abi.Geometry,
    shapes: []abi.Shape,
    ctx: abi.LoadCtx,
    schedules: abi.Schedules = .{},
    layers: []const Layer = &.{},
};

/// The load's opened accelerator; null = none (every site runs core's code).
pub const current = @import("../../sdk/util/shared.zig").Shared(?*Open, "inkling2_accel_open", null);

/// The accelerator that claims Inkling 2, if one is loaded.
pub fn claimant() ?*const abi.AccelTable {
    return outside.claimant(model_type, "");
}

/// Whether the load's accelerator serves `site` (`kernels.takes` adds the device and a test's main switch).
pub fn serves(site: Site) bool {
    const o = current.get().* orelse return false;
    return switch (site) {
        .prompt_tail => o.schedules.prompt_tail,
        .attn_read => abi.serves(o.t, .attn_read),
        .gates => abi.serves(o.t, .gates),
        .project => abi.serves(o.t, .project) and !o.ctx.declined,
        .experts => abi.serves(o.t, .experts) and !o.ctx.declined,
        .dense => abi.serves(o.t, .dense) and !o.ctx.declined,
        .markov => abi.serves(o.t, .markov) and !o.ctx.declined,
    };
}

/// Whether the host's load settings decline the accelerator's bill (`"accel":false`).
pub fn declinedBy(settings_json: []const u8) bool {
    if (settings_json.len == 0) return false;
    const S = struct { accel: bool = true };
    const p = std.json.parseFromSlice(S, gpa, settings_json, .{ .ignore_unknown_fields = true }) catch return false;
    defer p.deinit();
    return !p.value.accel;
}

/// Whether a layer holds trunk slot `s`: every layer its joined q | gate | r | sink and its output projection; a
/// sliding layer its joined k | v; a global layer, and a looped one (whose later passes give k and v their own inputs),
/// its k and v; a global layer its dynamic convs' kernel projections.
pub fn holds(global: bool, in_loop: bool, s: Slot) bool {
    return switch (s) {
        .q4, .o => true,
        .kv => !global,
        .k, .v => global or in_loop,
        .k_dyn, .v_dyn => global,
    };
}

/// (N, K) of trunk slot `s` at `c`'s shapes.
pub fn shape(c: *const Config, s: Slot) [2]u32 {
    const h = c.hidden_size;
    const heads = c.num_attention_heads;
    const qw = heads * c.head_dim;
    const kvw = c.num_key_value_heads * c.head_dim;
    return switch (s) {
        .q4 => .{ 2 * qw + heads * c.d_rel + heads, h },
        .kv => .{ 2 * kvw, h },
        .k, .v => .{ kvw, h },
        .k_dyn, .v_dyn => .{ c.num_key_value_heads * c.sconv_kernel, h },
        .o => .{ h, qw },
    };
}

fn looped(c: *const Config, i: usize) bool {
    return c.core() > 0 and i >= c.core_start and i < c.core_end;
}

/// Every weight Inkling 2 can lend at `c`'s shapes (the caller frees it).
pub fn geometry(a: std.mem.Allocator, c: *const Config) ![]abi.Shape {
    var out: std.ArrayList(abi.Shape) = .empty;
    errdefer out.deinit(a);
    for (0..c.num_hidden_layers) |i| {
        const li: u32 = @intCast(i);
        inline for (comptime std.enums.values(Slot)) |s| if (holds(c.global[i], looped(c, i), s)) {
            const nk = shape(c, s);
            try out.append(a, .{ .layer = li, .slot = @intFromEnum(s), .n = nk[0], .k = nk[1] });
        };
        try out.append(a, .{ .layer = li, .slot = slot_gate_up, .n = 2 * c.moe_intermediate_size, .k = c.hidden_size, .experts = c.num_experts });
        try out.append(a, .{ .layer = li, .slot = slot_down, .n = c.hidden_size, .k = c.moe_intermediate_size, .experts = c.num_experts });
    }
    if (c.draft) |d| {
        try out.append(a, .{ .layer = 0, .slot = slot_markov, .n = c.vocab_size, .k = d.rank });
        try out.append(a, .{ .layer = 0, .slot = slot_markov_rnn, .n = 3 * d.rank, .k = 2 * d.rank + 2 * c.hidden_size });
    }
    return out.toOwnedSlice(a);
}

/// The accelerator's resident bytes at `c`'s shapes under `settings_json` (`plugin.residentBytes`); 0 with none, or
/// declined by the host.
pub fn billBytes(c: *const Config, settings_json: []const u8) !u64 {
    const t = claimant() orelse return 0;
    if (declinedBy(settings_json)) return 0;
    const shapes = try geometry(gpa, c);
    defer gpa.free(shapes);
    const geo: abi.Geometry = .{ .shapes = .of(shapes) };
    return t.bill(&geo, .of(""), .of(settings_json));
}

/// Before the layers load: the claimant's `open`, which `dense` may then answer. A decline (`unsupported`) serves the
/// exact path; any other refusal fails the load by name.
pub fn open(c: *const Config, ctx: *const plugin_abi.LoadCtx, s: mlx.mlx_stream) !?*Open {
    const t = claimant() orelse return null;
    const o = try gpa.create(Open);
    errdefer gpa.destroy(o);
    const shapes = try geometry(gpa, c);
    errdefer gpa.free(shapes);
    o.* = .{ .t = t, .geo = .{ .shapes = .of(shapes) }, .shapes = shapes, .ctx = undefined };
    o.ctx = .{ .host = ctx.host, .stream = .{ .ctx = s.ctx }, .model_dir = ctx.model_dir, .settings_json = ctx.settings_json, .geometry = &o.geo, .declined = declinedBy(ctx.settings_json.slice()) };
    const v = t.open(&o.ctx);
    if (v.code == .unsupported) {
        log.info("[inkling2] accelerator {s} declined the load ({s}): the exact path serves\n", .{ t.name.slice(), v.why.slice() });
        gpa.free(shapes);
        gpa.destroy(o);
        return null;
    }
    if (!v.isOk()) {
        log.err("[inkling2] accelerator {s} refused the load: {s}\n", .{ t.name.slice(), v.why.slice() });
        return error.Inkling2AccelRefused;
    }
    o.schedules = t.schedules(.of(""));
    current.get().* = o;
    log.info("[inkling2] accelerator {s} serves this load{s}\n", .{ t.name.slice(), if (o.ctx.declined) " (declined by the host: only the sites that hold no memory)" else "" });
    return o;
}

/// After the layers load: the accelerator builds what it billed from the lent weights.
pub fn attach(o: *Open, all: []const Layer) !void {
    o.layers = all;
    o.ctx.lend = &lend;
    o.ctx.lend_ctx = o;
    defer {
        o.ctx.lend = null;
        o.ctx.lend_ctx = null;
    }
    const v = o.t.attach(&o.ctx);
    if (!v.isOk()) {
        log.err("[inkling2] accelerator {s} failed at attach: {s}\n", .{ o.t.name.slice(), v.why.slice() });
        return error.Inkling2AccelAttach;
    }
}

/// At unload: the accelerator's `close`, and the process has none from then on if it was `o`.
pub fn close(o: *Open) void {
    o.t.close(&o.ctx);
    if (current.get().* == o) current.get().* = null;
    gpa.free(o.shapes);
    gpa.destroy(o);
}

const no_weight = abi.Verdict.refuse(.unsupported, "no such weight in this layer");

fn modeOf(l: *const Linear) ?abi.Mode {
    if (l.s.ctx == null) return .dense;
    return switch (l.mode) {
        .affine => .affine,
        .nvfp4 => .nvfp4,
        .mxfp4 => .mxfp4,
        .mxfp8 => .mxfp8,
        .gguf => null,
    };
}

fn linOf(L: *const Layer, s: Slot) ?*const Linear {
    return switch (s) {
        .q4 => if (L.join_q.built()) &L.join_q.lin else null,
        .kv => if (L.join_kv.built()) &L.join_kv.lin else null,
        .k => &L.k,
        .v => &L.v,
        .k_dyn => if (L.k_conv == .dynamic) &L.k_conv.dynamic.proj else null,
        .v_dyn => if (L.v_conv == .dynamic) &L.v_conv.dynamic.proj else null,
        .o => &L.o,
    };
}

/// `LoadCtx.lend`: weight `(layer, slot)` as the layer holds it, borrowed.
fn lend(ctx: ?*anyopaque, layer: u32, slot: u32, out: *abi.Weight) callconv(.c) abi.Verdict {
    const o: *const Open = @ptrCast(@alignCast(ctx orelse return no_weight));
    if (layer >= o.layers.len) return no_weight;
    const L = &o.layers[layer];
    if (slot < std.enums.values(Slot).len) {
        const l = linOf(L, @enumFromInt(@as(u3, @intCast(slot)))) orelse return no_weight;
        if (l.w.ctx == null) return no_weight;
        if (l.ext != null or l.rht != null or l.ternary or l.bias.ctx != null) return abi.Verdict.refuse(.unsupported, "an outside, rotated, ternary or biased projection");
        const m = modeOf(l) orelse return abi.Verdict.refuse(.unsupported, "a GGUF projection");
        out.* = .{ .w = .{ .ctx = l.w.ctx }, .scales = .{ .ctx = l.s.ctx }, .biases = .{ .ctx = l.b.ctx }, .mode = m, .bits = @intCast(l.bits), .group_size = l.group_size };
        return .ok;
    }
    const bank = switch (slot) {
        slot_gate_up => &L.gate_up,
        slot_down => &L.down,
        else => return no_weight,
    };
    const m: abi.Mode = if (bank.s.ctx == null) .dense else switch (bank.qp.mode) {
        .affine => .affine,
        .nvfp4 => .nvfp4,
        .mxfp4 => .mxfp4,
        .mxfp8 => .mxfp8,
        .gguf => return abi.Verdict.refuse(.unsupported, "a GGUF bank"),
    };
    out.* = .{ .w = .{ .ctx = bank.w.ctx }, .scales = .{ .ctx = bank.s.ctx }, .biases = .{ .ctx = bank.b.ctx }, .mode = m, .bits = @intCast(bank.qp.bits), .group_size = bank.qp.group_size };
    return .ok;
}

fn arr(x: Array) abi.Array {
    return .{ .ctx = x.ctx };
}

fn stream(g: *const Graph) abi.Stream {
    return .{ .ctx = g.s.ctx };
}

/// Whether a site call answered: `ok` yes, `unsupported` a decline (named once in the log), anything else an error.
fn answered(o: *const Open, comptime site: Site, v: abi.Verdict) !bool {
    if (v.isOk()) return true;
    if (v.code == .unsupported) {
        kernels.declined(.accelerator, if (v.why.len > 0) v.why.slice() else @tagName(site));
        return false;
    }
    log.err("[inkling2] accelerator {s} failed at {s}: {s}\n", .{ o.t.name.slice(), @tagName(site), v.why.slice() });
    return error.Inkling2AccelFailed;
}

fn live() ?*Open {
    return current.get().*;
}

/// `L`'s layer index in the attached load; null for a layer of another body (a test's fixture).
fn indexOf(o: *const Open, L: *const Layer) ?u32 {
    if (o.layers.len == 0) return null;
    const at = @intFromPtr(L);
    const lo = @intFromPtr(o.layers.ptr);
    if (at < lo or at >= lo + o.layers.len * @sizeOf(Layer)) return null;
    return @intCast((at - lo) / @sizeOf(Layer));
}

/// A prompt's attention read (`kernels.relativeWith`): `[1, S, H, hd]`, ungated; null where declined.
pub fn attnRead(g: *Graph, a: *const abi.AttnRead) !?Array {
    const o = live() orelse return null;
    const f = o.t.attn_read orelse return null;
    var out: abi.Array = .{};
    if (!try answered(o, .attn_read, f(o.ctx.state, a, stream(g), &out))) return null;
    kernels.engaged(.accel_attn_read);
    return try g.adopt(.{ .ctx = out.ctx });
}

/// A prompt's message gates (`kernels.gateAt`): `[n, S, D]` f32; null where declined.
pub fn gates(g: *Graph, a: Array, ms: Array, st: Array, forget: Array, message: Array, n: c_int, rows: c_int) !?Array {
    const o = live() orelse return null;
    const f = o.t.gates orelse return null;
    const in: abi.Gates = .{ .a = arr(a), .ms = arr(ms), .st = arr(st), .forget = arr(forget), .message = arr(message), .n = n, .rows = rows };
    var out: abi.Array = .{};
    if (!try answered(o, .gates, f(o.ctx.state, &in, stream(g), &out))) return null;
    kernels.engaged(.accel_gates);
    return try g.adopt(.{ .ctx = out.ctx });
}

/// `x` `[..., K]` of layer `L` through `slots` (at most 4): writes `outs[i]` `[..., N_i]` and returns true; false
/// where declined (nothing written).
pub fn project(g: *Graph, L: *const Layer, x: Array, slots: []const Slot, outs: []Array) !bool {
    const o = live() orelse return false;
    const f = o.t.project orelse return false;
    const layer = indexOf(o, L) orelse return false;
    std.debug.assert(slots.len <= 4 and outs.len == slots.len);
    var p: abi.Project = .{ .layer = layer, .n = @intCast(slots.len), .x = arr(x) };
    for (slots, 0..) |s, i| p.slots[i] = @intFromEnum(s);
    if (!try answered(o, .project, f(o.ctx.state, &p, stream(g)))) return false;
    for (outs, p.outs[0..outs.len]) |*y, got| y.* = try g.adopt(.{ .ctx = got.ctx });
    kernels.engaged(.accel_project);
    return true;
}

/// A prompt chunk's routed experts of layer `L` (`kernels.expertsWithConsts`): the down rows `[n, 1, D]` of each
/// sorted pair, in `sel`'s order; null where declined.
pub fn experts(g: *Graph, L: *const Layer, x: Array, token: Array, sel: Array, caps: Array, expert_scale: Array) !?Array {
    const o = live() orelse return null;
    const f = o.t.experts orelse return null;
    const layer = indexOf(o, L) orelse return null;
    const in: abi.Experts = .{ .layer = layer, .x = arr(x), .token = arr(token), .sel = arr(sel), .caps = arr(caps), .expert_scale = arr(expert_scale) };
    var out: abi.Array = .{};
    if (!try answered(o, .experts, f(o.ctx.state, &in, stream(g), &out))) return null;
    kernels.engaged(.accel_experts);
    return try g.adopt(.{ .ctx = out.ctx });
}

/// The dense `l` loading as `name` in the accelerator's layout (MLX's affine, `w`, scales and biases), its dense handle
/// released; null where it keeps the tensor dense. Another layout is refused by name.
pub fn dense(name: []const u8, l: Linear, s: mlx.mlx_stream) !?Linear {
    const o = live() orelse return null;
    const f = o.t.dense orelse return null;
    var w: abi.Weight = .{};
    if (!try answered(o, .dense, f(o.ctx.state, &.{ .name = .of(name), .w = arr(l.w) }, .{ .ctx = s.ctx }, &w))) return null;
    if (w.mode != .affine or w.scales.ctx == null or w.biases.ctx == null) {
        for ([_]abi.Array{ w.w, w.scales, w.biases }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(.{ .ctx = x.ctx });
        };
        log.err("[inkling2] accelerator {s} handed {s} back in a layout other than affine\n", .{ o.t.name.slice(), name });
        return error.Inkling2AccelDenseLayout;
    }
    _ = mlx.mlx_array_free(l.w);
    kernels.engaged(.accel_dense);
    return .{ .w = .{ .ctx = w.w.ctx }, .s = .{ .ctx = w.scales.ctx }, .b = .{ .ctx = w.biases.ctx }, .bits = w.bits, .group_size = w.group_size, .mode = .affine };
}

/// One draft block of the bundled drafter's Markov chain (`draft.Drafter`): its tokens and confidences `[steps]`;
/// null where declined.
pub fn markov(g: *Graph, m: *abi.Markov) !?[2]Array {
    const o = live() orelse return null;
    const f = o.t.markov orelse return null;
    if (!try answered(o, .markov, f(o.ctx.state, m, stream(g)))) return null;
    kernels.engaged(.accel_markov);
    return .{ try g.adopt(.{ .ctx = m.tokens.ctx }), try g.adopt(.{ .ctx = m.confidence.ctx }) };
}

/// `AttnRead`'s arrays from core's (`relativeWith`).
pub fn attnReadOf(q: Array, k: Array, v: Array, states: Array, relp: Array, sinks: Array, dims: struct { heads: c_int, kv_heads: c_int, window: c_int, rows: c_int, keys: c_int, r: c_int, pad_before: c_int, scale: f32 }) abi.AttnRead {
    return .{ .q = arr(q), .k = arr(k), .v = arr(v), .states = arr(states), .relp = arr(relp), .sinks = arr(sinks), .heads = dims.heads, .kv_heads = dims.kv_heads, .window = dims.window, .rows = dims.rows, .keys = dims.keys, .r = dims.r, .pad_before = dims.pad_before, .scale = dims.scale };
}

/// `Markov`'s arrays from core's (`draft.Drafter`).
pub fn markovOf(fields: struct { rnn: Array, rnn_bias: Array, fold: Array, fold_bias: Array, state: Array, prev_rows: Array, prev: Array, rows: Array, newest: Array, base: Array, steps: c_int, vocab: c_int, rank: c_int, softcap: f32 }) abi.Markov {
    return .{
        .rnn = arr(fields.rnn),             .rnn_bias = arr(fields.rnn_bias), .fold = arr(fields.fold), .fold_bias = arr(fields.fold_bias),
        .state = arr(fields.state),         .prev_rows = arr(fields.prev_rows), .prev = arr(fields.prev),    .rows = arr(fields.rows),
        .newest = arr(fields.newest),       .base = arr(fields.base),         .steps = fields.steps,     .vocab = fields.vocab,
        .rank = fields.rank,                .softcap = fields.softcap,
    };
}

// ── tests ──

const testing = std.testing;

// Bar: the geometry lists each layer's trunk slots its kind holds and both banks (no drafter: no Markov slots).
test "inkling2 accel: the geometry holds every layer's slots and banks at the config's shapes" {
    var c: Config = undefined;
    c.num_hidden_layers = 3;
    c.global = @splat(false);
    c.global[1] = true;
    c.core_start = 0;
    c.core_end = 0;
    c.hidden_size = 256;
    c.num_attention_heads = 4;
    c.num_key_value_heads = 2;
    c.head_dim = 64;
    c.d_rel = 16;
    c.sconv_kernel = 4;
    c.moe_intermediate_size = 128;
    c.num_experts = 8;
    c.vocab_size = 1000;
    c.draft = null;
    const shapes = try geometry(testing.allocator, &c);
    defer testing.allocator.free(shapes);
    // A sliding layer: q4, kv, o; a global one: q4, k, v, k_dyn, v_dyn, o; each with two banks.
    try testing.expectEqual(@as(usize, 3 + 2 + 6 + 2 + 3 + 2), shapes.len);
    for (shapes) |s| if (s.slot == slot_gate_up) try testing.expect(s.experts == 8 and s.n == 256 and s.k == 256);
    try testing.expectEqual(shape(&c, .o), [2]u32{ 256, 256 });
}

test "inkling2 accel: the load settings decline the accelerator only with accel false" {
    try testing.expect(!declinedBy(""));
    try testing.expect(!declinedBy("{\"accel\":true}"));
    try testing.expect(declinedBy("{\"accel\":false,\"mtp\":true}"));
}
