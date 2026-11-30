//! nemotron_transcribe's forward working sets (amendments A2 and A8): its trunk is nemotron_h's hybrid stack (Mamba2,
//! attention, the routed MoE and the ReLU² MLP, one operation a layer). Every term is named from the config at the
//! activation dtype, each buffer at MLX's allocation size. The hybrid base (`sdk/bases/hybrid.zig`) evaluates at the
//! engine's served cadence and a layer's scope holds every array the layer makes until its eval point, so a prompt
//! forward's price is the largest group of layers between two eval points beside the stream, or the head's at the end;
//! a decode or verify forward is one graph whose command buffers hold each op's inputs, every layer's arrays at once.
//!
//! A Mamba2 layer runs MLX's fused step kernel where it serves the rows (`mamba2_decode.stepServes`: bf16 or f16
//! projections), else the op chain, whose rows each keep their scan state alive until the chunk's outputs are stacked.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const bill_alloc = @import("../../sdk/bill/alloc.zig");
const nh_config = @import("../nemotron_h/config.zig");
const run = @import("../../sdk/bases/run.zig");
const mlxComposesPrefill = @import("../../sdk/blocks/attention/attn256.zig").mlxComposesPrefill;
const stepServes = @import("../../sdk/blocks/ssm/mamba2_decode.zig").stepServes;

const a = bill_alloc.mlxAllocBytes;
const f32b: u64 = 4;
const tiny: u64 = 4;

const Geo = struct {
    e: u64,
    d: u64,
    inter: u64,
    h: u64,
    kvh: u64,
    hd: u64,
    vocab: u64,
    m: nh_config.Mamba,
    moe: nh_config.Moe,

    fn of(p: *const abi.Parsed) Geo {
        const c = nh_config.of(p);
        return .{ .e = bill_alloc.actBytes(p.shell.act_dtype), .d = c.hidden_size, .inter = c.intermediate_size, .h = c.num_attention_heads, .kvh = c.num_key_value_heads, .hd = c.head_dim, .vocab = c.vocab_size, .m = c.mamba, .moe = c.moe };
    }
};

/// Every layer's input norm and its seam's sum and the next layer's norm.
fn commonBytes(g: Geo, s: u64) u64 {
    return 3 * a(s * g.d * g.e);
}

/// A Mamba2 layer: the in projection and the out projection, the group norm's steps, and the scan by its path.
fn mambaBytes(g: Geo, s: u64) u64 {
    const m = g.m;
    const inner: u64 = @as(u64, m.heads) * m.head_dim;
    const gn: u64 = @as(u64, m.groups) * m.state;
    const cd = inner + 2 * gn;
    const proj = 2 * inner + 2 * gn + m.heads;
    var sum: u64 = a(s * proj * g.e) + 3 * a(s * inner * g.e) + a(s * g.d * g.e) + 4 * tiny;
    if (stepServes(@intCast(@min(s, std.math.maxInt(c_int))), @intCast(m.state), @intCast(m.head_dim), @intCast(m.heads), @intCast(m.groups), @intCast(m.kernel), g.e == 2)) {
        // The step kernel: the gated output, the last row's scan state and the conv window.
        sum += a(s * inner * g.e) + a(@as(u64, m.heads) * m.head_dim * m.state * f32b) + a((m.kernel - 1) * cd * g.e);
        return sum;
    }
    // The chain: the conv window and its output (and bias), dt's six f32 steps, and for every row the scan's decayed
    // state, its update, the next state and its read-out (each `[heads, head_dim, state]` f32, alive until the outputs
    // are stacked), the row's output, its B and C repeated over the heads; then the stacked rows, their f32 and
    // activation copies and the gate's three steps.
    const st: u64 = @as(u64, m.heads) * m.head_dim * m.state * f32b;
    const hp: u64 = @as(u64, m.heads) * m.head_dim;
    sum += a((s + m.kernel - 1) * cd * g.e) + 2 * a(s * cd * g.e) + 6 * a(s * m.heads * f32b);
    sum += s * (4 * a(st) + 5 * a(hp * f32b) + 2 * a(@as(u64, m.heads) * m.state * g.e) + 3 * a(@as(u64, m.heads) * f32b));
    sum += 2 * a(s * inner * f32b) + 4 * a(s * inner * g.e);
    return sum;
}

/// An attention layer (NoPE, GQA) over `keys` keys: q, k, v and their joined projection, the norms, the transposes,
/// the read, its merged heads and the out projection; where MLX composes it, the scores, masked scores, softmax and
/// mask.
fn attnBytes(g: Geo, s: u64, keys: u64) u64 {
    const qrow = a(s * g.h * g.hd * g.e);
    const kvrow = a(s * g.kvh * g.hd * g.e);
    var sum: u64 = a(s * (g.h * g.hd + 2 * g.kvh * g.hd) * g.e) + 5 * qrow + 6 * kvrow + a(s * g.d * g.e);
    const composed = if (s <= 8) switch (g.hd) {
        64, 96, 128, 256, 512 => false,
        else => true,
    } else mlxComposesPrefill(@intCast(g.hd));
    if (composed) sum += 3 * a(g.h * s * keys * g.e) + a(s * keys);
    return sum;
}

/// The routed MoE: the router's logits and its steps, the picks and their weights, the (row, pick) pairs sorted by
/// expert, the gathered rows, both gathers and the ReLU² between them, the weighted sum, the shared expert and the add.
fn moeBytes(g: Geo, s: u64) u64 {
    const k: u64 = g.moe.top_k;
    const n = s * k;
    const in_d: u64 = if (g.moe.latent > 0) g.moe.latent else g.d;
    var sum: u64 = 5 * a(s * g.moe.experts * f32b) + 2 * a(n * f32b) + 6 * a(n * f32b);
    if (g.moe.latent > 0) sum += a(s * in_d * g.e) + a(s * g.d * g.e);
    sum += a(n * in_d * g.e) + 3 * a(n * g.moe.intermediate * g.e) + 2 * a(n * in_d * g.e) + a(n * in_d * f32b);
    sum += a(s * in_d * f32b) + a(s * in_d * g.e);
    if (g.moe.shared_intermediate > 0) sum += 3 * a(s * g.moe.shared_intermediate * g.e) + a(s * g.d * g.e);
    return sum + a(s * g.d * g.e);
}

/// The ReLU² MLP: up, its rectification and square, down.
fn mlpBytes(g: Geo, s: u64) u64 {
    return 3 * a(s * g.inter * g.e) + a(s * g.d * g.e);
}

fn layerBytes(c: *const nh_config.Config, g: Geo, l: usize, s: u64, total: u64) u64 {
    return commonBytes(g, s) + switch (c.layers[l]) {
        .mamba2 => mambaBytes(g, s),
        .attention => attnBytes(g, s, total),
        .moe => moeBytes(g, s),
        .mlp => mlpBytes(g, s),
    };
}

/// The stream and the next layer's normed input.
fn heldBytes(g: Geo, s: u64) u64 {
    return 2 * a(s * g.d * g.e);
}

/// The final norm and the head over `rows` rows, its logits and their f32 copy.
fn headBytes(g: Geo, s: u64, rows: u64) u64 {
    return a(s * g.d * g.e) + a(rows * g.vocab * g.e) + a(rows * g.vocab * f32b);
}

/// The layers a prompt forward of `s` rows over `seq` keys runs between two eval points: the engine's served cadence
/// (a recurrent model's), every layer when it serves none.
pub fn layersInFlight(p: *const abi.Parsed, s: u64, seq: u64, kv_bits: u8) u32 {
    const c = nh_config.of(p);
    const dequant = kv_bits != 0 and kv_bits < 16;
    const every = run.servedEvalEvery(p.cache.ssm_state.entries > 0, c.head_dim, c.head_dim, c.num_attention_heads, c.num_key_value_heads, @intCast(@min(s, std.math.maxInt(u32))), seq, dequant);
    return if (every == 0) c.num_hidden_layers else @min(every, c.num_hidden_layers);
}

/// One prompt forward of `chunk` rows whose keys end at `seq`: the largest group of layers between two eval points
/// beside the stream, or the head's at the end. A one-row prompt is a decode forward.
pub fn prefillBytes(p: *const abi.Parsed, seq: u64, chunk: u64, kv_bits: u8) u64 {
    const s = @min(chunk, @max(seq, 1));
    if (s <= 1) return decodeBytes(p, seq, 1);
    const c = nh_config.of(p);
    const g = Geo.of(p);
    const every = layersInFlight(p, s, seq, kv_bits);
    const n = c.num_hidden_layers;
    var most: u64 = 0;
    var group: u64 = 0;
    for (0..n) |l| {
        group += layerBytes(c, g, l, s, seq);
        if ((l + 1) % every == 0 or l + 1 == n) {
            most = @max(most, group);
            group = 0;
        }
    }
    const head_rows: u64 = if (s > run.head_tail_rows) run.head_tail_rows else s;
    return heldBytes(g, s) + @max(most, headBytes(g, s, head_rows));
}

/// One decode or verify forward of `rows` rows whose keys end at `seq`: one graph, every layer's arrays at once and
/// the head over every row.
pub fn decodeBytes(p: *const abi.Parsed, seq: u64, rows: u64) u64 {
    const c = nh_config.of(p);
    const g = Geo.of(p);
    const s = @max(rows, 1);
    var sum: u64 = heldBytes(g, s) + headBytes(g, s, s);
    for (0..c.num_hidden_layers) |l| sum += layerBytes(c, g, l, s, seq);
    return sum;
}

// ── tests ──

const testing = std.testing;

fn parsed(p: *abi.Parsed) !void {
    const fixture = @import("../../sdk/testing/fixture.zig");
    const json = @import("../nemotron_h/plugin.zig").fixture_trunk_json;
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    try testing.expect(nh_config.parse(&dir, abi.Str.of(json), .{}, null, true, p).isOk());
}

// Bar: an f32 trunk's Mamba2 layer runs the op chain, whose per-row scan states grow with the rows; a bf16 one the step
// kernel, which keeps one; the prompt's price is its cadence group beside the stream; a decode step every layer's.
test "nemotron_transcribe bill: the Mamba2 path by dtype, a cadence group's layers, a decode step's every layer" {
    var p: abi.Parsed = .{};
    try parsed(&p);
    defer nh_config.freeParsed(&p);
    const c = nh_config.of(&p);
    const g = Geo.of(&p);
    try testing.expectEqual(@as(u64, 4), g.e);
    // The fixture's state (16) is not one the step kernel takes: the chain, at either dtype, growing with the rows.
    const chain = mambaBytes(g, 256);
    try testing.expect(mambaBytes(g, 512) > 2 * chain - chain / 8);
    // A state the kernel takes (128, head width 64): bf16 runs the step and keeps one scan state.
    var wide = g;
    wide.m.state = 128;
    wide.m.head_dim = 64;
    const f32_chain = mambaBytes(wide, 256);
    wide.e = 2;
    try testing.expect(mambaBytes(wide, 256) < f32_chain / 4);
    // Four layers ("M*E-"), cadence 4: one group.
    try testing.expectEqual(@as(u32, 4), layersInFlight(&p, 256, 256, 0));
    var all: u64 = 0;
    for (0..4) |l| all += layerBytes(c, g, l, 256, 256);
    try testing.expectEqual(heldBytes(g, 256) + all, prefillBytes(&p, 256, 256, 0));
    try testing.expectEqual(decodeBytes(&p, 1, 1), prefillBytes(&p, 1, 1, 0));
    try testing.expect(decodeBytes(&p, 4000, 1) > decodeBytes(&p, 1000, 1));
}
