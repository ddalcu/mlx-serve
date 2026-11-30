//! lfm3's forward working sets (amendment A2), every term named from the config at the activation dtype and each buffer
//! at MLX's allocation size. The shared decoder (`sdk/bases/decoder.zig`) evaluates at the engine's served cadence, and
//! a layer's scope holds every array the layer makes until its eval point, so a group of layers between two eval points
//! holds all their arrays at once: the price is the largest group's arrays beside the stream the forward carries, or
//! the head's at the end. A decode or verify forward is one graph: every layer's arrays.
//!
//! Attention whose head width MLX composes (`mlxComposesPrefill`, MLX's exact fused set) has its scores, masked scores,
//! softmax and their mask over the keys counted.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const bill_alloc = @import("../../sdk/bill/alloc.zig");
const config = @import("config.zig");
const run = @import("../../sdk/bases/run.zig");
const mlxComposesPrefill = @import("../../sdk/blocks/attention/attn256.zig").mlxComposesPrefill;

const a = bill_alloc.mlxAllocBytes;
const f32b: u64 = 4;

const Geo = struct {
    e: u64,
    d: u64,
    inter: u64,
    h: u64,
    kvh: u64,
    hd: u64,
    kt: u64,
    window: u64,
    vocab: u64,

    fn of(p: *const abi.Parsed) Geo {
        const c = config.of(p);
        return .{ .e = bill_alloc.actBytes(p.shell.act_dtype), .d = c.hidden_size, .inter = c.intermediate_size, .h = c.num_attention_heads, .kvh = c.num_key_value_heads, .hd = c.head_dim, .kt = c.conv_kernel, .window = c.sliding_window, .vocab = c.vocab_size };
    }
};

/// The norms, the residual seam and the gated MLP every layer runs: the input norm, the mixer's and the MLP's post
/// norms, the two seams' sums and norms, and the MLP's joined and split gate and up, its SwiGLU steps and its down.
fn commonBytes(g: Geo, s: u64) u64 {
    const row = a(s * g.d * g.e);
    return 7 * row + a(s * 2 * g.inter * g.e) + 5 * a(s * g.inter * g.e);
}

/// A gated short conv (`GatedConv`): the in projection, the gated input, its window over the kernel's rows before it
/// and the window's copy, the conv's output, the output gate and the out projection.
fn convBytes(g: Geo, s: u64) u64 {
    const row = a(s * g.d * g.e);
    return a(s * 3 * g.d * g.e) + 4 * row + 2 * a((s + g.kt - 1) * g.d * g.e);
}

/// Attention (`DecoderAttention`, gated per head) over `keys` keys: q, k, v and the gate's projections, the q and k norms
/// and their rotations, v's transpose, the read and its merged heads, the gate's sigmoid and product, the out
/// projection; where MLX composes it, its scores, the masked scores, the softmax and the mask; a sliding layer's band.
fn attnBytes(g: Geo, s: u64, keys: u64, sliding: bool) u64 {
    const qrow = a(s * g.h * g.hd * g.e);
    const kvrow = a(s * g.kvh * g.hd * g.e);
    var sum: u64 = 6 * qrow + 5 * kvrow + 2 * a(s * g.h * g.e) + a(s * g.d * g.e);
    if (mlxComposesPrefill(@intCast(g.hd)) or s <= 8) sum += 3 * a(g.h * s * keys * g.e) + a(s * keys);
    if (sliding) sum += a(s * keys * g.e);
    return sum;
}

fn layerBytes(c: *const config.Config, g: Geo, l: usize, s: u64, total: u64) u64 {
    return commonBytes(g, s) + switch (c.layers[l]) {
        .conv => convBytes(g, s),
        .full => attnBytes(g, s, total, false),
        .sliding => attnBytes(g, s, @min(total, g.window + s - 1), true),
    };
}

/// What the forward carries between layers: the stream and the next layer's normed input.
fn heldBytes(g: Geo, s: u64) u64 {
    return 2 * a(s * g.d * g.e);
}

/// The final norm and the head over `rows` rows: the logits and their f32 copy.
fn headBytes(g: Geo, s: u64, rows: u64) u64 {
    return a(s * g.d * g.e) + a(rows * g.vocab * g.e) + a(rows * g.vocab * f32b);
}

/// The layers a prompt forward of `s` rows over `seq` keys runs between two eval points: the engine's served cadence
/// for a model with conv state, every layer when it serves none.
pub fn layersInFlight(p: *const abi.Parsed, s: u64, seq: u64, kv_bits: u8) u32 {
    const c = config.of(p);
    const dequant = kv_bits != 0 and kv_bits < 16;
    const every = run.servedEvalEvery(p.cache.ssm_state.entries > 0, c.head_dim, c.head_dim, c.num_attention_heads, c.num_key_value_heads, @intCast(@min(s, std.math.maxInt(u32))), seq, dequant);
    return if (every == 0) c.num_hidden_layers else @min(every, c.num_hidden_layers);
}

/// One prompt forward of `chunk` rows whose keys end at `seq`: the largest group of layers between two eval points
/// beside the stream, or the head's at the end.
pub fn prefillBytes(p: *const abi.Parsed, seq: u64, chunk: u64, kv_bits: u8) u64 {
    const s = @min(chunk, @max(seq, 1));
    if (s <= 1) return decodeBytes(p, seq, 1);
    const c = config.of(p);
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

/// One decode or verify forward of `rows` rows whose keys end at `seq`: one graph, every layer's arrays and the head over
/// every row.
pub fn decodeBytes(p: *const abi.Parsed, seq: u64, rows: u64) u64 {
    const c = config.of(p);
    const g = Geo.of(p);
    const s = @max(rows, 1);
    var sum: u64 = heldBytes(g, s) + headBytes(g, s, s);
    for (0..c.num_hidden_layers) |l| sum += layerBytes(c, g, l, s, seq);
    return sum;
}

// ── tests ──

const testing = std.testing;

// Bar: the price is a cadence group's layers beside the stream, from the config: the fixture's head width (16) is one
// MLX composes, so its attention layers' scores over the keys are counted and grow with them.
test "lfm3 bill: a prompt forward is a cadence group's layers beside the stream; composed attention's scores grow with the keys" {
    const fixture = @import("../../sdk/testing/fixture.zig");
    const plugin = @import("plugin.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const fx = try plugin.conformanceFixture(arena.allocator());
    const cfg_json = fx.files[0].bytes;
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = cfg_json }} };
    const dir = mem.packDir();
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&dir, abi.Str.of(cfg_json), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);
    const g = Geo.of(&p);
    try testing.expect(mlxComposesPrefill(@intCast(g.hd)));
    // Three layers, cadence 4: one group of all three.
    try testing.expectEqual(@as(u32, 3), layersInFlight(&p, 256, 256, 0));
    const c = config.of(&p);
    var all: u64 = 0;
    for (0..3) |l| all += layerBytes(c, g, l, 256, 256);
    try testing.expectEqual(heldBytes(g, 256) + all, prefillBytes(&p, 256, 256, 0));
    // A later chunk over more keys holds more: the full layer's scores.
    try testing.expect(prefillBytes(&p, 4096, 256, 0) > prefillBytes(&p, 256, 256, 0));
    try testing.expectEqual(decodeBytes(&p, 1, 1), prefillBytes(&p, 1, 1, 0));
}
