//! inkling2's forward working sets (amendment A2), every term named from the config and each buffer at MLX's allocation
//! size. A prompt forward evaluates at the engine's served cadence (`Forward.eval_every`, `run.servedEvalEvery`), so the
//! visits between two eval points are in flight together: the price is the largest group's visits' arrays beside what
//! the forward holds across visits, or the head's at the end. A decode or verify forward is one graph: every visit's
//! arrays the conv state reads at the end stay alive until then, beside the largest visit's own arrays.
//!
//! A visit's arrays are every array its graph makes on the GPU kernel path (`kernels.visit`): the stream kernel's
//! outputs, the projections, the prep kernel's outputs, the read's inputs and result, the mid kernel's outputs and the
//! router's logits, the experts' pairs, gathers and sums. They are counted all at once: the visit's scope holds them
//! until the visit's eval point.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const bill_alloc = @import("../../sdk/bill/alloc.zig");
const config = @import("config.zig");
const kernels = @import("kernels.zig");
const layers = @import("layers.zig");
const run = @import("../../sdk/bases/run.zig");

const a = bill_alloc.mlxAllocBytes;
const f32b: u64 = 4;
/// A launch's output a path leaves unused (`kernels.unused`), and a launch's small parameter vector.
const tiny: u64 = 4;

/// The geometry the terms read, in elements; `e` the activation dtype's bytes.
const Geo = struct {
    e: u64,
    d: u64,
    h: u64,
    hd: u64,
    kvh: u64,
    kv: u64,
    dr: u64,
    kt: u64,
    top_k: u64,
    inter: u64,
    experts: u64,
    rank: u64,
    vpad: u64,
    vreal: u64,
    window: u64,
    extent: u64,

    fn of(p: *const abi.Parsed) Geo {
        const c = config.of(p);
        return .{
            .e = bill_alloc.actBytes(p.shell.act_dtype),
            .d = c.hidden_size,
            .h = c.num_attention_heads,
            .hd = c.head_dim,
            .kvh = c.num_key_value_heads,
            .kv = c.kvDim(),
            .dr = c.d_rel,
            .kt = c.sconv_kernel,
            .top_k = c.top_k,
            .inter = c.moe_intermediate_size,
            .experts = c.num_experts,
            .rank = c.gate_rank,
            .vpad = c.vocab_size,
            .vreal = c.unpadded_vocab_size,
            .window = c.sliding_window,
            .extent = c.rel_extent,
        };
    }
};

/// What a visit is: its layer's kind, whether it opens a depth block over `blocks` open ones, whether it reads a loop
/// pass's messages.
const Visit = struct { global: bool, boundary: bool, messaged: bool, blocks: u64 };

fn visitOf(c: *const config.Config, v: u32, blocks: u64) Visit {
    const at = c.visit(v);
    return .{ .global = c.global[at.layer], .boundary = at.layer % c.block_every == 0, .messaged = at.pass > 0, .blocks = blocks };
}

/// The keys a visit's read sees when its `s` rows make the sequence `total` long (`band.view`).
fn keysOf(g: Geo, vi: Visit, total: u64, s: u64) u64 {
    if (vi.global or g.window == 0) return total;
    return @min(total, g.window + s - 1);
}

/// The stream kernel and the projections (`kernels.pre`, `layers.projections`): the joined and the split projections
/// both counted, as the pack's layout decides which the load builds.
fn preBytes(g: Geo, vi: Visit, s: u64) u64 {
    const e = g.e;
    var sum: u64 = a(s * g.d * f32b) + 4 * tiny;
    const j: u64 = if (vi.global or vi.messaged) 3 else 1;
    if (vi.messaged) {
        // The messaged streams `[3, S, D]`, messages `[4, S, D]`, gate inputs `[3, S, 2D]` (counted f32), their state,
        // the gates' projected forget and message, the gate kernel's and the norm kernel's outputs.
        sum += a(3 * s * g.d * f32b) + a(4 * s * g.d * f32b) + a(3 * s * 2 * g.d * f32b) + a(3 * s * g.rank * f32b);
        if (s > kernels.small_rows) sum += a(3 * s * g.rank * f32b) + 2 * a(3 * g.d * g.rank * f32b) + 2 * a(3 * s * g.d * f32b);
        sum += a(3 * s * g.d * f32b) + a(3 * s * g.d * e) + tiny;
    } else sum += a(j * s * g.d * e);
    // q, gate, r, sink and k, v: the joined result and its parts.
    const qw = 2 * g.h * g.hd + g.h * g.dr + g.h;
    sum += a(s * qw * e) + 2 * a(s * g.h * g.hd * e) + a(s * g.h * g.dr * e) + a(s * g.h * e);
    sum += a(s * 2 * g.kv * e) + 2 * a(s * g.kv * e);
    // A global layer's projected conv taps.
    if (vi.global) sum += 2 * a(s * g.kvh * g.kt * e);
    return sum;
}

/// The prep kernel's outputs (`kernels.prep`): q, the gate's sigmoid (f32), k, v, and at one row the bias over `keys`
/// keys, at more the relative states.
fn prepBytes(g: Geo, s: u64, keys: u64) u64 {
    const e = g.e;
    var sum: u64 = a(s * g.h * g.hd * e) + a(s * g.h * g.hd * f32b) + 2 * a(g.kvh * s * g.hd * e) + 6 * tiny;
    sum += if (s == 1) a(g.h * keys * e) + tiny else a(s * g.h * g.dr * e) + tiny;
    return sum;
}

/// A read's inputs (`kernels.readInputs`): q contiguous, the log-scaled q and states on a global layer, the bias rows
/// and the sinks.
fn readInputBytes(g: Geo, vi: Visit, s: u64) u64 {
    const e = g.e;
    const r: u64 = if (vi.global) g.extent else g.window;
    var sum: u64 = a(s * g.h * g.hd * e) + a(s * g.h * r * e) + a(g.dr * r * e) + 2 * a(s * g.h * f32b);
    if (vi.global) sum += a(s * f32b) + 2 * a(s * g.h * g.hd * f32b) + a(s * g.h * g.hd * e) + 2 * a(s * g.h * g.dr * f32b) + a(s * g.h * g.dr * e);
    return sum;
}

/// The read (`kernels.attend`): one row's attention under its bias; a few rows' split read or masked attention over the
/// keys with a zero key joined (each with the scores of a composed attention); a prompt's flash read. `open`: a verify's rows read the cache's rows with their own
/// joined behind them (`cached` rows held).
fn attendBytes(g: Geo, vi: Visit, s: u64, keys: u64, open: bool) u64 {
    const e = g.e;
    const out = a(s * g.h * g.hd * e);
    // A masked attention MLX composes (a head width its fused kernels do not take): the scores, the masked scores and
    // their softmax, f32, over the keys and the sink.
    const scores = 3 * a(g.h * s * (keys + 1) * f32b);
    if (s == 1) return 2 * out + scores;
    var sum: u64 = readInputBytes(g, vi, s) + 2 * out + 4 * tiny;
    if (open) sum += 2 * a(g.kvh * (keys + s) * g.hd * e);
    if (s >= kernels.split_from and s <= kernels.split_rows and e == 2) {
        const splits = (keys + kernels.split_keys - 1) / kernels.split_keys;
        sum += a(splits * s * g.h * g.hd * f32b) + a(splits * s * g.h * 2 * f32b);
    }
    if (s <= kernels.small_rows) sum += 2 * a(g.kvh * (keys + 1) * g.hd * e) + 2 * a(g.kvh * g.hd * e) + a(g.h * s * (keys + 1) * e) + scores;
    return sum;
}

/// The output projection and the mid kernel (`kernels.mid`): the residual, the MLP input and the router's input, the
/// router's logits, a loop pass's gate, and the stack a boundary opens over `blocks` blocks.
fn midBytes(g: Geo, vi: Visit, s: u64) u64 {
    const e = g.e;
    var sum: u64 = a(s * g.d * e) + a(s * g.d * f32b) + a(s * g.d * e) + a(s * g.d * f32b) + a(s * g.experts * f32b) + 3 * tiny;
    if (vi.messaged) {
        sum += a(s * g.d * f32b) + a(s * 2 * g.d * f32b) + a(s * g.rank * f32b) + a(s * g.d * f32b) + a(s * g.d * e) + a(s * g.experts * f32b);
        if (s > kernels.small_rows) sum += a(s * g.rank * f32b) + 2 * a(g.d * g.rank * f32b) + 2 * a(s * g.d * f32b);
    }
    if (vi.boundary and vi.blocks > 0) sum += a(s * (vi.blocks + 1) * g.d * f32b);
    return sum;
}

/// The experts (`kernels.experts`, MLX's gather path, the widest): the picks and weights, the (row, pick) pairs sorted
/// by expert, the gate_up and down gathers (with the fp16 copies an older GPU's bf16 gather takes), the SwiGLU, the
/// weighted sum and the MLP's output.
fn expertBytes(g: Geo, s: u64) u64 {
    const e = g.e;
    const n = s * g.top_k;
    var sum: u64 = 2 * a(s * g.top_k * f32b) + 8 * tiny;
    if (n < layers.sort_from) {
        sum += a(n * g.d * e) + a(n * f32b);
    } else sum += 4 * a(n * f32b) + a(n * g.d * e);
    sum += a(n * 2 * g.inter * e) + a(n * g.inter * e) + a(n * g.d * e);
    if (e == 2) sum += a(n * g.d * 2) + a(n * 2 * g.inter * 2) + a(n * g.inter * 2) + a(n * g.d * 2);
    sum += 2 * a(s * g.d * e);
    return sum;
}

/// Every array one visit makes at `s` rows whose keys end at `total`.
fn visitBytes(g: Geo, vi: Visit, s: u64, total: u64, open: bool) u64 {
    const keys = keysOf(g, vi, total, s);
    return preBytes(g, vi, s) + prepBytes(g, s, keys) + attendBytes(g, vi, s, keys, open) + midBytes(g, vi, s) + expertBytes(g, s);
}

/// What a whole-graph forward keeps of one visit until its end: the conv state's inputs (the k and v projections, the
/// output projection, the MLP output, which holds the visit's stream beside it).
fn heldToEnd(g: Geo, s: u64) u64 {
    return 2 * a(s * g.kv * g.e) + 3 * a(s * g.d * g.e);
}

/// The final stream kernel and the head over `head_rows` rows: the padded logits, the real ones in f32 and the soft
/// cap's steps.
fn headBytes(g: Geo, s: u64, head_rows: u64) u64 {
    return a(s * g.d * g.e) + a(s * g.d * f32b) + 4 * tiny + a(head_rows * g.vpad * g.e) + 4 * a(head_rows * g.vreal * f32b);
}

/// The drafter's taps a forward keeps (the stream entering each tap visit, its MLP sibling beside it) and the rows it
/// hands the drafter's ring, the old ring beside the new one; 0 without a drafter.
fn tapBytes(c: *const config.Config, g: Geo, s: u64) u64 {
    const d = c.draft orelse return 0;
    const taps: u64 = d.tap_count;
    const keep: u64 = d.window -| 1;
    return (taps -| 1) * 2 * a(s * g.d * g.e) + a(s * taps * g.d * g.e) + a((keep + s) * taps * g.d * g.e) + a(keep * taps * g.d * g.e);
}

/// A visit-by-visit walk of what the forward holds between visits: the stream (and its MLP sibling), the newest block
/// stack, the loop's saved input and stack, and a later pass's bank and its normed output.
const Walk = struct {
    c: *const config.Config,
    g: Geo,
    s: u64,
    blocks: u64 = 0,
    loop_blocks: u64 = 0,
    bank_blocks: u64 = 0,
    in_loop: bool = false,
    pass: u32 = 0,

    fn stack(w: *const Walk, n: u64) u64 {
        if (n == 0) return 0;
        // The first block is the first visit's normed stream, which holds its stream kernel's outputs beside it.
        if (n == 1) return a(w.s * w.g.d * f32b) + a(3 * w.s * w.g.d * w.g.e) + 4 * tiny;
        return a(w.s * n * w.g.d * f32b);
    }

    fn held(w: *const Walk) u64 {
        const g = w.g;
        var sum: u64 = 2 * a(w.s * g.d * g.e) + w.stack(w.blocks);
        if (w.in_loop) sum += 2 * a(w.s * g.d * g.e) + (if (w.loop_blocks != w.blocks) w.stack(w.loop_blocks) else 0);
        if (w.pass > 0) sum += w.stack(w.bank_blocks) + a(w.s * g.d * f32b);
        return sum + tapBytes(w.c, g, w.s);
    }

    /// Moves to visit `v`, before it runs: a loop pass's start resets the stack to the loop's and makes the bank.
    fn enter(w: *Walk, v: u32) Visit {
        const c = w.c;
        const at = c.visit(v);
        if (c.core() > 0 and at.layer == c.core_start) {
            if (at.pass == 0) {
                w.in_loop = true;
                w.loop_blocks = w.blocks;
            } else {
                w.bank_blocks = w.blocks;
                w.blocks = w.loop_blocks;
            }
            w.pass = at.pass;
        }
        return visitOf(c, v, w.blocks);
    }

    fn leave(w: *Walk, vi: Visit) void {
        if (vi.boundary) w.blocks += 1;
    }
};

/// The visits a prompt forward of `s` rows over `seq` keys runs between two eval points: the engine's served cadence
/// for a recurrent model (inkling2's conv state), every visit when it serves none.
pub fn visitsInFlight(p: *const abi.Parsed, s: u64, seq: u64, kv_bits: u8) u32 {
    const c = config.of(p);
    const dequant = kv_bits != 0 and kv_bits < 16;
    const every = run.servedEvalEvery(true, c.head_dim, c.head_dim, c.num_attention_heads, c.num_key_value_heads, @intCast(@min(s, std.math.maxInt(u32))), seq, dequant);
    return if (every == 0) c.visits() else @min(every, c.visits());
}

/// One prompt forward of `chunk` rows whose keys end at `seq` at `kv_bits`: for each group of visits between two eval
/// points, their arrays beside the most the forward holds across them; or the head's at the end beside what it holds
/// then. A one-row prompt is a decode forward.
pub fn prefillBytes(p: *const abi.Parsed, seq: u64, chunk: u64, kv_bits: u8) u64 {
    const s = @min(chunk, @max(seq, 1));
    if (s <= 1) return decodeBytes(p, seq, 1, false);
    const c = config.of(p);
    const g = Geo.of(p);
    const every = visitsInFlight(p, s, seq, kv_bits);
    var w: Walk = .{ .c = c, .g = g, .s = s };
    var most: u64 = 0;
    var group: u64 = 0;
    var group_held: u64 = 0;
    const n = c.visits();
    for (0..n) |v| {
        const vi = w.enter(@intCast(v));
        group_held = @max(group_held, w.held());
        group += visitBytes(g, vi, s, seq, false);
        w.leave(vi);
        if ((v + 1) % every == 0 or v + 1 == n) {
            most = @max(most, group_held + group);
            group = 0;
            group_held = 0;
        }
    }
    const head_rows: u64 = if (s > run.head_tail_rows) run.head_tail_rows else s;
    return @max(most, w.held() + headBytes(g, s, head_rows));
}

/// One decode or verify forward of `rows` rows whose keys end at `seq`, one graph: the stream and stacks, every visit's
/// arrays the conv state reads at the end, the largest visit's own arrays, and the head over every row. `open`: a
/// draft verify, whose visits join the cache's rows with their own and keep their keys, values and conv window for
/// the finish.
pub fn decodeBytes(p: *const abi.Parsed, seq: u64, rows: u64, open: bool) u64 {
    const c = config.of(p);
    const g = Geo.of(p);
    const s = @max(rows, 1);
    var w: Walk = .{ .c = c, .g = g, .s = s };
    var to_end: u64 = 0;
    var most: u64 = 0;
    var held: u64 = 0;
    for (0..c.visits()) |v| {
        const vi = w.enter(@intCast(v));
        held = @max(held, w.held());
        most = @max(most, visitBytes(g, vi, s, seq, open));
        to_end += heldToEnd(g, s);
        // A draft verify keeps, for its finish, each visit's keys and values and its conv window (the state before
        // its rows, then every row's conv inputs, f32: `kernels.Open`).
        if (open) to_end += 2 * a(g.kvh * s * g.hd * g.e) + a((g.kt - 1 + s) * (2 * g.kv + 2 * g.d) * f32b);
        w.leave(vi);
    }
    // A one-row step's prep outputs include each visit's bias over its keys, which the step's command buffers hold
    // until their handlers are released (amendment A7's decode race; the rows' share is `writeRetained`'s).
    var race: u64 = 0;
    if (s == 1) for (0..c.visits()) |v| {
        race += a(g.h * keysOf(g, visitOf(c, @intCast(v), 0), seq, 1) * g.e);
    };
    return @max(held, w.held()) + to_end + most + headBytes(g, s, s) + race;
}

/// The buffers beyond K and V a decode or verify step's write keeps alive until its command buffer's handler is
/// released (`Bill.write_retained`, amendments A6 and A7): the prep kernel's other outputs, which share its lifetime, at
/// every visit (q, the gate's sigmoid in f32, the relative states, and a 4 B unused output). None where the kernels do
/// not run, whose K and V are outputs of their own. A one-row step's bias over the keys is in `decodeBytes`.
pub fn writeRetained(p: *const abi.Parsed, out: *abi.Bill) void {
    if (!config.fusedOn()) return;
    const c = config.of(p);
    const g = Geo.of(p);
    const n: u32 = c.visits();
    out.write_retained[0] = .{ .count = n, .row_bytes = g.h * g.hd * g.e };
    out.write_retained[1] = .{ .count = n, .row_bytes = g.h * g.hd * f32b };
    out.write_retained[2] = .{ .count = n, .row_bytes = g.h * g.dr * g.e };
    out.write_retained[3] = .{ .count = n, .fixed_bytes = tiny };
    out.write_retained_count = 4;
}

// ── tests ──

/// The most a 256-row-style forward of `s` rows holds across visits (the stream, stacks, loop and bank).
fn prefillHeld(p: *const abi.Parsed, s: u64) u64 {
    const c = config.of(p);
    var w: Walk = .{ .c = c, .g = Geo.of(p), .s = s };
    var most: u64 = 0;
    for (0..c.visits()) |v| {
        const vi = w.enter(@intCast(v));
        most = @max(most, w.held());
        w.leave(vi);
    }
    return most;
}

const testing = std.testing;

fn parsed(json: []const u8, p: *abi.Parsed) !void {
    const fixture = @import("../../sdk/testing/fixture.zig");
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    try testing.expect(config.parse(&dir, abi.Str.of(json), .{}, null, true, p).isOk());
}

// Bar: the prompt price is the visits between two eval points beside what the forward holds, every term from the
// geometry: at 256 rows the engine serves cadence 4, so four visits' arrays and the held stream, stacks, loop input and
// bank, each buffer rounded.
test "inkling2 bill: a prompt forward is a cadence group's visits beside what the forward holds, from the config" {
    var p: abi.Parsed = .{};
    try parsed(config.fixture_config_f32, &p);
    defer config.freeParsed(&p);
    const c = config.of(&p);
    const g = Geo.of(&p);
    try testing.expectEqual(@as(u64, 4), g.e);
    const ws = prefillBytes(&p, 256, 256, 0);
    // The engine serves cadence 4 here: four visits in flight, so the price passes any four visits' arrays together.
    try testing.expectEqual(@as(u32, 4), visitsInFlight(&p, 256, 256, 0));
    var largest: u64 = 0;
    var w: Walk = .{ .c = c, .g = g, .s = 256 };
    for (0..c.visits()) |v| {
        const vi = w.enter(@intCast(v));
        largest = @max(largest, visitBytes(g, vi, 256, 256, false));
        w.leave(vi);
    }
    try testing.expect(ws > largest);
    try testing.expect(ws <= 4 * largest + 4 * prefillHeld(&p, 256));
    // Under the engine's eval rows the forward is one graph: every visit in flight.
    try testing.expectEqual(c.visits(), visitsInFlight(&p, 16, 16, 0));
    // A bf16 pack's arrays are half as wide where they hold activations.
    var pb: abi.Parsed = .{};
    try parsed(config.fixture_config, &pb);
    defer config.freeParsed(&pb);
    try testing.expect(prefillBytes(&pb, 256, 256, 0) < ws);
    // A one-row prompt is priced as a decode forward.
    try testing.expectEqual(decodeBytes(&p, 1, 1, false), prefillBytes(&p, 1, 1, 0));
}

// Bar: a decode forward keeps every visit's conv-state inputs to its end, beside the largest visit; a draft verify adds
// the cache's rows its visits join with their own, so it grows with the keys.
test "inkling2 bill: a decode forward holds each visit's conv inputs to the end; a verify's joined keys grow with the context" {
    var p: abi.Parsed = .{};
    try parsed(config.fixture_config_f32, &p);
    defer config.freeParsed(&p);
    const g = Geo.of(&p);
    const one = decodeBytes(&p, 1000, 1, false);
    try testing.expect(one >= 16 * heldToEnd(g, 1));
    try testing.expect(decodeBytes(&p, 4000, 8, true) > decodeBytes(&p, 1000, 8, true));
    try testing.expect(decodeBytes(&p, 1000, 8, true) > decodeBytes(&p, 1000, 8, false));
}

test "inkling2 bill: a step's retained buffers are the prep kernel's other outputs at every visit" {
    var p: abi.Parsed = .{};
    try parsed(config.fixture_config_f32, &p);
    defer config.freeParsed(&p);
    var b: abi.Bill = .{};
    writeRetained(&p, &b);
    if (!config.fusedOn()) return testing.expectEqual(@as(usize, 0), b.writeRetained().len);
    // 16 visits each: q 4 x 16 f32, the gate's sigmoid 4 x 16 f32, relative states 4 x 4 f32 a row, and a 4 B output.
    const e = b.writeRetained();
    try testing.expectEqual(@as(usize, 4), e.len);
    for (e) |x| try testing.expectEqual(@as(u32, 16), x.count);
    try testing.expectEqual(@as(u64, 256), e[0].row_bytes);
    try testing.expectEqual(@as(u64, 256), e[1].row_bytes);
    try testing.expectEqual(@as(u64, 64), e[2].row_bytes);
    try testing.expectEqual(@as(u64, 4), e[3].fixed_bytes);
    // A one-row step prices each visit's bias over its keys: more keys, more bytes.
    try testing.expect(decodeBytes(&p, 4000, 1, false) > decodeBytes(&p, 1000, 1, false));
}
