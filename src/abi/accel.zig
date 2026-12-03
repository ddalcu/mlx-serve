//! The accelerator plugin table (`AccelTable`): an outside plugin that serves a model's inexact paths (lossy, or the
//! same math in another order) at the sites the model names, beside the model a built-in plugin serves. The model
//! stays exact: it calls the accelerator only at its sites, and a site the table leaves null, or a call the table
//! declines (`unsupported`), runs the model's own exact code. A model has at most one accelerator: the table claims by
//! `model_type`, and two equal claims serve neither (the host logs both names).
//!
//! A load runs `open` (before the model's weights: `dense` may answer while they load), then `attach` (the weights
//! loaded: `LoadCtx.lend` lends them), then any number of site calls on the GPU thread, then `close`. The numbering
//! of layers, slots and sites is the model's own (`docs/plugin-accel.md` lists inkling2's).

const std = @import("std");
const common = @import("common.zig");
const Host = @import("host.zig").Host;

pub const Span = common.Span;
pub const Str = common.Str;
pub const Verdict = common.Verdict;
pub const Array = common.Array;
pub const Stream = common.Stream;
pub const Claim = common.Claim;

pub const version: u32 = 1;

/// A weight the model can lend (`LoadCtx.lend`), in the model's numbering: `[n, k]`, or a routed bank of `experts`
/// such (`experts` > 0).
pub const Shape = extern struct {
    layer: u32 = 0,
    slot: u32 = 0,
    n: u32 = 0,
    k: u32 = 0,
    experts: u32 = 0,
};

/// Every weight the model can lend: the bill and the load read the same list.
pub const Geometry = extern struct {
    size: u32 = @sizeOf(Geometry),
    shapes: Span(Shape) = .{},
};

/// How a lent (or returned) weight is stored: dense `w` `[n, k]`, or MLX's quantized layout of `mode` (`w`, `scales`,
/// `biases`, `bits`, `group_size`, as `mlx_quantize` writes it).
pub const Mode = enum(u8) { dense, affine, mxfp4, nvfp4, mxfp8, _ };

pub const Weight = extern struct {
    size: u32 = @sizeOf(Weight),
    w: Array = .{},
    scales: Array = .{},
    biases: Array = .{},
    mode: Mode = .dense,
    bits: u8 = 0,
    group_size: u32 = 0,
};

pub const LoadCtx = extern struct {
    size: u32 = @sizeOf(LoadCtx),
    host: ?*const Host = null,
    stream: Stream = .{},
    model_dir: Str = .{},
    config_json: Str = .{},
    /// The model's load settings (`"accel":false` when the host declined the accelerator's bill).
    settings_json: Str = .{},
    geometry: *const Geometry,
    /// The host's preflight declined the accelerator's bill (`bill`): the load builds nothing it bills, and serves only
    /// the sites that hold no memory.
    declined: bool = false,
    /// From `attach` to the end of `attach`: the weight `(layer, slot)` of `geometry` as the model holds it, borrowed
    /// (the model owns it for the load's life). Null at `open`.
    lend: ?*const fn (ctx: ?*anyopaque, layer: u32, slot: u32, out: *Weight) callconv(.c) Verdict = null,
    lend_ctx: ?*anyopaque = null,
    /// The accelerator's per-load state: set by `open`, passed to every site, freed by `close`.
    state: ?*anyopaque = null,
};

/// The model's order-class schedules the accelerator asks for (the same kernels, run in another grouping).
pub const Schedules = packed struct(u32) {
    /// inkling2: the prompt's last chunk and its final span as one forward (`Caps.folds_prompt_tail`), and the head
    /// over that forward's last row alone.
    prompt_tail: bool = false,
    _: u31 = 0,
};

/// A prompt's attention read (inkling2: `kernels.relative`, bf16, head dim 128): `q` the rows' queries (inkling2's
/// `readStates` view, read through its strides as `[1, H, S, hd]`), `k` and `v`
/// `[1, Hkv, keys, hd]`, `states` the rows' clipped relative states `[1, S, H, 16]`, `relp` the bias projection
/// `[16, RP]` with `pad_before` zero columns before distance 0, `sinks` `[1, S, H]` f32. `out`: `[1, S, H, hd]`.
pub const AttnRead = extern struct {
    size: u32 = @sizeOf(AttnRead),
    q: Array = .{},
    k: Array = .{},
    v: Array = .{},
    states: Array = .{},
    relp: Array = .{},
    sinks: Array = .{},
    heads: i32 = 0,
    kv_heads: i32 = 0,
    /// 0 on a global layer.
    window: i32 = 0,
    rows: i32 = 0,
    keys: i32 = 0,
    /// The relative bias's width (the projection's unpadded columns).
    r: i32 = 0,
    pad_before: i32 = 0,
    scale: f32 = 0,
};

/// A looped layer's message gates over a prompt's rows (inkling2: `kernels.gateAt`): the streams `a` `[n, S, D]`, their
/// messages `ms`, the gates' state `st` `[n, S, rank]`, the forget and message projections `[n, D, rank]`. `out`:
/// `[n, S, D]` f32.
pub const Gates = extern struct {
    size: u32 = @sizeOf(Gates),
    a: Array = .{},
    ms: Array = .{},
    st: Array = .{},
    forget: Array = .{},
    message: Array = .{},
    n: i32 = 0,
    rows: i32 = 0,
};

/// One input's projections of a prompt chunk: `x` `[..., K]` through slots `slots[0..n]` of `layer`; the call writes
/// `outs[i]` `[..., N_i]` in x's dtype (new arrays). All or none: a declined call writes nothing.
pub const Project = extern struct {
    size: u32 = @sizeOf(Project),
    layer: u32 = 0,
    n: u32 = 0,
    slots: [4]u32 = @splat(0),
    x: Array = .{},
    outs: [4]Array = @splat(.{}),
};

/// A prompt chunk's routed experts of `layer` (inkling2: `kernels.expertsWithConsts`): `x` `[S, D]` the MLP's input
/// rows, `token` `[n]` the row of each sorted (row, pick) pair, `sel` `[n]` its expert, `caps` `[4]` f32 the SwiGLU's
/// caps, `expert_scale` the gate_up bank's per-expert scale `[experts]` (an NVFP4 pack's; empty: none). `out`: the down
/// projection of each pair `[n, 1, D]` in x's dtype, in the order of `sel`, before the pick sum.
pub const Experts = extern struct {
    size: u32 = @sizeOf(Experts),
    layer: u32 = 0,
    x: Array = .{},
    token: Array = .{},
    sel: Array = .{},
    caps: Array = .{},
    expert_scale: Array = .{},
};

/// A dense tensor `w` `[n, k]` the model is loading as `name`; the accelerator may hand it back in another layout
/// (`out`, owned by the model from then on).
pub const Dense = extern struct {
    size: u32 = @sizeOf(Dense),
    name: Str = .{},
    w: Array = .{},
};

/// One draft block of a bundled drafter's Markov chain (inkling2: `draft.Drafter`): `rnn` `[3R, 2R + 2H]` and
/// `rnn_bias`, the fold `[R, V]` and `fold_bias` `[V]`, the chain's `state`, the previous token's row source
/// `prev_rows`, its token `prev` `[1]`, the block rows `rows` `[1, steps, H]`, the newest mix `newest` `[1, 1, H]` and
/// the rows' head logits `base` `[1, steps, V]` f32. `tokens` and `confidence` `[steps]`, new arrays.
pub const Markov = extern struct {
    size: u32 = @sizeOf(Markov),
    rnn: Array = .{},
    rnn_bias: Array = .{},
    fold: Array = .{},
    fold_bias: Array = .{},
    state: Array = .{},
    prev_rows: Array = .{},
    prev: Array = .{},
    rows: Array = .{},
    newest: Array = .{},
    base: Array = .{},
    steps: i32 = 0,
    vocab: i32 = 0,
    rank: i32 = 0,
    softcap: f32 = 0,
    tokens: Array = .{},
    confidence: Array = .{},
};

/// An accelerator plugin's table, exported as `exportName(name, version)`. `claims`, `schedules` and `bill` never
/// reach MLX. Every site takes the load's `state` and the caller's stream; `unsupported` declines the call.
pub const AccelTable = extern struct {
    size: u32 = @sizeOf(AccelTable),
    version: u32 = version,
    name: Str,
    /// Claims the model of `model_type` (its whole config.json beside).
    claims: *const fn (model_type: Str, config_json: Str) callconv(.c) Claim,
    /// The schedules it asks the model for, read at parse.
    schedules: *const fn (config_json: Str) callconv(.c) Schedules,
    /// Resident bytes it builds beside the model at `geo`'s shapes under `settings_json`, each term an upper bound.
    bill: *const fn (geo: *const Geometry, config_json: Str, settings_json: Str) callconv(.c) u64,
    open: *const fn (ctx: *LoadCtx) callconv(.c) Verdict,
    /// The model's weights are loaded; `ctx.lend` lends them until it returns.
    attach: *const fn (ctx: *LoadCtx) callconv(.c) Verdict,
    close: *const fn (ctx: *LoadCtx) callconv(.c) void,
    attn_read: ?*const fn (state: ?*anyopaque, a: *const AttnRead, s: Stream, out: *Array) callconv(.c) Verdict = null,
    gates: ?*const fn (state: ?*anyopaque, a: *const Gates, s: Stream, out: *Array) callconv(.c) Verdict = null,
    project: ?*const fn (state: ?*anyopaque, a: *Project, s: Stream) callconv(.c) Verdict = null,
    experts: ?*const fn (state: ?*anyopaque, a: *const Experts, s: Stream, out: *Array) callconv(.c) Verdict = null,
    dense: ?*const fn (state: ?*anyopaque, a: *const Dense, s: Stream, out: *Weight) callconv(.c) Verdict = null,
    markov: ?*const fn (state: ?*anyopaque, a: *Markov, s: Stream) callconv(.c) Verdict = null,

    /// The smallest table the loader admits.
    pub const min_size: u32 = @sizeOf(AccelTable);
};

/// The sites, as a model names them (`Site.of` reads whether a table serves one).
pub const Site = enum { attn_read, gates, project, experts, dense, markov };

/// Whether `t` serves `site` (its pointer set).
pub fn serves(t: *const AccelTable, site: Site) bool {
    return switch (site) {
        .attn_read => t.attn_read != null,
        .gates => t.gates != null,
        .project => t.project != null,
        .experts => t.experts != null,
        .dense => t.dense != null,
        .markov => t.markov != null,
    };
}

// ── tests ──

const testing = std.testing;

test "abi accel: every struct opens with its size, and the table's name follows its head" {
    inline for (.{ Geometry, Weight, LoadCtx, AttnRead, Gates, Project, Experts, Dense, Markov, AccelTable }) |T|
        try testing.expectEqual(@as(usize, 0), @offsetOf(T, "size"));
    try testing.expectEqual(@as(usize, 4), @offsetOf(AccelTable, "version"));
    try testing.expectEqual(@as(usize, 8), @offsetOf(AccelTable, "name"));
}

test "abi accel: a table serves exactly the sites it sets" {
    const F = struct {
        fn read(_: ?*anyopaque, _: *const AttnRead, _: Stream, _: *Array) callconv(.c) Verdict {
            return .ok;
        }
    };
    const t: AccelTable = .{ .name = .of("t"), .claims = undefined, .schedules = undefined, .bill = undefined, .open = undefined, .attach = undefined, .close = undefined, .attn_read = &F.read };
    try testing.expect(serves(&t, .attn_read));
    inline for (.{ Site.gates, Site.project, Site.experts, Site.dense, Site.markov }) |s| try testing.expect(!serves(&t, s));
}
