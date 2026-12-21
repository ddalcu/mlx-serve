//! What a request asks of the sampler. Built by the host's handlers, read by the engine.

const mlx = @import("../../mlx/ffi.zig");
const Constraint = @import("../grammar/constraint.zig").Constraint;
const ThinkBound = @import("forced.zig").ThinkBound;
const ToolForce = @import("forced.zig").ToolForce;
const Bias = @import("../../abi/engine.zig").Bias;

/// Sampling parameters for token generation.
pub const SamplingParams = struct {
    temperature: f32 = 1.0,
    /// Temperature while inside an open think block (`think_bound.in_think`); null = always `temperature`.
    thinking_temperature: ?f32 = null,
    top_p: f32 = 1.0,
    top_k: u32 = 0, // 0 = disabled
    min_p: ?f32 = null,
    repeat_penalty: f32 = 1.0,
    presence_penalty: f32 = 0.0, // 0.0 = disabled
    /// OpenAI's: subtracted once per earlier occurrence of a token (0.0 = disabled).
    frequency_penalty: f32 = 0.0,
    /// OpenAI's `logit_bias`, owned by the request handler. Served by an engine that declares `Caps.logit_bias`.
    logit_bias: []const Bias = &.{},
    seed: ?u64 = null,
    /// Draw index under `seed`: every sample takes a fresh key.
    draw: u64 = 0,
    /// When non-null, generation is constrained to outputs that satisfy the
    /// grammar at byte level. Forces a synchronous sampling path (no lazy
    /// pipeline) since grammar advancement requires the realized token id.
    constraint: ?*Constraint = null,
    /// In-stream thinking budget (`ThinkBound`), owned by the request handler
    /// like `constraint`; null = no bound.
    think_bound: ?*ThinkBound = null,
    /// Forced tool-call opener (`ToolForce`), owned like `think_bound`.
    tool_force: ?*ToolForce = null,
    /// Reserved-token suppression mask: `[vocab]` bool, true = the sampler
    /// must never draw this id (reserved specials like `<|fim_hole|>`, which
    /// a degenerate distribution can rank top-5 at a collapsed position — a
    /// reserved marker in chat output is always a bug). Model-lifetime,
    /// OWNED by the Transformer (`suppress_mask`), non-owning here; wired by
    /// `Generator.initWithOptions` so every sampling path inherits it.
    /// Applied by both samplers and both stochastic-verify filters, fully
    /// lazy (`mlx_where` + -inf, no host sync); logprobs deliberately keep
    /// reading the RAW logits — the field reports the model, the mask is
    /// sampling policy. Null = no suppression (kill switch, no-template
    /// models, every non-suppressing arch).
    suppress_mask: ?mlx.mlx_array = null,
    /// Read only by `Generator.initWithOptions`, which then wires
    /// `Transformer.suppress_mask_cjk` instead of `suppress_mask`.
    suppress_cjk: bool = false,
    /// Seeded draws go through `keyed_sample`: a token's noise is a hash of
    /// (seed, position, id), so a draft shares the draw its verify row makes
    /// (row-exact archs, `ModelConfig.rowExactDecode`).
    keyed: bool = false,
    /// Absolute position of generated token 0 (the prompt length): a keyed
    /// draw's position is `position_base + draw`.
    position_base: u64 = 0,

    /// Penalties read the realized history, so they keep a request off the
    /// pipelined fast path, spec verify and batched decode.
    pub fn penalized(self: SamplingParams) bool {
        return self.repeat_penalty != 1.0 or self.presence_penalty != 0.0 or self.frequency_penalty != 0.0;
    }

    /// A grammar or a penalty reshapes the logits spec verify compares against.
    pub fn shapesLogits(self: SamplingParams) bool {
        return self.constraint != null or self.penalized();
    }

    /// Effective temperature for the current thinking phase, given the request's answer temperature.
    pub fn phaseTemperature(answer_temp: f32, thinking_temp: ?f32, tb: ?*const ThinkBound) f32 {
        const tt = thinking_temp orelse return answer_temp;
        const b = tb orelse return answer_temp;
        return if (b.in_think) tt else answer_temp;
    }

    /// Whether the same request must answer the same twice: greedy, or sampled under a seed. Such a request takes
    /// nothing an earlier request left (a drafter's state, its answer): rounds that line up otherwise verify rows
    /// whose logits part in the low bits, and a near-tie token flips.
    pub fn repeats(self: SamplingParams) bool {
        const think_stochastic = self.think_bound != null and (self.thinking_temperature orelse 0) >= 0.01;
        return self.seed != null or (self.temperature < 0.01 and !think_stochastic) or self.top_k == 1;
    }

    /// The largest logit rank this request's consumers can observe (`Forward.certified_k`): `top_k` bounds the
    /// draw shortlist at any temperature (the nucleus can't leave it), greedy reads rank 0, a top-N logprobs ask
    /// rides along. 0 = unbounded: unbounded stochastic sampling (the nucleus reads every row) or a bias/penalty
    /// that can reorder rows against the emitted logits (`logit_bias`, any token penalty: it lowers observed rows,
    /// which can lift a pruned row into the draw).
    pub fn certifiedLogitBound(self: SamplingParams, logprobs_n: u32) u32 {
        if (self.logit_bias.len != 0 or self.penalized()) return 0;
        const floor: u32 = @max(64, logprobs_n);
        if (self.top_k >= 1) return @max(self.top_k, floor);
        // Unbounded sampling keeps a row only while every phase is greedy.
        const greedy = self.temperature < 0.01 and (self.thinking_temperature == null or self.think_bound == null or self.thinking_temperature.? < 0.01);
        return if (greedy) floor else 0;
    }
};

test "SamplingParams: phaseTemperature and repeats respect thinking_temperature" {
    const testing = @import("std").testing;
    const forced = [_]u32{11};
    var tb = ThinkBound{ .budget = 100, .opener_id = 10, .closer_id = 11, .forced = &forced, .in_think = true };
    try testing.expectApproxEqAbs(@as(f32, 0.9), SamplingParams.phaseTemperature(0.6, 0.9, &tb), 1e-6);
    tb.in_think = false;
    try testing.expectApproxEqAbs(@as(f32, 0.6), SamplingParams.phaseTemperature(0.6, 0.9, &tb), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.6), SamplingParams.phaseTemperature(0.6, null, &tb), 1e-6);
    try testing.expect(!(SamplingParams{ .temperature = 0.0, .thinking_temperature = 0.9, .think_bound = &tb }).repeats());
    try testing.expect((SamplingParams{ .temperature = 0.0, .thinking_temperature = 0.9 }).repeats());
    try testing.expect((SamplingParams{ .temperature = 0.0, .thinking_temperature = 0.0, .think_bound = &tb }).repeats());
}

test "SamplingParams: certifiedLogitBound bounds only what the consumer reads" {
    const testing = @import("std").testing;
    const forced = [_]u32{11};
    var tb = ThinkBound{ .budget = 100, .opener_id = 10, .closer_id = 11, .forced = &forced, .in_think = true };
    // Greedy reads rank 0 (plus a logprobs ask); the floor keeps the screen's seeds a full dispatch.
    try testing.expectEqual(@as(u32, 64), (SamplingParams{ .temperature = 0 }).certifiedLogitBound(0));
    try testing.expectEqual(@as(u32, 96), (SamplingParams{ .temperature = 0 }).certifiedLogitBound(96));
    // top_k bounds the draw at any temperature — the nucleus can't leave it.
    try testing.expectEqual(@as(u32, 200), (SamplingParams{ .temperature = 0.7, .top_k = 200 }).certifiedLogitBound(0));
    try testing.expectEqual(@as(u32, 64), (SamplingParams{ .temperature = 0.7, .top_k = 3 }).certifiedLogitBound(0));
    // Unbounded stochastic sampling reads the full vocab; a think-phase temperature lift unbounds it too.
    try testing.expectEqual(@as(u32, 0), (SamplingParams{ .temperature = 0.7 }).certifiedLogitBound(0));
    try testing.expectEqual(@as(u32, 0), (SamplingParams{ .temperature = 0.0, .thinking_temperature = 0.9, .think_bound = &tb }).certifiedLogitBound(0));
    try testing.expectEqual(@as(u32, 64), (SamplingParams{ .temperature = 0.0, .thinking_temperature = 0.0, .think_bound = &tb }).certifiedLogitBound(0));
    // A bias/penalty arm can raise a pruned row into the draw — decline.
    const bias = [_]Bias{.{ .token = 1, .bias = 0.5 }};
    try testing.expectEqual(@as(u32, 0), (SamplingParams{ .temperature = 0, .logit_bias = &bias }).certifiedLogitBound(0));
    try testing.expectEqual(@as(u32, 0), (SamplingParams{ .temperature = 0, .repeat_penalty = 0.9 }).certifiedLogitBound(0));
    // A penalty > 1 lowers observed rows — a pruned row can be lifted into the draw all the same.
    try testing.expectEqual(@as(u32, 0), (SamplingParams{ .temperature = 0, .repeat_penalty = 1.1 }).certifiedLogitBound(0));
    try testing.expectEqual(@as(u32, 0), (SamplingParams{ .temperature = 0, .presence_penalty = 0.5 }).certifiedLogitBound(0));
}
