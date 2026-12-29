//! What a request asks of the sampler. Built by the host's handlers, read by the engine.

const mlx = @import("../../mlx/ffi.zig");
const Constraint = @import("../grammar/constraint.zig").Constraint;
const ThinkBound = @import("forced.zig").ThinkBound;
const ToolForce = @import("forced.zig").ToolForce;
const NameWindow = @import("name_window.zig").NameWindow;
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
    /// The declared-name trie a tool call's name is held to (`NameWindow`), owned like `think_bound`.
    tool_window: ?*NameWindow = null,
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
