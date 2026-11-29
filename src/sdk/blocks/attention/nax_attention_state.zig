//! The host state of TurboNAX's NAX attention (`turbonax.nax_attention`), owned here so that under `-Dunits` the host
//! holds it.

/// Process-wide under `-Dunits` (sdk/util/shared.zig): one copy in the host.
pub const NaxCliState = struct {
    /// Set by `--int8-qk`.
    int8_qk_cli: bool = false,
};
pub const naxCli_shared = @import("../../util/shared.zig").Shared(NaxCliState, "nax_attention_cli", .{});
