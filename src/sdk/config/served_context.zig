//! The served context: the largest prompt + reply one model serves, as one record. `host/registry/served_context.zig`
//! decides and writes it; every advertiser and enforcer reads `tokens` here and computes nothing of its own.

const std = @import("std");

pub const State = enum(u8) {
    decided,
    /// Known only once the runtime opens (a streamed plugin bank, an outside engine with no `context_for`).
    at_load,
    /// The load is refused by name (`why`): a per-model `ctx_size` above what the model serves.
    unservable,
};

/// Which limit set `tokens`; `/v1/models` names it in `meta.context_source`.
pub const Source = enum(u8) { model_max, memory, runtime, model_setting, launch_flag, launch_flag_clamped };

/// What serves the model.
pub const Runtime = enum(u8) { mlx, mlx_bank, ane, ds4, llama, outside };

pub const ServedContext = struct {
    /// Prompt + reply. `.decided`: what every reader serves. `.at_load`: the bound the load is asked to serve under,
    /// until the runtime's answer decides it. `.unservable`: 0.
    tokens: u32 = 0,
    state: State = .at_load,
    source: Source = .model_max,
    runtime: Runtime = .mlx,
    model_max: u32 = 0,
    /// The host sizer at the static ceiling; 0 = not applied (an engine bills its own memory).
    memory_limit: u32 = 0,
    /// The runtime's own answer; 0 = no limit of its own.
    runtime_limit: u32 = 0,
    /// The load key the record was decided under; 0 = never decided.
    key: u64 = 0,
    /// +1 each time the number this entry serves changes.
    epoch: u32 = 0,
    why_len: u16 = 0,
    /// The runtime's sentence, a clamp or the refusal.
    why_buf: [240]u8 = undefined,

    pub fn why(self: *const ServedContext) []const u8 {
        return self.why_buf[0..self.why_len];
    }

    pub fn setWhy(self: *ServedContext, comptime fmt: []const u8, args: anytype) void {
        const written: []const u8 = std.fmt.bufPrint(&self.why_buf, fmt, args) catch &self.why_buf;
        self.why_len = @intCast(written.len);
    }

    /// The number a row advertises; null until the runtime has answered.
    pub fn advertised(self: *const ServedContext) ?u32 {
        return if (self.state == .decided) self.tokens else null;
    }

    /// The operator's context as decided (0 = auto): what a runtime is asked to open before it answers.
    pub fn manualTokens(self: *const ServedContext) u32 {
        return if (self.manual() and self.state != .unservable) self.tokens else 0;
    }

    /// Set by an operator: what a load must serve or refuse, never a number the sizer may move.
    pub fn manual(self: *const ServedContext) bool {
        return switch (self.source) {
            .model_setting, .launch_flag, .launch_flag_clamped => true,
            else => false,
        };
    }
};
