//! The reader of a request as the server meters it, for tests of who wrote its words: the decoded total is counted where
//! `host/engines/stream.zig` counts it, the rest by the engine.

const std = @import("std");
const abi = @import("../abi/engine.zig");
const metrics = @import("../host/metrics/metrics.zig");
const Source = metrics.Drafts.Source;

pub const MeteredReader = struct {
    m: metrics.Metrics = .init(),
    /// The request (`abi.Event`'s id) that hangs up at its next word.
    leaves: ?u64 = null,

    /// `slot` tells this reader and these counters from here on; the reader outlives it.
    pub fn attach(r: *MeteredReader, slot: anytype) void {
        slot.metrics = &r.m;
        slot.sink = .{ .ctx = r, .event = event };
    }

    fn event(ctx: *anyopaque, request: u64, ev: *const abi.Event) callconv(.c) abi.Action {
        const r: *MeteredReader = @ptrCast(@alignCast(ctx));
        if (ev.kind != .tokens) return .go;
        r.m.generation_tokens_decoded_total.add(ev.tokens.len);
        return if (r.leaves == request) .stop else .go;
    }

    pub fn decoded(r: *const MeteredReader) u64 {
        return r.m.generation_tokens_decoded_total.load();
    }

    pub fn steps(r: *const MeteredReader, kind: metrics.StepKind) u64 {
        return r.m.decode_steps_total.getPtrConst(kind).load();
    }

    pub fn offered(r: *const MeteredReader, source: Source) u64 {
        return r.m.draft_tokens_offered_total.getPtrConst(source).load();
    }

    pub fn kept(r: *const MeteredReader, source: Source) u64 {
        return r.m.draft_tokens_kept_total.getPtrConst(source).load();
    }

    /// Every decoded word is either a step's own or a kept draft.
    pub fn expectAllTold(r: *const MeteredReader) !void {
        try std.testing.expectEqual(r.decoded(), r.steps(.round) + r.steps(.plain) + r.kept(.drafter) + r.kept(.copy));
    }
};
