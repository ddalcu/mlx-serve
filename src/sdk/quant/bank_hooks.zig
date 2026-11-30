//! The engine's answers to a streamed bank's fill at a load (the `Host.bank_room` / `Host.bank_claim` entries): set by
//! the engine at start, read by the host table. A file of its own so the host table reaches them without the engine.

const Shared = @import("../util/shared.zig").Shared;

/// The bytes a claim on the loading model can take now, beside every other owner's footprint. Null = no reserve.
pub const room = Shared(struct { f: ?*const fn () u64 = null }, "bank_fill_room", .{});

/// The claim of the bytes a bank will fill, before it allocates: true = claimed on the loading model.
pub const claim = Shared(struct { f: ?*const fn (bytes: u64) bool = null }, "bank_fill_claim", .{});
