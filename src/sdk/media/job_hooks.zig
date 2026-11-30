//! The engine's answers to a media job about its own claim, while it runs: set by the engine at the job's start,
//! cleared at its end. A file of its own so code in the plugin kit (the Neural Engine offload) reaches them without
//! the media job's other imports.

const Shared = @import("../util/shared.zig").Shared;

/// The room left inside the job's claim (its claim less what its account holds). Null = no reserve answers; the
/// machine's figure stands in.
pub const job_headroom = Shared(struct { f: ?*const fn () ?u64 = null }, "media_job_headroom", .{});

/// A claim of more bytes inside the job (host bytes the job builds beside its MLX buffers, the Neural Engine's
/// copies): true = claimed. Null = no reserve answers.
pub const job_claim = Shared(struct { f: ?*const fn (bytes: u64) bool = null }, "media_job_claim", .{});
