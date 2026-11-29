//! The host state of TurboNAX's lane GEMM (`turbonax.lane_qmm`), owned here so that under `-Dunits` the host holds it.

const std = @import("std");

/// Owners whose tiled weights take the int8 prefill. Shared: the engine keys the SSD cache root on it
/// (`int8Armed`), and under `-Dunits` the plugin that arms it is another unit.
pub const int8_owners_shared = @import("../../util/shared.zig").Shared(std.AutoHashMapUnmanaged(usize, void), "lane_qmm_int8_owners", .{});
