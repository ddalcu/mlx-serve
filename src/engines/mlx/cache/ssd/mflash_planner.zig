//! Re-export of `src/sdk/kv/mflash_planner.zig` for engine SSD-tier callers.

const impl = @import("../../../../sdk/kv/mflash_planner.zig");

pub const DESCRIPTOR_SLOTS = impl.DESCRIPTOR_SLOTS;
pub const INVALID_SLOT = impl.INVALID_SLOT;
pub const DEFAULT_WARMUP_TAIL_TOKENS = impl.DEFAULT_WARMUP_TAIL_TOKENS;
pub const BlockKey = impl.BlockKey;
pub const BlockAsk = impl.BlockAsk;
pub const Miss = impl.Miss;
pub const LayerPlan = impl.LayerPlan;
pub const PlannerStats = impl.PlannerStats;
pub const CachePlanner = impl.CachePlanner;
pub const PrefillWarmup = impl.PrefillWarmup;

test {
    _ = impl;
}
