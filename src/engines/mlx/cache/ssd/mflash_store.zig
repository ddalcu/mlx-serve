//! Re-export of `src/sdk/kv/mflash_store.zig` for engine SSD-tier callers.

const impl = @import("../../../../sdk/kv/mflash_store.zig");

pub const BLOCK_BYTES = impl.BLOCK_BYTES;
pub const BlockKey = impl.BlockKey;
pub const BlockAsk = impl.BlockAsk;
pub const CachePlanner = impl.CachePlanner;
pub const LayerPlan = impl.LayerPlan;
pub const PrefillWarmup = impl.PrefillWarmup;
pub const PendingPrefetch = impl.PendingPrefetch;
pub const PrefetchOutcome = impl.PrefetchOutcome;
pub const MFlashStore = impl.MFlashStore;

test {
    _ = impl;
}
