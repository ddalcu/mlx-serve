//! Re-export of `src/sdk/kv/mflash_io.zig` for engine SSD-tier callers.
//! The pure direct-NVMe multi-queue block I/O primitives live in `src/sdk/kv/`
//! so both the SDK live KV pager and the engine SSD prefix cache share them cleanly.

const impl = @import("../../../../sdk/kv/mflash_io.zig");

pub const BLOCK_BYTES = impl.BLOCK_BYTES;
pub const DEFAULT_QUEUES = impl.DEFAULT_QUEUES;
pub const MAX_QUEUES = impl.MAX_QUEUES;
pub const Operation = impl.Operation;
pub const IoCode = impl.IoCode;
pub const IoStatus = impl.IoStatus;
pub const IoRequest = impl.IoRequest;
pub const IoBatch = impl.IoBatch;
pub const LinkStats = impl.LinkStats;
pub const IoLink = impl.IoLink;
pub const submitBatches = impl.submitBatches;
pub const finishBatches = impl.finishBatches;
pub const IoPool = impl.IoPool;
pub const configuredQueues = impl.configuredQueues;
pub const enabled = impl.enabled;
pub const readFileDirect = impl.readFileDirect;
pub const readFilesParallel = impl.readFilesParallel;

test {
    _ = impl;
}
