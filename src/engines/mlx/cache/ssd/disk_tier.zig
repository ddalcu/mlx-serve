//! SSD tier for the hot prefix cache — chunked KV persistence.
//!
//! Committed KV prefixes are persisted to disk as position-chunked
//! safetensors, so previously-seen prefixes survive server restarts and RAM
//! evictions and are RESTORED instead of recomputed. Two-tier flow:
//!
//!   commit  → RAM entry (refcount snapshot, unchanged) + chunk-APPEND to
//!             disk. Only chunks not yet on disk are written — a multi-turn
//!             agent session pays one bounded partial-chunk rewrite + the new
//!             tail per turn, never a full re-serialize.
//!   lookup  → longest-prefix match across RAM entries as before; the disk
//!             index is consulted when it can beat the RAM match by at least
//!             one chunk (fresh boot, post-eviction). The entry is rebuilt
//!             into the live cache and the normal truncate-then-prefill path
//!             continues.
//!
//! Layout (one root per model fingerprint — path + config.json identity):
//!   <base>/<fingerprint>/e<id>/meta.json    commit point (written tmp+rename
//!                                           LAST; an entry without it is a
//!                                           crash leftover and is GC'd)
//!   <base>/<fingerprint>/e<id>/tokens.bin   LE u32 token ids (prompt ++ gen)
//!   <base>/<fingerprint>/e<id>/c000000.safetensors   KV positions [0, chunk_tokens)
//!   <base>/<fingerprint>/e<id>/c000001.safetensors   ...
//!
//! Chunk files hold per-layer K/V slices keyed "l{i}.k"/"l{i}.v" (plus
//! ".ks/.kb/.vs/.vb" scale/bias triples in affine mode). The final chunk may
//! be partial; a commit that extends the entry rewrites ONLY that chunk and
//! appends new ones. A chunk file holding MORE positions than meta.json
//! claims (crash between chunk write and meta rename) is sliced down at
//! restore, never trusted.
//!
//! Phase 3 — hybrid SSM archs (qwen3_5/3_6 GatedDeltaNet, lfm2, nemotron_h):
//! the RAM tier's per-position `SSMCheckpoint`s persist beside the chunks as
//!   <base>/<fingerprint>/e<id>/s0002048.safetensors   SSM state at pos 2048
//! keyed "l{i}.conv"/"l{i}.ssm" (absent key = null state — LFM2 gated-conv
//! layers have no ssm_state, plain-attention layers in the hybrid have
//! neither), with the per-layer `initialized` flags in the safetensors
//! metadata map ("init"). Checkpoint files are immutable once written (keyed
//! by position); extend commits append only NEW positions, bounded per entry
//! by `SSM_DISK_MAX_PER_ENTRY` (evict-lowest — the newest positions are where
//! multi-turn warm requests match). A hybrid restore rebuilds the KV prefix
//! [0, cp_pos) AND the SSM state at cp_pos (`restoreIntoHybrid`) — mirroring
//! the RAM tier's rewind-both semantics.
//!
//! Scope: B==1 slot caches. All mlx work runs on the
//! inference thread; safetensors loads use a private CPU stream
//! (`Load::eval_gpu` is Not Implemented — the lora.zig/model.zig precedent).

const std = @import("std");
const env = @import("../../../../env.zig");
const builtin = @import("builtin");
const mlx = @import("../../../../mlx/ffi.zig");
const kv_quant = @import("../kv_quant.zig");
const transformer_mod = @import("../../transformer.zig");
const model = @import("../../../../sdk/config/model.zig");
const io_util = @import("../../../../sdk/util/io_util.zig");
const large_page = @import("../../../../sdk/util/large_page_allocator.zig");
const disk_writer = @import("writer.zig");
pub const module_record = @import("module_record.zig");
const log = @import("../../../../sdk/util/log.zig");
const token_scan = @import("../../../../sdk/util/token_scan.zig");
const boundary_mod = @import("../boundary.zig");

const KVCache = transformer_mod.KVCache;

const media_span = @import("../../../../sdk/kv/media_span.zig");
pub const MediaSpan = media_span.MediaSpan;
pub const mediaSharedBound = media_span.mediaSharedBound;
pub const spansBelow = media_span.spansBelow;

/// Restoring from disk only happens when it beats the best RAM match by at
/// least this many tokens — a disk read + rebuild is only worth it when it
/// replaces a meaningful amount of prefill.
pub const MIN_DISK_ADVANTAGE_TOKENS: u32 = 256;

/// Entries shorter than this are never persisted (a short prefix re-prefills
/// in well under the restore cost).
pub const MIN_PERSIST_TOKENS: u32 = 512;

pub const DEFAULT_CHUNK_TOKENS: u32 = 1024;

/// Budget floor for a decline-spill's flush: the client is already gone, so
/// the only cost is the synchronous write itself (~2-4 s at SSD speeds); the
/// tier's byte budget and LRU eviction are the real bounds. Sized to bank a
/// 122k-token hybrid candidate's KV in one spill.
pub const DECLINE_SPILL_FLUSH_FLOOR: u64 = 4 * 1024 * 1024 * 1024;

/// Max persisted SSM checkpoint positions per entry. Every turn adds an
/// end-of-prompt checkpoint; unbounded, one long session would accumulate GBs in a single
/// entry. Thinning is span-preserving (`transformer.positionDropIndex`): the lowest and the
/// newest position always survive. The count is a spacing decision priced against the tier
/// (qwen4_exp 383k entry: K=16 = 10.6 GB/entry, ~25k-token gaps; K=32 does not fit a 100 GB
/// tier). Raise it only alongside the tier's byte budget.
pub const SSM_DISK_MAX_PER_ENTRY: usize = 16;

/// The cap every arch outside the long-context gate keeps.
pub const SSM_DISK_MAX_PER_ENTRY_LEGACY: usize = 8;

/// SSD-first per-flush readback bound: only the device->host copy on the inference thread; the file write is off thread.
pub const SSD_FIRST_READBACK_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// The disk budget is derived from the volume, not only the operator's cap.
pub const DISK_RESERVE_CAP: u64 = 64 * 1024 * 1024 * 1024;
/// Below this there is no point storing anything.
pub const DISK_STORE_FLOOR: u64 = 1024 * 1024 * 1024;

/// Bytes this tier may occupy given the operator cap (0 = none) and the volume. Reserve =
/// min(64 GiB, 10% of the volume); under `DISK_STORE_FLOOR` = null ("do not store"), never 0.
pub fn diskBudgetFromFreeSpace(operator_cap: u64, free_bytes: u64, volume_bytes: u64) ?u64 {
    const reserve = @min(DISK_RESERVE_CAP, volume_bytes / 10);
    const avail = free_bytes -| reserve;
    const budget = if (operator_cap == 0) avail else @min(operator_cap, avail);
    if (budget < DISK_STORE_FLOOR) return null;
    return budget;
}

const StatfsBuf = @import("../../../../sdk/util/statfs.zig").Statfs;
const statfs = @import("../../../../sdk/util/statfs.zig").statfs;
extern "kernel32" fn GetDiskFreeSpaceExA(path: [*:0]const u8, avail: *u64, total: *u64, free: ?*u64) callconv(.winapi) i32;
extern fn msv_volume_free_for_use(path: [*:0]const u8) u64;

pub const VolumeSpace = struct { free: u64, total: u64 };

/// Free and total bytes of the volume holding `path`, or null when the query fails or returns
/// implausible numbers (the plausibility check is the ABI guard).
pub fn volumeSpace(path: []const u8) ?VolumeSpace {
    var buf: [std.fs.max_path_bytes + 1]u8 = undefined;
    if (path.len >= buf.len) return null;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    if (comptime builtin.os.tag == .windows) {
        var avail: u64 = 0;
        var total: u64 = 0;
        if (GetDiskFreeSpaceExA(buf[0..path.len :0].ptr, &avail, &total, null) == 0 or total == 0) return null;
        return .{ .free = avail, .total = total };
    }
    var st: StatfsBuf = undefined;
    if (statfs(buf[0..path.len :0].ptr, &st) != 0) return null;
    const bsize: u64 = @intCast(@max(st.f_bsize, 0));
    if (bsize < 512 or bsize > (1 << 20) or !std.math.isPowerOfTwo(bsize)) return null;
    if (st.f_blocks == 0 or st.f_bavail > st.f_blocks) return null;
    const total = bsize *| st.f_blocks;
    // statfs excludes purgeable space the OS releases on demand; ask what a write really gets.
    const granted = msv_volume_free_for_use(buf[0..path.len :0].ptr);
    const free = if (granted > 0 and granted <= total) granted else bsize *| st.f_bavail;
    return .{ .free = free, .total = total };
}

/// How a `DiskTier` asks what the volume has left. Injectable: with the live probe hard-wired
/// every SSD-first test asserted a property of the tester's free disk space.
pub const SpaceProbeFn = *const fn (path: []const u8) ?VolumeSpace;

/// Test hook, armed through `DiskTier.armTestSpace`.
var test_space: ?VolumeSpace = null;
var test_qsa_overlay_mismatch = false;
var test_ssm_write_qsa_aux = false;

/// How many free-space probes the test hook answered.
pub var test_space_probes: usize = 0;

fn testSpaceProbe(path: []const u8) ?VolumeSpace {
    _ = path;
    test_space_probes += 1;
    return test_space;
}

pub const IndexEntry = struct {
    kind: enum { kv, module } = .kv,
    module: ?module_record.Record = null,
    /// Directory id — the `e<id>` component.
    id: u64,
    /// Owned IDs: prompt ++ generated for KV, the exact checkpoint boundary for modules.
    tokens: []u32,
    /// KV positions actually persisted (== snapshot `step` at commit; may be
    /// tokens.len - 1 when the final sampled token was never forwarded).
    kv_len: u32,
    has_tools: bool,
    quant: kv_quant.KVQuantConfig,
    /// KV file bill, or a module reservation/committed bill/deferred-cleanup liability.
    bytes: u64,
    /// Per-chunk file sizes recorded at commit (meta.json "chunk_bytes").
    /// The scan validates actual file sizes against these and clamps kv_len
    /// to the last contiguous valid chunk — a kill -9 mid-flush truncates a
    /// chunk, and restoring it would poison the cache. Owned.
    chunk_bytes: []u64,
    /// The first `inherited_chunks` chunk files are hard links into a donor entry's chunks;
    /// this entry never billed them. meta.json v6 `inherited_chunks`; 0 on older manifests.
    inherited_chunks: u32 = 0,
    /// Phase 3: persisted SSM checkpoint positions (sorted ascending; empty
    /// for pure-attention entries) and per-file byte sizes (parallel array —
    /// the same kill -9 salvage role as `chunk_bytes`: the scan drops
    /// individual positions whose file size mismatches). Owned.
    ssm_positions: []u32,
    ssm_bytes: []u64,
    /// v4: spec-snapshot sidecar (`spec.safetensors`) byte size; 0 = none.
    /// The same kill -9 salvage as chunks — a size mismatch at scan drops the
    /// SPEC only (a restore then starts blind), never the entry.
    spec_bytes: u64 = 0,
    /// v4: dflash assistant context / MTP committed history persisted in the
    /// spec sidecar. DRAFT-side state — a missing or dropped snap costs
    /// acceptance on the first reused turn, never a token.
    spec_dflash: ?SpecMeta = null,
    spec_mtp: ?SpecMeta = null,
    /// A background write for this entry failed: never matched, never a donor, never reported
    /// complete; the next commit reclaims its directory. Not persisted (`scan` re-validates).
    poisoned: bool = false,
    qsa_history_bytes: u64 = 0,
    qsa_history_rows: u32 = 0,
    inherited_qsa: bool = false,
    /// v9: media items inside `tokens` (ascending by start; empty = a text-only
    /// record). A media entry's KV rows past a placeholder are keyed on the
    /// spans, not the tokens alone: matching, supersede and chunk share clamp at
    /// `mediaSharedBound`. Owned.
    media: []MediaSpan = &.{},
    /// v11: the sliding-ring layers of the entry (`KVCacheEntry.keep` > 0 at commit).
    ring: ?RingMeta = null,
    /// In-process LRU stamp; seeded from meta.json mtime order at scan.
    last_used: u64,
};

/// The sliding-ring layers of an entry. A ring holds no row before its `base`, so its layers sit only in the chunks
/// from `from` on, and a restore reads their newest `keep` rows.
pub const RingMeta = struct {
    pub const Layers = std.bit_set.Integer(256);
    layers: Layers = .empty,
    from: u32 = 0,
    keep: u32 = 0,
    window: u32 = 0,

    /// The shortest prefix a restore serves: a ring layer needs its window behind the match.
    pub fn floor(r: RingMeta, chunk_tokens: u32) u64 {
        return @as(u64, r.from) * chunk_tokens + r.window;
    }

    pub fn holds(r: RingMeta, layer: usize) bool {
        return layer < Layers.bit_length and r.layers.isSet(layer);
    }

    pub fn at(r: RingMeta, from: u32) RingMeta {
        var out = r;
        out.from = from;
        return out;
    }
};

/// The first chunk of `e` holding its ring layers; an entry without rings holds every layer from chunk 0.
fn ringFromOf(e: *const IndexEntry) u32 {
    return if (e.ring) |r| r.from else 0;
}

const LoadedEntry = struct { e: IndexEntry, mtime: i128 };

/// v4 spec-snapshot metadata for one speculative-side cache (dflash assistant
/// context or MTP committed history). The tensors live in the entry's ONE
/// `spec.safetensors` file, keyed `d{layer}.*` / `m{layer}.*`.
pub const SpecMeta = struct {
    /// Absolute trunk position the snapshot's index 0 represents.
    base: u64,
    /// Positions persisted (the snapshot's logical length).
    step: u32,
    /// Layer count of the source cache — a restore target with a different
    /// count declines (KVCache.restore asserts equal lengths).
    layers: u32,
    quant: kv_quant.KVQuantConfig,
    /// v5, qwen4_exp MTP head only: the head's QSA aux half in the same sidecar. Null = a
    /// head-only miss at restore; the trunk entry is unaffected.
    head: ?SpecHeadMeta = null,
    /// MTP decode-end hidden row (`{prefix}tail`) paired with `step == matched - 1`.
    tail_width: u32 = 0,
};

/// v5 head half of a `SpecMeta`: the scalars the head's position bookkeeping needs.
pub const SpecHeadMeta = struct {
    /// Absolute position of the head's key row 0 (`Qwen4Mtp.pos_base`).
    pos_base: i32,
    ratio: i32,
    pooled: bool,
    rows: i32 = 0,
    /// v8: head rows the sidecar carries a QSA leftover for, ascending — the trunk's
    /// checkpoint positions. Tensor `<prefix>h.lv<i>` holds the i-th. Inline: an IndexEntry
    /// is scanned and copied by value.
    marks: [transformer_mod.QSA_HEAD_MARKS_MAX]i32 = @splat(0),
    mark_count: u8 = 0,
};

/// What `appendCommitWithSpec` reads to persist one spec snapshot — the same
/// snapshot-shaped parts the trunk flush takes, plus the base position.
pub const SpecCommit = struct {
    entries: []const transformer_mod.KVCacheEntry,
    step: usize,
    config: kv_quant.KVQuantConfig,
    base_pos: usize,
    /// qwen4_exp MTP head: the QSA aux half, persisted alongside the KV.
    head_aux: ?*const transformer_mod.SSMCacheEntrySnapshot = null,
    head_pos_base: c_int = 0,
    head_marks: []const transformer_mod.QsaHeadMark = &.{},
    tail_hidden: ?mlx.mlx_array = null,
};

/// What a commit actually achieved on disk. The old bool meant "nothing more to write", and
/// every silent skip returned it too, so `spillIdleEntries` dropped RAM copies that had no
/// disk copy at all. Only one of the three outcomes is a promise.
pub const PersistOutcome = enum {
    /// The tier holds the full prefix. The only value that may license discarding the RAM copy.
    persisted,
    /// Real bytes landed but the entry is not whole yet; the next commit resumes.
    partial,
    /// Nothing was written and nothing is promised.
    skipped,

};

/// The KV extent one commit would persist, in tokens: clamped to the token record (the cache
/// runs 1-2 positions ahead on EOS turns), from the initialized layers' offset, not `step`
/// (0 on GDN hybrids). Shared by the commit and `holdsFullPrefix`.
pub fn persistTargetLen(
    kv_entries: []const transformer_mod.KVCacheEntry,
    step: usize,
    tokens_len: usize,
) usize {
    var max_off: usize = 0;
    for (kv_entries) |*entry| {
        if (entry.initialized and entry.offset > max_off) max_off = entry.offset;
    }
    return @min(@max(step, max_off), tokens_len);
}

pub const SpecKind = enum { dflash, mtp };

pub const Match = struct {
    idx: usize,
    /// Shared-prefix length clamped to kv_len — the positions a restore can
    /// actually rebuild.
    usable: u32,
};

/// `bestHybridMatch`'s result: the winning entry, its usable prefix, and the
/// restorable checkpoint position (≤ usable) that won it the race.
pub const HybridMatch = struct { idx: usize, usable: u32, cp: u32 };

/// Why the hybrid lookup skipped an entry that DID share a long token prefix:
/// nothing persisted is restorable below `usable`, so the request falls to a
/// shallower donor (or a cold prefill). Reported for matches at or above
/// `HYBRID_SKIP_DIAG_MIN_TOKENS`, where the skip costs a full re-prefill.
pub const HybridSkipDiagnosis = struct {
    entry_id: u64,
    /// Raw token-prefix share, before the kv_len / lookup-limit / media clamps.
    shared: u32,
    /// The share a restore could have rebuilt (what the entry lost the race at).
    usable: u32,
    /// The entry's lowest persisted checkpoint; null = no checkpoints on disk.
    /// This is the grid floor the request diverged below.
    lowest_cp: ?u32,
};

/// Below this shared-prefix length a checkpoint-less skip is routine noise (a
/// short probe grazing a deep entry); at or above it the skip costs a full
/// re-prefill and has to reach the log.
pub const HYBRID_SKIP_DIAG_MIN_TOKENS: u32 = 8192;

/// The diagnosis for an entry the hybrid lookup is about to skip for want of a
/// checkpoint at or below `usable`; null when the match is too short to report.
/// Pure (no log, no tier state) so a test can assert the diagnosis path without
/// capturing stderr.
pub fn hybridSkipDiagnosis(e: *const IndexEntry, shared: usize, usable: u32, min_tokens: u32) ?HybridSkipDiagnosis {
    if (shared < min_tokens) return null;
    return .{
        .entry_id = e.id,
        .shared = @intCast(shared),
        .usable = usable,
        .lowest_cp = if (e.ssm_positions.len > 0) e.ssm_positions[0] else null,
    };
}

/// The low grid points that checkpoint thinning must never remove (recipe
/// §6.3). With a 16-checkpoint cap over a 383k entry the grid is ~25k apart; if
/// thinning also migrates the floor upward, a request that diverges below it
/// (early prompt injection, a re-sent header) has NO anchor left and restores
/// nothing. The two lowest positions are the shallow-divergence anchor pair.
pub const SSM_DISK_LOW_ANCHORS: usize = 2;

fn nbytesOf(a: mlx.mlx_array) u64 {
    return @as(u64, mlx.mlx_array_size(a)) * @as(u64, mlx.mlx_array_itemsize(a));
}

/// Batched-eval meter for the staged serializer: one increment per chunk file, never per tensor.
pub var serialize_eval_count = std.atomic.Value(u64).init(0);

/// safetensors dtype spelling (`mlx::core::dtype_to_safetensor_str`); unknown dtypes refuse the staged write.
fn safetensorsDtypeName(d: mlx.mlx_dtype) ?[]const u8 {
    return switch (d) {
        .bool_ => "BOOL",
        .uint8 => "U8",
        .uint16 => "U16",
        .uint32 => "U32",
        .uint64 => "U64",
        .int8 => "I8",
        .int16 => "I16",
        .int32 => "I32",
        .int64 => "I64",
        .float16 => "F16",
        .float32 => "F32",
        .bfloat16 => "BF16",
        else => null,
    };
}

/// Raw contiguous bytes of an evaluated, contiguous array; null for a dtype with no accessor.
fn rawBytes(a: mlx.mlx_array) ?[*]const u8 {
    return switch (mlx.mlx_array_dtype(a)) {
        .bool_ => @ptrCast(mlx.mlx_array_data_bool(a) orelse return null),
        .uint8, .int8 => @ptrCast(mlx.mlx_array_data_uint8(a) orelse return null),
        .uint32, .int32 => @ptrCast(mlx.mlx_array_data_uint32(a) orelse return null),
        .float32 => @ptrCast(mlx.mlx_array_data_float32(a) orelse return null),
        .float16 => @ptrCast(mlx.mlx_array_data_float16(a) orelse return null),
        .bfloat16 => @ptrCast(mlx.mlx_array_data_bfloat16(a) orelse return null),
        else => null,
    };
}

/// Whether a failed restore says nothing about the files, so the record stays. With `had_error` another
/// call's message holds the latch and this one's cannot be read. Ask while the latch still stands.
pub fn restoreFailurePassing(err: anyerror, had_error: bool) bool {
    return err == error.OutOfMemory or err == error.DiskCacheRestoreDeferred or had_error or mlx.latchedErrorIsPassing();
}

/// Callers invalidate the entry on `MlxError`, so a passing failure leaves under another name.
fn restoreError(err: anyerror, had_error: bool) anyerror {
    return if (err == error.MlxError and restoreFailurePassing(err, had_error)) error.DiskCacheRestoreDeferred else err;
}

pub const DiskTier = struct {
    allocator: std.mem.Allocator,
    blob_allocator: std.mem.Allocator,
    io: std.Io,
    /// Absolute root for this model's entries (`<base>/<fingerprint>`). Owned.
    root: []u8,
    /// `lockRoot`'s file, when this tier owns its root against other processes.
    root_lock: ?std.Io.File = null,
    /// Byte budget across all entries. 0 = unbounded.
    max_bytes: u64,
    chunk_tokens: u32,
    /// Max bytes written per appendCommit call (default 512 MB). The flush
    /// runs synchronously on the inference thread after the response; a
    /// 4 GB first-commit write measurably stalls the NEXT request, so large
    /// entries persist incrementally across turns (appendCommit reports
    /// incomplete and the hot cache keeps its dirty flag set).
    max_flush_bytes: u64 = 512 * 1024 * 1024,
    /// SSD-first mode (mirrored from `HotPrefixCache.ssd_first`): SSM checkpoints ride outside
    /// the per-flush byte budget, beside the chunk that closes their position.
    ssd_first: bool = false,
    /// Checkpoint-retention policy for the persisted position set, mirrored from
    /// `HotPrefixCache.cp_thin`. The default is the previous behaviour (keep the highest N).
    cp_thin: transformer_mod.ThinPolicy = .oldest,
    /// How many checkpoint positions one entry may keep on disk; the default is the previous cap.
    ssm_max_per_entry: usize = SSM_DISK_MAX_PER_ENTRY_LEGACY,
    /// How many LOW checkpoint positions the thin must never remove. Default
    /// 0 = the pure span-preserving spread, which is what the spacing tests
    /// price; the gated long-context wiring (#794) sets
    /// `SSM_DISK_LOW_ANCHORS` so a request that diverges early in the prompt
    /// still finds a shallow anchor instead of restoring nothing.
    ssm_low_anchors: usize = 0,
    /// SSD-first background writer (heap-allocated so the mutex survives `init`'s by-value
    /// return). Null = the synchronous `mlx_save_safetensors` path.
    writer: ?*disk_writer.Writer = null,
    /// The operator's `--prefix-cache-disk` value; `max_bytes` is re-derived from it before every store.
    operator_cap: u64 = 0,
    /// The free-space probe; tests arm a fixed answer with `armTestSpace`.
    space_probe: SpaceProbeFn = volumeSpace,
    /// The volume is under `DISK_STORE_FLOOR`: no new entry persists, existing ones stay restorable.
    store_declined: bool = false,
    /// `<base>` (the parent of `root`), for the root-wide sweep. Null when the dupe failed.
    base_dir: ?[]u8 = null,
    entries: std.ArrayList(IndexEntry),
    next_id: u64,
    total_bytes: u64,
    counter: u64,
    /// KV chunk and SSM checkpoint bytes the commits so far wrote (staged, on the writer arm).
    /// Diagnostics; not persisted.
    bytes_persisted: u64 = 0,
    /// Chunk count read by the most recent restore. Diagnostics + a
    /// red-on-revert guard that a short-prefix restore reads only the chunks
    /// covering the usable prefix, not the whole stored entry. Not persisted.
    chunks_loaded_last: u32 = 0,
    module_context: ?module_record.Context = null,
    module_export_losses_total: u64 = 0,
    pending_module: ?PendingModuleFile = null,
    module_materialization_bytes: u64 = 0,

    pub const ModuleRegistration = struct {
        tokens: []const u32,
        prefix_key: u64,
        has_tools: bool,
        quant: kv_quant.KVQuantConfig,
        media: []const MediaSpan = &.{},
        header: []const u8,
        tensors: []const module_record.Tensor,
    };

    /// A committed module record found by its boundary; the slices belong to the tier.
    pub const ModuleRef = struct {
        id: u64,
        tokens: []const u32,
        media: []const MediaSpan,
        has_tools: bool,
        quant: kv_quant.KVQuantConfig,
        prefix_key: u64,
    };

    /// The newest committed record of the prompt boundary `n` tokens long that `boundary.id` names: the RAM entry's
    /// twin on the SSD, found by identity and never by length or recency.
    pub fn moduleByBoundary(self: *DiskTier, id: u64, n: usize) ?ModuleRef {
        self.pollModuleWrites();
        return self.moduleByBoundaryNow(id, n);
    }

    /// `moduleByBoundary` against the records as the last poll left them.
    pub fn moduleByBoundaryNow(self: *const DiskTier, id: u64, n: usize) ?ModuleRef {
        var best: ?*const IndexEntry = null;
        for (self.entries.items) |*e| {
            if (e.kind != .module or e.poisoned or e.module.?.state != .committed) continue;
            if (!moduleIsBoundary(e, id, n)) continue;
            if (best == null or e.id > best.?.id) best = e;
        }
        const e = best orelse return null;
        return .{
            .id = e.id,
            .tokens = e.tokens,
            .media = e.media,
            .has_tools = e.has_tools,
            .quant = e.quant,
            .prefix_key = @bitCast(e.module.?.manifest.prefix_key),
        };
    }

    /// Whether a record of that prompt boundary is registered and still being written, so it may yet commit.
    pub fn moduleWritePending(self: *const DiskTier, id: u64, n: usize) bool {
        for (self.entries.items) |*e| {
            if (e.kind != .module or e.poisoned) continue;
            if (e.module.?.state != .registered and e.module.?.state != .exporting and e.module.?.state != .submitted) continue;
            if (moduleIsBoundary(e, id, n)) return true;
        }
        return false;
    }

    fn moduleIsBoundary(e: *const IndexEntry, id: u64, n: usize) bool {
        return e.kv_len == n and boundary_mod.id(@bitCast(e.module.?.manifest.prefix_key), e.tokens, e.media, e.has_tools, e.quant) == id;
    }

    pub const ModuleSlice = enum { progress, busy, done };
    pub const ModuleCandidate = struct { id: u64, n: u32, prefix_key: u64 };
    pub const ModuleCancellation = enum { memory_pressure, unload, invalidation, shutdown_expiry, holder_exhaustion, superseded };
    const PendingModuleFile = struct { id: u64, path: []u8, bytes: []u8, meta: bool };

    /// One process per root: two scans hand out the same entry ids and delete each other's unfinished records.
    /// Take it before `init` scans; `root_lock` holds it until `deinit`, and the kernel no longer than the process.
    pub fn lockRoot(allocator: std.mem.Allocator, io: std.Io, base_dir: []const u8, fingerprint: []const u8) !std.Io.File {
        if (base_dir.len == 0 or !std.fs.path.isAbsolute(base_dir)) return error.BadDiskCacheDir;
        const path = try std.fmt.allocPrint(allocator, "{s}/{s}/lock", .{ base_dir, fingerprint });
        defer allocator.free(path);
        try std.Io.Dir.cwd().createDirPath(io, std.fs.path.dirname(path).?);
        return std.Io.Dir.createFileAbsolute(io, path, .{ .truncate = false, .lock = .exclusive, .lock_nonblocking = true }) catch |err| switch (err) {
            error.WouldBlock => error.DiskCacheInUse,
            else => err,
        };
    }

    /// Create the tier rooted at `<base>/<fingerprint>` and scan whatever
    /// already exists there. Crash leftovers (no meta.json) are deleted.
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        base_dir: []const u8,
        fingerprint: []const u8,
        max_bytes: u64,
        chunk_tokens: u32,
    ) !DiskTier {
        return initWithModule(allocator, io, base_dir, fingerprint, max_bytes, chunk_tokens, null);
    }

    /// Supply the loaded module binding and compatibility identity before scanning v10 records.
    pub fn initWithModule(
        allocator: std.mem.Allocator,
        io: std.Io,
        base_dir: []const u8,
        fingerprint: []const u8,
        max_bytes: u64,
        chunk_tokens: u32,
        context: ?module_record.Context,
    ) !DiskTier {
        if (base_dir.len == 0 or !std.fs.path.isAbsolute(base_dir)) return error.BadDiskCacheDir;
        const root = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ base_dir, fingerprint });
        errdefer allocator.free(root);
        try std.Io.Dir.cwd().createDirPath(io, root);
        var self: DiskTier = .{
            .allocator = allocator,
            .blob_allocator = large_page.scoped(allocator),
            .io = io,
            .root = root,
            .max_bytes = max_bytes,
            .operator_cap = max_bytes,
            .chunk_tokens = if (chunk_tokens == 0) DEFAULT_CHUNK_TOKENS else chunk_tokens,
            .entries = std.ArrayList(IndexEntry).empty,
            .next_id = 1,
            .total_bytes = 0,
            .counter = 0,
            .module_context = context,
        };
        self.scan() catch |err| {
            log.warn("[disk-cache] scan failed: {s} — starting empty\n", .{@errorName(err)});
        };
        self.gcToBudget();
        self.base_dir = allocator.dupe(u8, base_dir) catch null;
        return self;
    }

    /// Reserve one immutable identity. A decline never takes the caller's snapshot or tensor references.
    pub fn registerModule(self: *DiskTier, input: ModuleRegistration) !?u64 {
        const context = self.module_context orelse return null;
        if (!self.moduleWriterAvailable() or input.tokens.len < MIN_PERSIST_TOKENS) return null;
        const n = std.math.cast(u32, input.tokens.len) orelse return null;
        self.pollModuleWrites();
        self.cleanupModules();
        self.refreshDiskBudget();
        if (self.store_declined) return null;
        const media_in = spansBelow(input.media, input.tokens.len);
        const media = try self.allocator.alloc(module_record.Media, media_in.len);
        defer self.allocator.free(media);
        for (media_in, media) |sp, *out| out.* = .{ .start = sp.start, .key = @bitCast(sp.key) };
        var record = try module_record.Record.create(self.allocator, .{
            .n = n, .prefix_key = @bitCast(input.prefix_key), .has_tools = input.has_tools,
            .scheme = @tagName(input.quant.scheme), .bits = input.quant.bits, .group_size = input.quant.group_size,
            .identity = context.identity, .header_bytes = input.header.len, .token_bytes = @as(u64, n) * 4,
            .tensors = input.tensors, .media = media,
        }, input.header);
        var owns_record = true;
        defer if (owns_record) record.deinit();
        _ = moduleQuant(record.manifest) catch return null;
        if (!context.validate(context.user, input.header, &record.manifest)) return null;
        const bytes = record.manifest.bytes;
        if (self.max_bytes != 0 and bytes > self.max_bytes) return null;
        if (!self.makeModuleRoom(bytes)) return null;
        const tokens = try self.allocator.dupe(u32, input.tokens);
        errdefer self.allocator.free(tokens);
        const spans = try self.allocator.dupe(MediaSpan, media_in);
        errdefer self.allocator.free(spans);
        try self.entries.ensureUnusedCapacity(self.allocator, 1);
        const id = self.next_id;
        self.next_id = try std.math.add(u64, id, 1);
        record.directory = try std.fmt.allocPrint(record.arena.allocator(), "{s}/e{d}/", .{ self.root, id });
        try std.Io.Dir.cwd().createDirPath(self.io, record.directory);
        self.entries.appendAssumeCapacity(.{
            .kind = .module, .module = record, .id = id, .tokens = tokens, .kv_len = n,
            .has_tools = input.has_tools, .quant = input.quant, .bytes = bytes,
            .chunk_bytes = &.{}, .ssm_positions = &.{}, .ssm_bytes = &.{}, .media = spans, .last_used = self.bump(),
        });
        owns_record = false;
        self.total_bytes += bytes;
        return id;
    }

    fn moduleWriterAvailable(self: *DiskTier) bool {
        const w = self.writer orelse return false;
        w.mutex.lockUncancelable(self.io);
        defer w.mutex.unlock(self.io);
        return w.running and !w.deinited;
    }

    fn moduleIndex(self: *const DiskTier, id: u64) ?usize {
        const idx = self.indexOfId(id) orelse return null;
        return if (self.entries.items[idx].kind == .module) idx else null;
    }

    pub fn moduleState(self: *const DiskTier, id: u64) ?module_record.State {
        const idx = self.moduleIndex(id) orelse return null;
        return self.entries.items[idx].module.?.state;
    }

    /// Null means the next slice is tokens/header, or there are no tensor parts left.
    pub fn modulePartIndex(self: *const DiskTier, id: u64) ?u32 {
        const idx = self.moduleIndex(id) orelse return null;
        const m = &self.entries.items[idx].module.?;
        if (m.cursor < 2 or m.cursor - 2 >= m.manifest.part_bytes.len) return null;
        return @intCast(m.cursor - 2);
    }

    pub fn moduleInventory(self: *const DiskTier, id: u64) ?[]const module_record.Tensor {
        const idx = self.moduleIndex(id) orelse return null;
        return self.entries.items[idx].module.?.manifest.tensors;
    }

    /// Upper bound before building the next file: readback blob plus contiguous/copy scratch.
    pub fn modulePartStagingBytes(self: *const DiskTier, id: u64) u64 {
        if (self.pending_module != null) return 0;
        const idx = self.moduleIndex(id) orelse return 0;
        const m = &self.entries.items[idx].module.?;
        if (m.cursor == 0) return m.manifest.token_bytes;
        if (m.cursor == 1) return m.header.len;
        const part = m.cursor - 2;
        if (part >= m.manifest.part_bytes.len) return m.meta.len;
        var payload: u64 = 0;
        for (m.manifest.tensors) |t| {
            if (t.part == part) payload +|= t.bytes;
        }
        return m.manifest.part_bytes[part] +| payload *| 2;
    }

    /// Build or retry exactly one file. Tensor keys/references stay caller-owned; retries ignore
    /// the tensor list and reuse the tier's single unsent blob without re-materializing arrays.
    /// `done` here means the caller may submit metadata; only its acceptance releases the source.
    pub fn stageModulePart(self: *DiskTier, id: u64, tensors: []NamedTensor, s: mlx.mlx_stream) !ModuleSlice {
        const had_error = mlx.errorPending();
        errdefer mlx.dropLatchedErrorUnless(had_error);
        _ = self.harvestWriteFailures();
        const idx = self.moduleIndex(id) orelse return error.DiskCacheModuleMissing;
        const e = &self.entries.items[idx];
        const m = &e.module.?;
        if (e.poisoned) return error.DiskCacheModuleMissing;
        if (m.state == .submitted or m.state == .committed) return .done;
        errdefer self.retireModuleEntry(e, .failed, "module staging failed");
        if (self.pending_module) |pending| {
            if (pending.id != id) return .busy;
            if (pending.meta) return .done;
            return self.trySubmitModuleFile(e);
        }
        if (m.cursor >= m.manifest.part_bytes.len + 2) return .done;
        self.pending_module = blk: {
            const bytes = try self.encodeModuleFile(e, tensors, s);
            errdefer self.blob_allocator.free(bytes);
            const path = try self.moduleFilePath(e, false);
            break :blk .{ .id = id, .path = path, .bytes = bytes, .meta = false };
        };
        return self.trySubmitModuleFile(e);
    }

    fn encodeModuleFile(self: *DiskTier, e: *IndexEntry, tensors: []NamedTensor, s: mlx.mlx_stream) ![]u8 {
        const m = &e.module.?;
        if (m.cursor == 0) {
            const raw = try self.blob_allocator.alloc(u8, @intCast(m.manifest.token_bytes));
            for (e.tokens, 0..) |id, i| std.mem.writeInt(u32, raw[i * 4 ..][0..4], id, .little);
            return raw;
        }
        if (m.cursor == 1) return self.blob_allocator.dupe(u8, m.header);
        const part: u32 = @intCast(m.cursor - 2);
        try self.validateModuleTensors(m.manifest.tensors, part, tensors);
        self.module_materialization_bytes = self.modulePartStagingBytes(e.id);
        defer self.module_materialization_bytes = 0;
        const bytes = try self.serializeSafetensors(tensors, no_meta, s);
        errdefer self.blob_allocator.free(bytes);
        if (bytes.len != m.manifest.part_bytes[part]) return error.BadModulePart;
        return bytes;
    }

    fn validateModuleTensors(_: *DiskTier, inventory: []const module_record.Tensor, part: u32, tensors: []const NamedTensor) !void {
        var ti: usize = 0;
        for (inventory) |t| {
            if (t.part != part) continue;
            if (ti >= tensors.len) return error.BadModulePart;
            const got = tensors[ti];
            if (!std.mem.eql(u8, got.key, t.name)) return error.BadModulePart;
            try validateModuleArray(t, got.arr);
            ti += 1;
        }
        if (ti != tensors.len) return error.BadModulePart;
    }

    fn validateModuleArray(t: module_record.Tensor, arr: mlx.mlx_array) !void {
        const dtype = safetensorsDtypeName(mlx.mlx_array_dtype(arr)) orelse return error.BadModulePart;
        if (!std.mem.eql(u8, dtype, t.dtype)) return error.BadModulePart;
        const shape = mlx.getShape(arr);
        if (shape.len != t.shape.len or nbytesOf(arr) != t.bytes) return error.BadModulePart;
        for (shape, t.shape) |got, want| {
            if (got < 0 or @as(u64, @intCast(got)) != want) return error.BadModulePart;
        }
    }

    fn moduleFilePath(self: *DiskTier, e: *const IndexEntry, meta: bool) ![]u8 {
        const m = &e.module.?;
        if (meta) return std.fmt.allocPrint(self.allocator, "{s}meta.json", .{m.directory});
        if (m.cursor == 0) return std.fmt.allocPrint(self.allocator, "{s}tokens.bin", .{m.directory});
        if (m.cursor == 1) return std.fmt.allocPrint(self.allocator, "{s}module.header", .{m.directory});
        return std.fmt.allocPrint(self.allocator, "{s}m{d:0>3}.safetensors", .{ m.directory, m.cursor - 2 });
    }

    fn trySubmitModuleFile(self: *DiskTier, e: *IndexEntry) !ModuleSlice {
        const pending = self.pending_module orelse return error.DiskCacheModuleMissing;
        const w = self.writer orelse return error.WriterStopped;
        const result = try w.trySubmit(pending.path, pending.bytes);
        if (result == .busy) return .busy;
        const m = &e.module.?;
        m.accepted_bytes += pending.bytes.len;
        self.bytes_persisted += pending.bytes.len;
        self.pending_module = null;
        if (pending.meta) {
            m.state = .submitted;
            return .done;
        }
        m.state = .exporting;
        m.cursor += 1;
        return .progress;
    }

    pub fn submitModuleMeta(self: *DiskTier, id: u64) !ModuleSlice {
        _ = self.harvestWriteFailures();
        const idx = self.moduleIndex(id) orelse return error.DiskCacheModuleMissing;
        const e = &self.entries.items[idx];
        const m = &e.module.?;
        if (e.poisoned) return error.DiskCacheModuleMissing;
        if (m.state == .submitted or m.state == .committed) return .done;
        if (m.cursor != m.manifest.part_bytes.len + 2) return error.ModulePartsPending;
        errdefer self.retireModuleEntry(e, .failed, "module metadata submission failed");
        if (self.pending_module) |pending| {
            if (pending.id != id or !pending.meta) return .busy;
            return self.trySubmitModuleFile(e);
        }
        const bytes = try self.blob_allocator.dupe(u8, m.meta);
        const path = self.moduleFilePath(e, true) catch |err| {
            self.blob_allocator.free(bytes);
            return err;
        };
        self.pending_module = .{ .id = id, .path = path, .bytes = bytes, .meta = true };
        return self.trySubmitModuleFile(e);
    }

    /// Harvest before checking own paths, then harvest again after the nonblocking pending
    /// check: a failure may have arrived between the first harvest and the final rename.
    pub fn pollModuleWrites(self: *DiskTier) void {
        _ = self.harvestWriteFailures();
        for (self.entries.items) |*e| {
            if (e.kind != .module or e.module.?.state != .submitted) continue;
            if (self.entryWritesPending(e.id)) continue;
            _ = self.harvestWriteFailures();
            if (e.module.?.state != .submitted) continue;
            self.validateModuleFiles(e) catch {
                self.retireModuleEntry(e, .failed, "module publication validation failed");
                continue;
            };
            e.module.?.state = .committed;
            self.total_bytes = self.total_bytes -| e.bytes;
            e.bytes = e.module.?.manifest.bytes;
            self.total_bytes += e.bytes;
        }
    }

    pub fn cancelModule(self: *DiskTier, id: u64, reason: ModuleCancellation) void {
        const idx = self.moduleIndex(id) orelse return;
        // A newer state of the same conversation takes its place: nothing a restart could use is lost.
        if (reason == .superseded) self.entries.items[idx].module.?.loss_counted = true;
        self.retireModuleEntry(&self.entries.items[idx], .cancelled, @tagName(reason));
    }

    /// Faulty imports and ordinary committed eviction retire an identity without export loss.
    pub fn retireModule(self: *DiskTier, id: u64) void {
        const idx = self.moduleIndex(id) orelse return;
        self.retireModuleEntry(&self.entries.items[idx], .cancelled, "module record retired");
    }

    fn retireModuleEntry(self: *DiskTier, e: *IndexEntry, state: module_record.State, why: []const u8) void {
        const m = &e.module.?;
        if (m.state == .failed or m.state == .cancelled) return;
        if (m.state != .committed and !m.loss_counted) {
            self.module_export_losses_total += 1;
            m.loss_counted = true;
        }
        m.state = state;
        e.poisoned = true;
        if (self.pending_module) |pending| {
            if (pending.id == e.id) {
                self.allocator.free(pending.path);
                self.blob_allocator.free(pending.bytes);
                self.pending_module = null;
            }
        }
        if (self.writer) |w| w.discardPrefix(m.directory);
        // The reservation is released once; accepted remnants remain a separate liability
        // until deletion succeeds, even when their last write has not finished yet.
        self.total_bytes -|= e.bytes;
        e.bytes = m.accepted_bytes;
        self.total_bytes += e.bytes;
        log.warn("  [disk-cache] module e{d} {s} ({s}, {d:.2} MB)\n", .{
            e.id,
            @tagName(state),
            why,
            @as(f64, @floatFromInt(m.manifest.bytes)) / (1024.0 * 1024.0),
        });
    }

    pub fn cleanupModules(self: *DiskTier) void {
        _ = self.harvestWriteFailures();
        var i = self.entries.items.len;
        while (i > 0) {
            i -= 1;
            _ = self.cleanupModuleAt(i);
        }
    }

    fn cleanupModuleAt(self: *DiskTier, idx: usize) bool {
        const e = &self.entries.items[idx];
        if (e.kind != .module) return false;
        const m = &e.module.?;
        if (m.state != .failed and m.state != .cancelled) return false;
        if (self.writer) |w| {
            w.discardPrefix(m.directory);
            if (w.pendingPrefix(m.directory)) return false;
        }
        std.Io.Dir.cwd().deleteTree(self.io, m.directory) catch |err| {
            log.warn("  [disk-cache] module e{d} cleanup deferred ({s})\n", .{ e.id, @errorName(err) });
            return false;
        };
        var removed = self.entries.swapRemove(idx);
        self.total_bytes -|= removed.bytes;
        self.freeIndexEntryOwned(&removed);
        return true;
    }

    /// Confirmed bytes occupying the volume, excluding unwritten module reservations.
    pub fn physicalDiskBytes(self: *DiskTier) u64 {
        var bytes = self.total_bytes;
        for (self.entries.items) |*e| {
            if (e.kind != .module) continue;
            bytes -|= e.bytes;
            bytes +|= self.modulePhysicalBytes(e.module.?.directory);
        }
        return bytes;
    }

    fn modulePhysicalBytes(self: *DiskTier, directory: []const u8) u64 {
        var dir = std.Io.Dir.openDirAbsolute(self.io, directory, .{ .iterate = true }) catch return 0;
        defer dir.close(self.io);
        var total: u64 = 0;
        var it = dir.iterate();
        while (it.next(self.io) catch null) |entry| {
            if (entry.kind != .file) continue;
            const st = dir.statFile(self.io, entry.name, .{}) catch continue;
            total +|= st.size;
        }
        return total;
    }

    fn diskLruCandidate(self: *const DiskTier) ?usize {
        var best: ?usize = null;
        for (self.entries.items, 0..) |*e, i| {
            if (e.kind == .module and e.module.?.state != .committed) continue;
            if (best == null or e.last_used < self.entries.items[best.?].last_used) best = i;
        }
        return best;
    }

    fn makeModuleRoom(self: *DiskTier, bytes: u64) bool {
        if (self.max_bytes == 0) return true;
        while (bytes > self.max_bytes -| self.total_bytes) {
            const idx = self.diskLruCandidate() orelse return false;
            self.removeAt(idx);
        }
        return true;
    }

    /// `out` uses the tier's allocator. Recompute each candidate's key against the live binding.
    pub fn moduleCandidates(self: *DiskTier, prompt: []const u32, tools: bool, quant: kv_quant.KVQuantConfig, media: []const MediaSpan, out: *std.ArrayList(ModuleCandidate)) !void {
        out.clearRetainingCapacity();
        self.pollModuleWrites();
        for (self.entries.items) |*e| {
            if (e.kind != .module or e.poisoned or e.module.?.state != .committed) continue;
            const n = e.kv_len;
            if (n == 0 or n >= prompt.len or e.has_tools != tools or !std.meta.eql(e.quant, quant)) continue;
            if (mediaSharedBound(e.media, media) < n or !std.mem.eql(u32, e.tokens, prompt[0..n])) continue;
            try out.append(self.allocator, .{ .id = e.id, .n = n, .prefix_key = @bitCast(e.module.?.manifest.prefix_key) });
        }
        std.mem.sort(ModuleCandidate, out.items, {}, struct {
            fn less(_: void, a: ModuleCandidate, b: ModuleCandidate) bool {
                return a.n > b.n;
            }
        }.less);
    }

    pub fn readModuleHeader(self: *DiskTier, id: u64) ![]u8 {
        self.pollModuleWrites();
        const idx = self.moduleIndex(id) orelse return error.DiskCacheModuleMissing;
        const e = &self.entries.items[idx];
        if (e.poisoned or e.module.?.state != .committed) return error.DiskCacheModuleMissing;
        errdefer self.retireModuleEntry(e, .failed, "module header unreadable");
        const path = try std.fmt.allocPrint(self.allocator, "{s}module.header", .{e.module.?.directory});
        defer self.allocator.free(path);
        const header = readFileAlloc(self.allocator, self.io, path, module_record.MAX_HEADER_BYTES) orelse return error.BadModuleHeader;
        errdefer self.allocator.free(header);
        if (!std.mem.eql(u8, header, e.module.?.header)) return error.BadModuleHeader;
        const context = self.module_context orelse return error.BadModuleHeader;
        if (!std.mem.eql(u8, context.identity, e.module.?.manifest.identity)) return error.BadModuleHeader;
        if (!context.validate(context.user, header, &e.module.?.manifest)) return error.BadModuleHeader;
        return header;
    }

    /// Validate every descriptor before loading the first tensor. Each CPU-loaded part is
    /// evaluated before closing its maps; the returned list retains ALL parts for import.
    pub fn loadModuleParts(self: *DiskTier, id: u64) !std.ArrayList(NamedTensor) {
        const had_error = mlx.errorPending();
        errdefer mlx.dropLatchedErrorUnless(had_error);
        self.pollModuleWrites();
        const idx = self.moduleIndex(id) orelse return error.DiskCacheModuleMissing;
        const e = &self.entries.items[idx];
        if (e.poisoned or e.module.?.state != .committed) return error.DiskCacheModuleMissing;
        self.validateModuleFiles(e) catch |err| return self.failModuleRead(e, err, had_error);
        var list = std.ArrayList(NamedTensor).empty;
        errdefer self.freeNamed(&list);
        const cpu = mlx.weightLoadStream();
        defer _ = mlx.mlx_stream_free(cpu);
        for (e.module.?.manifest.part_bytes, 0..) |_, part| {
            self.loadModulePart(e, @intCast(part), &list, cpu) catch |err| return self.failModuleRead(e, err, had_error);
        }
        e.last_used = self.bump();
        return list;
    }

    fn failModuleRead(self: *DiskTier, e: *IndexEntry, err: anyerror, had_error: bool) anyerror {
        const named = restoreError(err, had_error);
        if (!restoreFailurePassing(named, had_error)) self.retireModuleEntry(e, .failed, "module import read failed");
        return named;
    }

    fn loadModulePart(self: *DiskTier, e: *const IndexEntry, part: u32, list: *std.ArrayList(NamedTensor), cpu: mlx.mlx_stream) !void {
        const path = try std.fmt.allocPrint(self.allocator, "{s}m{d:0>3}.safetensors\x00", .{ e.module.?.directory, part });
        defer self.allocator.free(path);
        var map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(map);
        var meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        try mlx.check(mlx.mlx_load_safetensors(&map, &meta, @ptrCast(path.ptr), cpu));
        const evals = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(evals);
        for (e.module.?.manifest.tensors) |t| {
            if (t.part != part) continue;
            const key = try std.fmt.allocPrint(self.allocator, "{s}\x00", .{t.name});
            defer self.allocator.free(key);
            var arr = mlx.mlx_array_new();
            {
                errdefer _ = mlx.mlx_array_free(arr);
                try mlx.check(mlx.mlx_map_string_to_array_get(&arr, map, @ptrCast(key.ptr)));
                try validateModuleArray(t, arr);
                try mlx.check(mlx.mlx_vector_array_append_value(evals, arr));
                const owned_key = try self.allocator.dupe(u8, t.name);
                errdefer self.allocator.free(owned_key);
                try list.append(self.allocator, .{ .key = owned_key, .arr = arr });
            }
        }
        try mlx.check(mlx.mlx_eval(evals));
    }

    fn validateModuleFiles(self: *DiskTier, e: *const IndexEntry) !void {
        const m = &e.module.?;
        const context = self.module_context orelse return error.BadModuleHeader;
        if (!std.mem.eql(u8, context.identity, m.manifest.identity)) return error.BadModuleHeader;
        if (!context.validate(context.user, m.header, &m.manifest)) return error.BadModuleHeader;
        try self.validateModuleSmallFile(m.directory, "meta.json", m.meta);
        try self.validateModuleSmallFile(m.directory, "module.header", m.header);
        const path = try std.fmt.allocPrint(self.allocator, "{s}tokens.bin", .{m.directory});
        defer self.allocator.free(path);
        if (fileSize(self.io, path) != m.manifest.token_bytes) return error.BadModuleTokens;
        const raw = readFileAlloc(self.allocator, self.io, path, @intCast(m.manifest.token_bytes)) orelse return error.BadModuleTokens;
        defer self.allocator.free(raw);
        if (raw.len != m.manifest.token_bytes) return error.BadModuleTokens;
        for (e.tokens, 0..) |id, i| {
            if (std.mem.readInt(u32, raw[i * 4 ..][0..4], .little) != id) return error.BadModuleTokens;
        }
        for (m.manifest.part_bytes, 0..) |size, part| try self.validateModulePartFile(m, @intCast(part), size);
    }

    fn validateModuleSmallFile(self: *DiskTier, directory: []const u8, name: []const u8, want: []const u8) !void {
        const path = try std.fmt.allocPrint(self.allocator, "{s}{s}", .{ directory, name });
        defer self.allocator.free(path);
        if (fileSize(self.io, path) != want.len) return error.BadModuleHeader;
        const bytes = readFileAlloc(self.allocator, self.io, path, want.len) orelse return error.BadModuleHeader;
        defer self.allocator.free(bytes);
        if (!std.mem.eql(u8, bytes, want)) return error.BadModuleHeader;
    }

    fn validateModulePartFile(self: *DiskTier, m: *const module_record.Record, part: u32, want: u64) !void {
        const path = try std.fmt.allocPrint(self.allocator, "{s}m{d:0>3}.safetensors", .{ m.directory, part });
        defer self.allocator.free(path);
        const f = try std.Io.Dir.openFileAbsolute(self.io, path, .{});
        defer f.close(self.io);
        const stat = try f.stat(self.io);
        if (stat.size != want or want < 8) return error.BadModulePart;
        var rb: [4096]u8 = undefined;
        var reader = f.reader(self.io, &rb);
        const len = try reader.interface.takeInt(u64, .little);
        if (len > module_record.MAX_ENVELOPE_BYTES or len > want - 8) return error.BadModulePart;
        const header = try self.allocator.alloc(u8, @intCast(len));
        defer self.allocator.free(header);
        try reader.interface.readSliceAll(header);
        try module_record.validatePartHeader(self.allocator, header, want - 8 - len, m.manifest.tensors, part);
    }

    /// Test hook: answer every free-space probe with these numbers. Every SSD-first test must call this.
    pub fn armTestSpace(self: *DiskTier, free: u64, total: u64) void {
        test_space = .{ .free = free, .total = total };
        self.space_probe = testSpaceProbe;
    }

    /// Arm the background writer (both arms; set `ssd_first` first). A spawn failure keeps KV
    /// synchronous; module persistence requires a running Writer.
    pub fn enableBackgroundWriter(self: *DiskTier) void {
        if (self.writer != null) return;
        const w = self.allocator.create(disk_writer.Writer) catch return;
        w.* = disk_writer.Writer.initWithBlobAllocator(self.allocator, self.blob_allocator, self.io);
        w.start() catch {
            self.allocator.destroy(w);
            if (self.module_context != null) {
                log.warn("[disk-cache] background writer unavailable — module persistence disabled\n", .{});
            } else log.warn("[disk-cache] background writer unavailable — writing synchronously\n", .{});
            return;
        };
        self.writer = w;
        // With the write off-thread the only inference-thread cost is the readback, and the
        // bound is no longer a correctness cliff (checkpoints ride outside it). RAM-first keeps
        // its bound: an idle slice is what a request arriving mid-flush waits for.
        if (self.ssd_first) self.max_flush_bytes = SSD_FIRST_READBACK_BYTES;
        log.info("[disk-cache] background writer armed (permit {d} MB, readback bound {d} MB/flush)\n", .{
            w.permit_bytes / (1024 * 1024),
            self.max_flush_bytes / (1024 * 1024),
        });
    }

    /// Wait for every staged file to land.
    pub fn drainWriter(self: *DiskTier) void {
        if (self.writer) |w| w.drain();
    }

    pub const PersistDeadline = struct {
        limit_ms: i64,
        shutdown_ms: ?*const std.atomic.Value(i64) = null,

        pub fn untilMs(self: PersistDeadline) i64 {
            const shutdown = self.shutdown_ms orelse return self.limit_ms;
            const armed = shutdown.load(.acquire);
            return if (armed > 0) @min(self.limit_ms, armed) else self.limit_ms;
        }
    };

    /// `drainWriter` bounded by `deadline_ms` on `clock` (any type with `nowMs() i64`). At the
    /// deadline whatever is still queued is fenced, so neither this call nor `deinit` writes it;
    /// each entry keeps its last landed manifest. Returns the bytes dropped.
    pub fn drainWriterUntil(self: *DiskTier, clock: anytype, deadline: PersistDeadline) u64 {
        const w = self.writer orelse return 0;
        while (true) {
            const now = clock.nowMs();
            const left_ms = deadline.untilMs() - now;
            if (left_ms <= 0) break;
            // Short waits, so the deadline is read on the caller's clock.
            const wait: std.Io.Timeout = .{ .duration = .{ .raw = .fromMilliseconds(@min(left_ms, 50)), .clock = .boot } };
            if (w.drainUntil(wait)) return 0;
        }
        const dropped = w.queuedBytes();
        if (self.module_context != null) {
            for (self.entries.items) |*e| {
                if (e.kind == .module) {
                    const state = e.module.?.state;
                    if (state != .committed) self.cancelModule(e.id, .shutdown_expiry);
                    continue;
                }
                const pre = std.fmt.allocPrint(self.allocator, "{s}/e{d}/", .{ self.root, e.id }) catch continue;
                defer self.allocator.free(pre);
                w.discardPrefix(pre);
            }
            return dropped;
        }
        w.fence(null);
        return dropped;
    }

    /// Host bytes staged for the writer and not yet written. Zero when the writer is not armed.
    pub fn stagedHostBytes(self: *DiskTier) u64 {
        const queued = if (self.writer) |w| w.pendingBytes() else 0;
        const unsent: u64 = if (self.pending_module) |p| p.bytes.len else 0;
        return queued +| unsent +| self.module_materialization_bytes;
    }

    /// Background write failures so far.
    pub fn writeErrors(self: *DiskTier) u64 {
        const w = self.writer orelse return 0;
        return w.writeErrorCount();
    }

    /// Non-blocking: does entry `id` still have files staged or in flight? An unarmed tier
    /// answers false (its writes were synchronous).
    pub fn entryWritesPending(self: *DiskTier, id: u64) bool {
        const w = self.writer orelse return false;
        if (self.moduleIndex(id)) |idx| return w.pendingPrefix(self.entries.items[idx].module.?.directory);
        const pre = std.fmt.allocPrint(self.allocator, "{s}/e{d}/", .{ self.root, id }) catch return true;
        defer self.allocator.free(pre);
        return w.pendingPrefix(pre);
    }

    /// Attribute the writer's failed blobs to the entries that staged them and poison those
    /// entries. A counter alone misses the failure that lands between two spill passes.
    pub fn harvestWriteFailures(self: *DiskTier) usize {
        const w = self.writer orelse return 0;
        const fails = w.takeFailures();
        defer {
            for (fails) |f| self.allocator.free(f.path);
            self.allocator.free(fails);
        }
        var poisoned: usize = 0;
        for (fails) |f| {
            const id = self.entryIdFromPath(f.path) orelse {
                poisoned += self.poisonAll(f.err_name);
                continue;
            };
            for (self.entries.items) |*e| {
                if (e.id != id or e.poisoned) continue;
                self.poisonEntry(e, f.err_name);
                poisoned += 1;
            }
        }
        if (w.takeUnattributed()) poisoned += self.poisonAll("unrecorded");
        return poisoned;
    }

    /// The `e<id>` this absolute path belongs to, or null.
    fn entryIdFromPath(self: *const DiskTier, path: []const u8) ?u64 {
        if (!std.mem.startsWith(u8, path, self.root)) return null;
        var rest = path[self.root.len..];
        if (rest.len == 0 or rest[0] != '/') return null;
        rest = rest[1..];
        if (rest.len < 2 or rest[0] != 'e') return null;
        rest = rest[1..];
        const slash = std.mem.indexOfScalar(u8, rest, '/') orelse rest.len;
        return std.fmt.parseInt(u64, rest[0..slash], 10) catch null;
    }

    pub fn poisonId(self: *DiskTier, id: u64, err_name: []const u8) bool {
        for (self.entries.items) |*e| {
            if (e.id != id) continue;
            if (!e.poisoned) self.poisonEntry(e, err_name);
            return true;
        }
        return false;
    }

    /// Would a commit of this record resume an entry a failed write invalidated? Attributes the
    /// writer's failures first. A flush gives such a record up instead of rewriting it in a loop.
    pub fn resumesPoisoned(self: *DiskTier, tokens: []const u32, has_tools: bool, media: []const MediaSpan, config: kv_quant.KVQuantConfig) bool {
        _ = self.harvestWriteFailures();
        const media_in = spansBelow(media, tokens.len);
        for (self.entries.items) |*e| {
            if (e.kind != .kv) continue;
            if (!e.poisoned or e.has_tools != has_tools or !std.meta.eql(e.quant, config)) continue;
            const n = @min(e.tokens.len, tokens.len);
            if (mediaSharedBound(e.media, media_in) >= n and std.mem.eql(u32, e.tokens[0..n], tokens[0..n])) return true;
        }
        return false;
    }

    /// Mark one entry dead; `chunk_bytes` is zeroed so every "is this whole?" reader answers no.
    fn poisonEntry(self: *DiskTier, e: *IndexEntry, err_name: []const u8) void {
        if (e.kind == .module) {
            self.retireModuleEntry(e, .failed, err_name);
            return;
        }
        e.poisoned = true;
        @memset(e.chunk_bytes, 0);
        log.warn("  [disk-cache] e{d} unusable ({s}) — entry invalidated\n", .{ e.id, err_name });
    }

    fn poisonAll(self: *DiskTier, err_name: []const u8) usize {
        var n: usize = 0;
        for (self.entries.items) |*e| {
            if (e.poisoned) continue;
            self.poisonEntry(e, err_name);
            n += 1;
        }
        return n;
    }

    /// Reclaim the directories of poisoned entries. Runs on the commit path, never on the spill's check.
    fn dropPoisonedEntries(self: *DiskTier) void {
        var i: usize = self.entries.items.len;
        while (i > 0) {
            i -= 1;
            if (!self.entries.items[i].poisoned) continue;
            log.info("  [disk-cache] dropping invalidated entry e{d}\n", .{self.entries.items[i].id});
            // `removeAt` swap-removes; the element moved into `i` was already checked.
            self.removeAt(i);
        }
    }

    /// Does the filesystem agree with the index about entry `id`? One stat per chunk; catches
    /// a byte that went missing with no failed write at all.
    pub fn entryWholeOnDisk(self: *DiskTier, id: u64) bool {
        _ = self.harvestWriteFailures();
        self.pollModuleWrites();
        for (self.entries.items) |*e| {
            if (e.id != id) continue;
            if (e.poisoned) return false;
            if (e.kind == .module) {
                if (e.module.?.state != .committed) return false;
                self.validateModuleFiles(e) catch {
                    self.retireModuleEntry(e, .failed, "invalid module files");
                    return false;
                };
                return true;
            }
            for (e.chunk_bytes, 0..) |want, i| {
                if (want == 0) return false;
                const cp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/c{d:0>6}.safetensors", .{ self.root, id, i }) catch return false;
                defer self.allocator.free(cp);
                const st = statFile(self.io, cp) orelse return false;
                if (st.size != want) return false;
            }
            return true;
        }
        return false;
    }

    fn requireKvIndex(self: *const DiskTier, idx: usize) !void {
        if (idx >= self.entries.items.len) return error.DiskCacheEmptyEntry;
        if (self.entries.items[idx].kind != .kv) return error.DiskCacheWrongKind;
    }

    fn indexOfId(self: *const DiskTier, id: u64) ?usize {
        for (self.entries.items, 0..) |e, i| {
            if (e.id == id) return i;
        }
        return null;
    }

    /// Is entry `id` poisoned, or gone?
    pub fn entryPoisoned(self: *const DiskTier, id: u64) bool {
        for (self.entries.items) |*e| {
            if (e.id == id) return e.poisoned;
        }
        return true;
    }

    /// Wait only for the files of entry `id`.
    fn drainEntry(self: *DiskTier, id: u64) void {
        const w = self.writer orelse return;
        const pre = std.fmt.allocPrint(self.allocator, "{s}/e{d}/", .{ self.root, id }) catch {
            w.drain();
            return;
        };
        defer self.allocator.free(pre);
        w.drainPrefix(pre);
    }

    pub fn deinit(self: *DiskTier) void {
        for (self.entries.items) |*e| {
            if (e.kind != .module) continue;
            const state = e.module.?.state;
            if (state == .registered or state == .exporting) self.cancelModule(e.id, .unload);
        }
        if (self.base_dir) |b| self.allocator.free(b);
        self.base_dir = null;
        if (self.writer) |w| {
            // Teardown must never block on a paused writer: lift the pause so the queue drains for real.
            w.setPaused(false);
            w.drain();
            _ = self.harvestWriteFailures();
            self.pollModuleWrites();
            self.cleanupModules();
            w.deinit();
            self.allocator.destroy(w);
            self.writer = null;
        }
        for (self.entries.items) |*e| {
            self.freeIndexEntryOwned(e);
        }
        self.entries.deinit(self.allocator);
        self.allocator.free(self.root);
        // Last: the writer has drained.
        if (self.root_lock) |f| f.close(self.io);
    }

    /// Free everything an IndexEntry owns. Every removal path (deinit,
    /// eviction, invalidation, scan-append failure, extend-replace) must go
    /// through this so a new owned field can't leak on one of them.
    fn freeIndexEntryOwned(self: *DiskTier, e: *IndexEntry) void {
        if (e.module) |*m| m.deinit();
        self.allocator.free(e.tokens);
        self.allocator.free(e.chunk_bytes);
        self.allocator.free(e.ssm_positions);
        self.allocator.free(e.ssm_bytes);
        self.allocator.free(e.media);
    }

    /// Re-derive `max_bytes` from the volume. A failed probe keeps the operator cap; a budget
    /// under the store floor declines new stores without touching what is already persisted.
    fn refreshDiskBudget(self: *DiskTier) void {
        const vs = self.space_probe(self.root) orelse return;
        // Our own entries are already counted in `used`; add what the tier holds back.
        const budget = diskBudgetFromFreeSpace(self.operator_cap, vs.free +| self.physicalDiskBytes(), vs.total);
        if (budget) |b| {
            self.store_declined = false;
            if (b != self.max_bytes) {
                self.max_bytes = b;
                self.gcToBudget();
            }
        } else if (!self.store_declined) {
            self.store_declined = true;
            // The number compared is free less the reserve, not free.
            log.warn("[disk-cache] {s}: {d} MB free less the {d} MB reserve (min 64 GiB, 10% of the volume) is below the {d} MB store floor — no NEW entries persist (already-persisted entries stay restorable)\n", .{
                self.root,
                vs.free >> 20,
                @min(DISK_RESERVE_CAP, vs.total / 10) >> 20,
                DISK_STORE_FLOOR >> 20,
            });
        }
    }

    /// Sweep other models' fingerprints under the same base: strays always, LRU once they
    /// collectively exceed one budget's worth. Every tier sweeps: nothing else removes a root
    /// whose weights, settings or model are gone.
    pub fn sweepSiblings(self: *DiskTier) void {
        const base = self.base_dir orelse return;
        if (self.max_bytes == 0) return;
        if (self.ssd_first) self.refreshDiskBudget();
        sweepBase(self.allocator, self.io, base, self.root, self.max_bytes);
    }

    pub fn entryCount(self: *const DiskTier) usize {
        return self.entries.items.len;
    }

    // ── Lookup ──

    /// Longest usable shared prefix across persisted entries with a matching
    /// (has_tools, quant) key. Same filter semantics as the RAM cache: a
    /// cross-config restore would hand SDPA a wrong buffer layout. An entry's
    /// shared prefix also clamps at `mediaSharedBound(entry.media, media)`: a
    /// re-sent turn with agreeing spans reads its media rows back, a divergent
    /// list stops below the first item whose start or pixel key differs, and a
    /// text turn (`media` empty) clamps at every media entry's first item.
    pub fn bestMatch(
        self: *const DiskTier,
        prompt_ids: []const u32,
        has_tools: bool,
        quant: kv_quant.KVQuantConfig,
        media: []const MediaSpan,
    ) ?Match {
        var best_idx: ?usize = null;
        var best_usable: u32 = 0;
        for (self.entries.items, 0..) |*e, i| {
            if (e.kind != .kv) continue;
            if (e.poisoned) continue; // a failed write killed it: this is a MISS
            if (e.has_tools != has_tools) continue;
            if (!std.meta.eql(e.quant, quant)) continue;
            const max_shared = @min(@min(e.tokens.len, prompt_ids.len), mediaSharedBound(e.media, media));
            const shared = token_scan.commonPrefixLen(u32, e.tokens[0..max_shared], prompt_ids);
            const usable: u32 = @intCast(@min(shared, e.kv_len));
            // Strict: the caller may restore one row short of a full match.
            if (e.ring) |r| if (usable <= r.floor(self.chunk_tokens)) continue;
            if (usable > best_usable) {
                best_usable = usable;
                best_idx = i;
            }
        }
        if (best_idx) |idx| return .{ .idx = idx, .usable = best_usable };
        return null;
    }

    /// Hybrid targets rank disk entries by their RESTORABLE position — the
    /// highest SSM checkpoint at or below the usable prefix — not by the raw
    /// usable length (the RAM tier's #312 lesson: a longer raw match whose
    /// checkpoints sit past the divergence restores nothing, and must not
    /// shadow a shorter entry with a higher restorable position). Entries with
    /// no checkpoint at or below their usable prefix are skipped. The shared
    /// prefix clamps at `mediaSharedBound(entry.media, media)` exactly as on
    /// the pure-attention side.
    pub fn bestHybridMatch(
        self: *const DiskTier,
        prompt_ids: []const u32,
        has_tools: bool,
        quant: kv_quant.KVQuantConfig,
        limit: u32,
        media: []const MediaSpan,
    ) ?HybridMatch {
        var best: ?HybridMatch = null;
        // One aggregated info line per lookup for the deep matches the loop had
        // to skip (the deepest plus a count): the observation an operator needs
        // when restore depth collapses, without the per-entry log a deep-entry
        // index would print on every lookup.
        var skipped: usize = 0;
        var deepest_skip: ?HybridSkipDiagnosis = null;
        for (self.entries.items, 0..) |*e, i| {
            if (e.kind != .kv) continue;
            if (e.poisoned) continue; // a failed write killed it: this is a MISS
            if (e.has_tools != has_tools) continue;
            if (!std.meta.eql(e.quant, quant)) continue;
            const max_shared = @min(@min(e.tokens.len, prompt_ids.len), mediaSharedBound(e.media, media));
            const shared = token_scan.commonPrefixLen(u32, e.tokens[0..max_shared], prompt_ids);
            const usable: u32 = @intCast(@min(@min(shared, e.kv_len), @as(usize, limit)));
            const cp = self.highestSsmPosAtOrBelow(i, usable) orelse {
                if (hybridSkipDiagnosis(e, shared, usable, HYBRID_SKIP_DIAG_MIN_TOKENS)) |diag| {
                    skipped += 1;
                    if (deepest_skip == null or diag.usable > deepest_skip.?.usable) deepest_skip = diag;
                }
                continue;
            };
            if (e.ring) |r| if (cp < r.floor(self.chunk_tokens)) continue;
            if (best == null or cp > best.?.cp) best = .{ .idx = i, .usable = usable, .cp = cp };
        }
        if (deepest_skip) |dd| {
            if (dd.lowest_cp) |low| {
                log.info("  [disk-cache] {d} deep prefix matches skipped for want of a checkpoint at or below the match — deepest e{d}: {d}-token match (usable {d}), lowest grid cp {d}\n", .{ skipped, dd.entry_id, dd.shared, dd.usable, low });
            } else {
                log.info("  [disk-cache] {d} deep prefix matches skipped for want of a checkpoint at or below the match — deepest e{d}: {d}-token match (usable {d}), no checkpoints on disk\n", .{ skipped, dd.entry_id, dd.shared, dd.usable });
            }
        }
        return best;
    }

    /// Rebuild the persisted KV state of `entries[idx]` into `cache`:
    /// per-layer chunk tensors are loaded (CPU stream), concatenated along
    /// the sequence axis, and installed as the cache's storage buffers.
    /// Views are left empty — identical contract to `KVCache.restore` (the
    /// next `update`/`truncate` rebuilds them). Returns kv_len.
    pub fn restoreInto(self: *DiskTier, cache: *KVCache, idx: usize, s: mlx.mlx_stream) !u32 {
        try self.requireKvIndex(idx);
        const kv_len = self.entries.items[idx].kv_len;
        try self.restorePrefixInto(cache, idx, kv_len, s);
        return kv_len;
    }

    /// Rebuild ONLY positions [0, limit) of `entries[idx]` — `limit` must be
    /// ≤ its kv_len. A short shared prefix against a long stored entry then
    /// reads just the chunks covering `limit` instead of the whole entry (a
    /// diverged-prefix "hit" that would otherwise read every stored chunk to
    /// serve a few hundred tokens — slower than a cold prefill).
    pub fn restorePrefixInto(self: *DiskTier, cache: *KVCache, idx: usize, limit: u32, s: mlx.mlx_stream) !void {
        try self.requireKvIndex(idx);
        // Callers swallow a restore failure and prefill cold; the latch it raised must not fail that prefill.
        const had_error = mlx.errorPending();
        errdefer mlx.dropLatchedErrorUnless(had_error);
        // This entry's staged chunks must be on disk before the readback.
        self.drainEntry(self.entries.items[idx].id);
        const e = &self.entries.items[idx];
        self.restoreKvInto(cache, e, limit, s) catch |err| return restoreError(err, had_error);
        e.last_used = self.bump();
        // Bump meta.json mtime so cross-restart LRU sees the use.
        self.writeMeta(e.*) catch {};
    }

    /// Phase 3 hybrid variant: rebuild the KV prefix covering [0, cp_pos)
    /// AND install the SSM state persisted at `cp_pos` into `ssm_entries`.
    /// Mirrors the RAM tier's hybrid-restore semantics — KV and SSM state
    /// land at the SAME position, the caller continues prefill from cp_pos.
    /// `cp_pos` must be one of the entry's persisted checkpoint positions
    /// (pick via `highestSsmPosAtOrBelow`). On error the cache/entries may be
    /// half-rebuilt — the caller resets both and falls back to cold prefill.
    pub fn restoreIntoHybrid(
        self: *DiskTier,
        cache: *KVCache,
        ssm_entries: []transformer_mod.SSMCacheEntry,
        idx: usize,
        cp_pos: u32,
        s: mlx.mlx_stream,
    ) !u32 {
        try self.requireKvIndex(idx);
        const had_error = mlx.errorPending();
        errdefer mlx.dropLatchedErrorUnless(had_error);
        self.drainEntry(self.entries.items[idx].id);
        const e = &self.entries.items[idx];
        if (cp_pos == 0 or cp_pos > e.kv_len) return error.DiskCacheNoCheckpoint;
        if (std.mem.indexOfScalar(u32, e.ssm_positions, cp_pos) == null) return error.DiskCacheNoCheckpoint;
        // Load the checkpoint FIRST (transient, no side effects on the live
        // state) so a corrupt/missing file fails before the cache is touched.
        var cp = self.loadSsmFile(e.id, cp_pos, ssm_entries.len) catch |err| return restoreError(err, had_error);
        defer cp.deinit(self.allocator);
        const want_rows = DiskTier.qsaHistoryRowsOf(&cp);
        // The overlay is owed unless the pooled bank is on THIS checkpoint: every checkpoint
        // carries its own raw leftover, and a mid-block one (backoff 30) is not the bank's home.
        const snap_has_pooled = transformer_mod.checkpointHasQsaPooled(&cp);
        var qsa_overlay: ?transformer_mod.SSMCheckpoint = null;
        defer if (qsa_overlay) |*q| q.deinit(self.allocator);
        if ((want_rows > 0 or e.qsa_history_rows > 0) and !snap_has_pooled) {
            var hist = self.loadQsaHistoryFile(e.id, ssm_entries.len) catch |err| {
                log.warn("  [disk-cache] e{d} ssm@{d}: QSA history unreadable ({s}; meta rows {d})\n", .{ e.id, cp_pos, @errorName(err), e.qsa_history_rows });
                return error.DiskCacheQsaHistoryGap;
            };
            if (!transformer_mod.checkpointQsaCoversPos(&cp, &hist, cp_pos)) {
                log.warn("  [disk-cache] e{d} ssm@{d}: QSA history of {d} rows does not cover it (kv_len {d})\n", .{ e.id, cp_pos, transformer_mod.checkpointQsaAuxRows(&hist), e.kv_len });
                hist.deinit(self.allocator);
                return error.DiskCacheQsaHistoryGap;
            }
            qsa_overlay = hist;
        } else if (!snap_has_pooled and e.ssm_positions.len > 0) {
            const latest = e.ssm_positions[e.ssm_positions.len - 1];
            if (latest != cp_pos) {
                if (self.loadSsmFile(e.id, latest, ssm_entries.len)) |latest_cp_val| {
                    var latest_cp = latest_cp_val;
                    if (transformer_mod.checkpointHasQsaPooled(&latest_cp)) {
                        if (!transformer_mod.checkpointQsaCoversPos(&cp, &latest_cp, cp_pos)) {
                            log.warn("  [disk-cache] e{d} ssm@{d}: the pooled bank at ssm@{d} does not cover it\n", .{ e.id, cp_pos, latest });
                            latest_cp.deinit(self.allocator);
                            return error.DiskCacheQsaHistoryGap;
                        }
                        qsa_overlay = latest_cp;
                    } else {
                        latest_cp.deinit(self.allocator);
                    }
                } else |err| {
                    log.warn("  [disk-cache] e{d} ssm@{d}: newest checkpoint ssm@{d} unreadable ({s})\n", .{ e.id, cp_pos, latest, @errorName(err) });
                    return error.DiskCacheQsaHistoryGap;
                }
            }
        }
        if (test_qsa_overlay_mismatch) {
            if (qsa_overlay) |*q| q.deinit(self.allocator);
            qsa_overlay = .{ .pos = 0, .layers = try self.allocator.alloc(transformer_mod.SSMCacheEntrySnapshot, 0) };
        }
        self.restoreKvInto(cache, e, cp_pos, s) catch |err| return restoreError(err, had_error);
        errdefer cache.truncate(0, s) catch {};
        transformer_mod.restoreSsmCheckpoint(ssm_entries, &cp) catch |err| return restoreError(err, had_error);
        errdefer {
            for (ssm_entries) |*ent| {
                _ = mlx.mlx_array_free(ent.conv_state);
                _ = mlx.mlx_array_free(ent.ssm_state);
                ent.conv_state = mlx.mlx_array_new();
                ent.ssm_state = mlx.mlx_array_new();
                ent.initialized = false;
                transformer_mod.ssmFreeQsaState(ent);
                ent.ple_prev_valid = false;
            }
        }
        if (qsa_overlay) |*qsa_cp| {
            transformer_mod.applyQsaHistoryAt(ssm_entries, qsa_cp, cp_pos, s, true) catch |err| return restoreError(err, had_error);
        }
        e.last_used = self.bump();
        self.writeMeta(e.*) catch {};
        return cp_pos;
    }

    /// `restoreIntoHybrid` at the highest checkpoint in [floor, cp_pos] whose QSA history
    /// covers it: a history shorter than the entry's newest checkpoints still serves the older ones.
    pub fn restoreIntoHybridCovered(
        self: *DiskTier,
        cache: *KVCache,
        ssm_entries: []transformer_mod.SSMCacheEntry,
        idx: usize,
        cp_pos: u32,
        floor: u32,
        s: mlx.mlx_stream,
    ) !u32 {
        try self.requireKvIndex(idx);
        var pos = cp_pos;
        while (true) {
            // A gap fails before the cache or the entries are touched, so the next try starts clean.
            return self.restoreIntoHybrid(cache, ssm_entries, idx, pos, s) catch |err| {
                if (err != error.DiskCacheQsaHistoryGap) return err;
                pos = self.highestSsmPosAtOrBelow(idx, pos - 1) orelse return err;
                if (pos < floor) return err;
                continue;
            };
        }
    }

    /// Largest persisted SSM checkpoint position ≤ `limit` for entry `idx`;
    /// null when none qualifies (hybrid KV without SSM state is unusable, so
    /// the caller must skip the entry entirely).
    pub fn highestSsmPosAtOrBelow(self: *const DiskTier, idx: usize, limit: u32) ?u32 {
        if (idx >= self.entries.items.len or self.entries.items[idx].kind != .kv) return null;
        var best: ?u32 = null;
        for (self.entries.items[idx].ssm_positions) |p| {
            if (p > limit) break; // sorted ascending
            best = p;
        }
        return best;
    }

    /// Shared chunk-loading body: rebuild positions [0, limit) of entry `e`
    /// into `cache` (limit == e.kv_len for the plain-attention path; a
    /// checkpoint position for the hybrid path — the final chunk is sliced
    /// down so KV lands exactly at the checkpoint).
    fn restoreKvInto(self: *DiskTier, cache: *KVCache, e: *const IndexEntry, limit: u32, s: mlx.mlx_stream) !void {
        if (e.kind != .kv) return error.DiskCacheWrongKind;
        const quant = e.quant;
        if (!std.meta.eql(cache.config, quant)) return error.DiskCacheConfigMismatch;
        if (limit == 0 or limit > e.kv_len) return error.DiskCacheEmptyEntry;
        const n_chunks: u32 = @intCast((@as(u64, limit) + self.chunk_tokens - 1) / self.chunk_tokens);
        if (n_chunks == 0) return error.DiskCacheEmptyEntry;
        // A ring layer reads its newest `keep` rows from a whole drop block, as the ring itself drops.
        const ring_start: u64 = if (e.ring) |r| blk: {
            if (limit < r.floor(self.chunk_tokens)) return error.SlidingRowsDropped;
            const align_rows = KVCache.ring_drop_align;
            break :blk @max(@as(u64, r.from) * self.chunk_tokens, (limit -| r.keep) / align_rows * align_rows);
        } else 0;
        self.chunks_loaded_last = n_chunks;

        const load_s = mlx.weightLoadStream();
        defer _ = mlx.mlx_stream_free(load_s);

        const kinds: []const []const u8 = kvKinds(quant.scheme);
        if (quant.scheme == .sym_i8 and (quant.bits != 8 or quant.group_size != kv_quant.sym_i8_group_size)) {
            return error.DiskCacheCorruptChunk;
        }

        // Each chunk writes into one preallocated destination per layer (`slice_update` donates it in
        // place), so a restore never holds every chunk next to a concatenated copy.
        const n_layers = cache.entries.len;
        const dst_bufs = try self.allocator.alloc(mlx.mlx_array, n_layers * kinds.len);
        @memset(dst_bufs, .{ .ctx = null });
        defer {
            for (dst_bufs) |arr| {
                if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
            }
            self.allocator.free(dst_bufs);
        }
        const present = try self.allocator.alloc(bool, n_layers);
        defer self.allocator.free(present);
        @memset(present, false);
        const loaded = try self.allocator.alloc(u64, n_layers);
        defer self.allocator.free(loaded);
        @memset(loaded, 0);

        const su_strides = [_]c_int{ 1, 1, 1, 1 };
        var chunk_i: u32 = 0;
        while (chunk_i < n_chunks) : (chunk_i += 1) {
            const c0: u64 = @as(u64, chunk_i) * self.chunk_tokens;
            const need: u64 = @min(@as(u64, self.chunk_tokens), limit - c0);

            const path = try std.fmt.allocPrint(self.allocator, "{s}/e{d}/c{d:0>6}.safetensors\x00", .{ self.root, e.id, chunk_i });
            defer self.allocator.free(path);
            var tensor_map = mlx.mlx_map_string_to_array_new();
            defer _ = mlx.mlx_map_string_to_array_free(tensor_map);
            var meta_map = mlx.mlx_map_string_to_string_new();
            defer _ = mlx.mlx_map_string_to_string_free(meta_map);
            try mlx.check(mlx.mlx_load_safetensors(&tensor_map, &meta_map, @ptrCast(path.ptr), load_s));
            // A lazy load holds its file open until eval, so each chunk's destination
            // updates evaluate before the next chunk opens (closing the fd and freeing
            // the chunk's staging buffers before allocating the next chunk).
            const eval_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(eval_vec);

            for (0..n_layers) |li| {
                const ring_layer = if (e.ring) |r| r.holds(li) else false;
                const lo: u64 = if (ring_layer) ring_start -| c0 else 0;
                if (lo >= need) continue;
                const write_len: u64 = need - lo;
                const write_off: u64 = loaded[li];
                const total_rows: u64 = limit - (if (ring_layer) ring_start else 0);
                // Leave the first grow's room up front so the slot's next append writes
                // into this buffer in place instead of copying the restored cache.
                const cap: c_int = @intCast(KVCache.nextCapacity(total_rows, total_rows + 1));
                var layer_hit = false;
                for (kinds, 0..) |kind, ki| {
                    const key = try std.fmt.allocPrint(self.allocator, "l{d}.{s}\x00", .{ li, kind });
                    defer self.allocator.free(key);
                    var arr = mlx.mlx_array_new();
                    if (mlx.mlx_map_string_to_array_get(&arr, tensor_map, @ptrCast(key.ptr)) != 0) {
                        _ = mlx.mlx_array_free(arr);
                        if (ki == 0 and !ring_layer) break; // layer absent from this chunk
                        return error.DiskCacheCorruptChunk;
                    }
                    errdefer _ = mlx.mlx_array_free(arr);
                    if (ki == 0) {
                        present[li] = true;
                        layer_hit = true;
                    }
                    // Crash-tolerance: a chunk file may hold MORE positions
                    // than meta.json committed to (rewrite raced a crash).
                    // Slice down to the committed range; never trust the file.
                    const shape = mlx.getShape(arr);
                    if (shape.len != 4) return error.DiskCacheCorruptChunk;
                    const have: u64 = @intCast(shape[2]);
                    if (have < need) return error.DiskCacheCorruptChunk;
                    if (lo > 0 or have > need) {
                        var sliced = mlx.mlx_array_new();
                        const st = [_]c_int{ 0, 0, @intCast(lo), 0 };
                        const sp = [_]c_int{ shape[0], shape[1], @intCast(need), shape[3] };
                        const rc = mlx.mlx_slice(&sliced, arr, &st, 4, &sp, 4, &su_strides, 4, s);
                        _ = mlx.mlx_array_free(arr);
                        arr = .{ .ctx = null };
                        try mlx.check(rc);
                        arr = sliced;
                    }
                    if (!validateKvTensorLayout(quant, ki, arr)) return error.DiskCacheCorruptChunk;
                    const slot = &dst_bufs[li * kinds.len + ki];
                    const arr_shape = mlx.getShape(arr);
                    const dst_start = [_]c_int{ 0, 0, @intCast(write_off), 0 };
                    const dst_stop = [_]c_int{ arr_shape[0], arr_shape[1], @intCast(write_off + write_len), arr_shape[3] };
                    if (slot.ctx == null) {
                        if (write_off + write_len > @as(u64, @intCast(cap))) return error.DiskCacheCorruptChunk;
                        var zeros = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(zeros);
                        try mlx.check(mlx.mlx_zeros(&zeros, &[_]c_int{ arr_shape[0], arr_shape[1], cap, arr_shape[3] }, 4, mlx.mlx_array_dtype(arr), s));
                        var updated = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(updated);
                        try mlx.check(mlx.mlx_slice_update(&updated, zeros, arr, &dst_start, 4, &dst_stop, 4, &su_strides, 4, s));
                        slot.* = updated;
                    } else {
                        const dsh = mlx.getShape(slot.*);
                        if (dsh.len != 4 or dsh[0] != arr_shape[0] or dsh[1] != arr_shape[1] or dsh[3] != arr_shape[3] or
                            write_off + write_len > @as(u64, @intCast(dsh[2])))
                        {
                            return error.DiskCacheCorruptChunk;
                        }
                        var updated = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(updated);
                        try mlx.check(mlx.mlx_slice_update(&updated, slot.*, arr, &dst_start, 4, &dst_stop, 4, &su_strides, 4, s));
                        _ = mlx.mlx_array_free(slot.*);
                        slot.* = updated;
                    }
                    _ = mlx.mlx_array_free(arr);
                    arr = .{ .ctx = null };
                    _ = mlx.mlx_vector_array_append_value(eval_vec, slot.*);
                }
                if (layer_hit) loaded[li] += write_len;
            }
            if (mlx.mlx_vector_array_size(eval_vec) > 0) {
                try mlx.check(mlx.mlx_eval(eval_vec));
            }
        }

        // A layer some chunk lacks would restore short of `limit`.
        for (present, loaded, 0..) |p, n, li| {
            const ring_layer = if (e.ring) |r| r.holds(li) else false;
            if (p and n != limit - (if (ring_layer) ring_start else 0)) return error.DiskCacheCorruptChunk;
        }
        for (cache.entries, 0..) |*dst, li| {
            transformer_mod.resetKVEntry(dst);
            if (!present[li]) continue;
            const ring: ?RingMeta = if (e.ring) |r| (if (r.holds(li)) r else null) else null;
            const first: usize = if (ring != null) @intCast(ring_start) else 0;
            const base = li * kinds.len;
            _ = mlx.mlx_array_free(dst.keys);
            dst.keys = dst_bufs[base + 0];
            dst_bufs[base + 0] = .{ .ctx = null };
            _ = mlx.mlx_array_free(dst.values);
            dst.values = dst_bufs[base + 1];
            dst_bufs[base + 1] = .{ .ctx = null };
            switch (quant.scheme) {
                .off => {},
                .sym_i8 => {
                    _ = mlx.mlx_array_free(dst.keys_scales);
                    dst.keys_scales = dst_bufs[base + 2];
                    dst_bufs[base + 2] = .{ .ctx = null };
                    _ = mlx.mlx_array_free(dst.values_scales);
                    dst.values_scales = dst_bufs[base + 3];
                    dst_bufs[base + 3] = .{ .ctx = null };
                    if (!validateSym8LayerWidths(dst.keys, dst.keys_scales, dst.values, dst.values_scales, quant.group_size)) {
                        return error.DiskCacheCorruptChunk;
                    }
                },
                .affine => {
                    _ = mlx.mlx_array_free(dst.keys_scales);
                    dst.keys_scales = dst_bufs[base + 2];
                    dst_bufs[base + 2] = .{ .ctx = null };
                    _ = mlx.mlx_array_free(dst.keys_biases);
                    dst.keys_biases = dst_bufs[base + 3];
                    dst_bufs[base + 3] = .{ .ctx = null };
                    _ = mlx.mlx_array_free(dst.values_scales);
                    dst.values_scales = dst_bufs[base + 4];
                    dst_bufs[base + 4] = .{ .ctx = null };
                    _ = mlx.mlx_array_free(dst.values_biases);
                    dst.values_biases = dst_bufs[base + 5];
                    dst_bufs[base + 5] = .{ .ctx = null };
                },
            }
            dst.offset = limit;
            dst.initialized = true;
            if (ring) |r| {
                dst.base = first;
                dst.keep = r.keep;
                dst.window = r.window;
            }
        }
        cache.step = limit;
    }

    /// Load a persisted SSM checkpoint file into a transient `SSMCheckpoint`
    /// (caller frees via `deinit`). The recorded layer count must match the
    /// target model's `ssm_entries` — a mismatch inside a fingerprint dir
    /// means corruption, never a different model.
    fn loadSsmFile(self: *DiskTier, id: u64, pos: u32, n_layers: usize) !transformer_mod.SSMCheckpoint {
        const load_s = mlx.weightLoadStream();
        defer _ = mlx.mlx_stream_free(load_s);
        const path = try std.fmt.allocPrint(self.allocator, "{s}/e{d}/s{d:0>7}.safetensors\x00", .{ self.root, id, pos });
        defer self.allocator.free(path);
        if (fileSize(self.io, path[0 .. path.len - 1]) == null) return error.DiskCacheNoCheckpoint;
        var tensor_map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(tensor_map);
        var meta_map = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta_map);
        try mlx.check(mlx.mlx_load_safetensors(&tensor_map, &meta_map, @ptrCast(path.ptr), load_s));

        var layers_c: [*:0]const u8 = undefined;
        if (mlx.mlx_map_string_to_string_get(&layers_c, meta_map, "layers") != 0) return error.DiskCacheCorruptSsm;
        const recorded = std.fmt.parseInt(usize, std.mem.span(layers_c), 10) catch return error.DiskCacheCorruptSsm;
        if (recorded != n_layers) return error.DiskCacheSsmLayerMismatch;
        var init_c: [*:0]const u8 = undefined;
        if (mlx.mlx_map_string_to_string_get(&init_c, meta_map, "init") != 0) return error.DiskCacheCorruptSsm;
        const init_str = std.mem.span(init_c);

        const layers = try self.allocator.alloc(transformer_mod.SSMCacheEntrySnapshot, n_layers);
        for (layers) |*l| l.* = .{
            .conv_state = mlx.mlx_array_new(),
            .ssm_state = mlx.mlx_array_new(),
            .initialized = false,
        };
        var cp: transformer_mod.SSMCheckpoint = .{ .pos = pos, .layers = layers };
        errdefer cp.deinit(self.allocator);

        // Absent key = null state (LFM2 gated-conv layers have no ssm_state;
        // plain-attention layers in the hybrid have neither) — that's a valid
        // shape, not corruption.
        for (layers, 0..) |*l, li| {
            const ckey = try std.fmt.allocPrint(self.allocator, "l{d}.conv\x00", .{li});
            defer self.allocator.free(ckey);
            var conv = mlx.mlx_array_new();
            if (mlx.mlx_map_string_to_array_get(&conv, tensor_map, @ptrCast(ckey.ptr)) == 0) {
                l.conv_state = conv; // transfer the +1 handed by _get
            } else {
                _ = mlx.mlx_array_free(conv);
            }
            const skey = try std.fmt.allocPrint(self.allocator, "l{d}.ssm\x00", .{li});
            defer self.allocator.free(skey);
            var ssm = mlx.mlx_array_new();
            if (mlx.mlx_map_string_to_array_get(&ssm, tensor_map, @ptrCast(skey.ptr)) == 0) {
                l.ssm_state = ssm;
            } else {
                _ = mlx.mlx_array_free(ssm);
            }
            const akey = try std.fmt.allocPrint(self.allocator, "l{d}.aux\x00", .{li});
            defer self.allocator.free(akey);
            var aux = mlx.mlx_array_new();
            if (mlx.mlx_map_string_to_array_get(&aux, tensor_map, @ptrCast(akey.ptr)) == 0) {
                l.aux_state = aux;
            } else {
                _ = mlx.mlx_array_free(aux);
            }
            const pkey = try std.fmt.allocPrint(self.allocator, "l{d}.pooled\x00", .{li});
            defer self.allocator.free(pkey);
            var pooled = mlx.mlx_array_new();
            if (mlx.mlx_map_string_to_array_get(&pooled, tensor_map, @ptrCast(pkey.ptr)) == 0) {
                l.qsa_pooled = pooled;
            } else {
                _ = mlx.mlx_array_free(pooled);
            }
            const lkey = try std.fmt.allocPrint(self.allocator, "l{d}.ple\x00", .{li});
            defer self.allocator.free(lkey);
            var ple = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ple);
            if (mlx.mlx_map_string_to_array_get(&ple, tensor_map, @ptrCast(lkey.ptr)) == 0) {
                if (mlx.mlx_array_dtype(ple) != .uint32 or mlx.mlx_array_size(ple) != 9) return error.DiskCacheCorruptSsm;
                try mlx.check(mlx.mlx_array_eval(ple));
                const d = mlx.mlx_array_data_uint32(ple) orelse return error.DiskCacheCorruptSsm;
                l.ple_prev_valid = d[0] != 0;
                for (0..8) |i| l.ple_prev[i] = d[1 + i];
            }
        }
        var ratio_c: [*:0]const u8 = undefined;
        if (mlx.mlx_map_string_to_string_get(&ratio_c, meta_map, "qsa_ratio") == 0) {
            const ratio = std.fmt.parseInt(c_int, std.mem.span(ratio_c), 10) catch return error.DiskCacheCorruptSsm;
            for (layers) |*l| l.qsa_ratio = ratio;
        }
        var rows_c: [*:0]const u8 = undefined;
        if (mlx.mlx_map_string_to_string_get(&rows_c, meta_map, "qsa_rows") == 0) {
            const rows = std.fmt.parseInt(c_int, std.mem.span(rows_c), 10) catch return error.DiskCacheCorruptSsm;
            for (layers) |*l| l.qsa_rows = rows;
        } else {
            for (layers) |*l| {
                if (!transformer_mod.snapshotHasQsaHistory(l)) continue;
                if (l.aux_state.ctx != null) {
                    const sh = mlx.getShape(l.aux_state);
                    if (sh.len >= 2) l.qsa_rows = sh[1];
                }
            }
        }

        // `initialized=true` with both states null is a valid shape, so the
        // flags can't derive from tensor presence — they ride the metadata.
        var it = std.mem.tokenizeScalar(u8, init_str, ',');
        while (it.next()) |tok| {
            const li = std.fmt.parseInt(usize, tok, 10) catch return error.DiskCacheCorruptSsm;
            if (li >= n_layers) return error.DiskCacheCorruptSsm;
            layers[li].initialized = true;
        }

        // Materialize with a CHECKED eval so a corrupt file surfaces HERE
        // (lazy Load reads data at eval), not mid-forward after install.
        {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            var count: usize = 0;
            for (layers) |*l| {
                inline for (.{ l.conv_state, l.ssm_state, l.aux_state, l.qsa_pooled }) |arr| {
                    if (arr.ctx != null) {
                        _ = mlx.mlx_vector_array_append_value(vec, arr);
                        count += 1;
                    }
                }
            }
            if (count > 0) try mlx.check(mlx.mlx_eval(vec));
        }
        return cp;
    }

    // ── Commit ──

    /// Persist a cache state under `tokens`. Called on the inference thread
    /// AFTER the response is finished (the write is bounded but synchronous).
    /// Takes snapshot-shaped parts (entries + step + config) so callers can
    /// flush either a live `KVCache` or a committed `KVCacheSnapshot` — the
    /// hot cache flushes the RAM entry it just committed, post-markFinished,
    /// so the client never waits on the SSD write. Skips ineligible states
    /// silently; never fails the request.
    pub fn appendCommit(
        self: *DiskTier,
        kv_entries: []const transformer_mod.KVCacheEntry,
        step: usize,
        config: kv_quant.KVQuantConfig,
        tokens: []const u32,
        has_tools: bool,
        ssm_checkpoints: ?[]const transformer_mod.SSMCheckpoint,
        s: mlx.mlx_stream,
    ) !PersistOutcome {
        return self.appendCommitWithSpec(kv_entries, step, config, tokens, has_tools, &.{}, ssm_checkpoints, null, null, s);
    }

    /// `appendCommit` with an explicit per-call flush bound (bytes): the loop stops after the
    /// first chunk that crosses it. The write-through hook passes one byte (one chunk per boundary).
    pub fn appendCommitBounded(
        self: *DiskTier,
        kv_entries: []const transformer_mod.KVCacheEntry,
        step: usize,
        config: kv_quant.KVQuantConfig,
        tokens: []const u32,
        has_tools: bool,
        media: []const MediaSpan,
        ssm_checkpoints: ?[]const transformer_mod.SSMCheckpoint,
        s: mlx.mlx_stream,
        flush_bound: u64,
    ) !PersistOutcome {
        return self.appendCommitWithSpecBounded(kv_entries, step, config, tokens, has_tools, media, ssm_checkpoints, null, null, s, flush_bound);
    }

    /// `appendCommit` plus the v4 spec snapshots (dflash assistant context /
    /// MTP committed history) and the turn's media spans (v9 disk identity).
    /// Eligibility is enforced UPSTREAM, same as the RAM tier: the caller
    /// passes only what `commitWithState` was handed. The entry's record then
    /// carries (tokens, spans); supersede, extend, chunk share and the
    /// full-prefix promise all clamp at `mediaSharedBound`, so a later turn
    /// with a different pixel key can never inherit its rows off a list that
    /// disagrees below them.
    pub fn appendCommitWithSpec(
        self: *DiskTier,
        kv_entries: []const transformer_mod.KVCacheEntry,
        step: usize,
        config: kv_quant.KVQuantConfig,
        tokens: []const u32,
        has_tools: bool,
        media: []const MediaSpan,
        ssm_checkpoints: ?[]const transformer_mod.SSMCheckpoint,
        dflash_snap: ?SpecCommit,
        mtp_snap: ?SpecCommit,
        s: mlx.mlx_stream,
    ) !PersistOutcome {
        return self.appendCommitWithSpecBounded(kv_entries, step, config, tokens, has_tools, media, ssm_checkpoints, dflash_snap, mtp_snap, s, self.max_flush_bytes);
    }

    fn appendCommitWithSpecBounded(
        self: *DiskTier,
        kv_entries: []const transformer_mod.KVCacheEntry,
        step: usize,
        config: kv_quant.KVQuantConfig,
        tokens: []const u32,
        has_tools: bool,
        media: []const MediaSpan,
        ssm_checkpoints: ?[]const transformer_mod.SSMCheckpoint,
        dflash_snap: ?SpecCommit,
        mtp_snap: ?SpecCommit,
        s: mlx.mlx_stream,
        flush_bound: u64,
    ) !PersistOutcome {
        // Every production caller swallows our error (the disk tier is best-effort end to
        // end), and three writers inside can raise: persistSsmCheckpoints, writeChunkFile,
        // appendSsmOnly. Drop the latch THIS call raised at the one funnel they all pass
        // through — otherwise the next decode tick's checkErrorDecode charges it to an
        // unrelated request. `writeSpecSidecar` swallows internally, so it keeps its own pair.
        const had_error = mlx.errorPending();
        errdefer mlx.dropLatchedErrorUnless(had_error);
        // On EOS-terminated turns the cache runs 1-2 positions AHEAD of the
        // committed token record (forwarded terminator tokens that never
        // land in `tokens`). Persist the prefix covered by the record —
        // positions beyond it are unusable for matching anyway.
        // The KV extent is the initialized layers' offset, NOT `step`: on
        // hybrid archs (qwen3_5/3_6 GDN) `cache.step` only bumps on layer 0,
        // which is a GatedDeltaNet layer that never writes KV, so it stays 0
        // while the full-attention layers carry offset == prompt position.
        // `max(step, max initialized offset)` is correct for both — equal on
        // pure attention, and the layer offset on hybrid.
        // Anything the writer lost since the last commit is attributed before the index is read.
        _ = self.harvestWriteFailures();
        self.dropPoisonedEntries();

        const kv_target_u: usize = persistTargetLen(kv_entries, step, tokens.len);
        if (kv_target_u < MIN_PERSIST_TOKENS) return .skipped;
        const kv_target: u32 = @intCast(kv_target_u);
        // Every initialized layer must cover the persisted range with B == 1
        // — anything else (mid-spec-decode state, batched cache) is not a
        // persistable snapshot.
        var ring: ?RingMeta = null;
        var ring_base: usize = 0;
        for (kv_entries, 0..) |*entry, li| {
            if (!entry.initialized) continue;
            if (entry.keep > 0) {
                if (li >= RingMeta.Layers.bit_length) return .skipped;
                var r = ring orelse RingMeta{};
                r.layers.set(li);
                r.keep = @max(r.keep, @as(u32, @intCast(entry.keep)));
                r.window = @max(r.window, @as(u32, @intCast(entry.window)));
                ring = r;
                ring_base = @max(ring_base, entry.base);
            } else if (entry.base > 0) return .skipped;
            if (entry.offset < kv_target_u) {
                log.debug("  [disk-cache] skip: layer offset {d} < kv_len {d}\n", .{ entry.offset, kv_target_u });
                return .skipped;
            }
            const shape = mlx.getShape(entry.keys);
            if (shape.len != 4 or shape[0] != 1) {
                log.debug("  [disk-cache] skip: non-B1 cache shape\n", .{});
                return .skipped;
            }
        }

        // Superseded check: an existing entry that already covers `tokens`
        // (same key, tokens is a prefix of its tokens, kv already >= ours)
        // makes this commit a no-op — UNLESS the entry is hybrid and still has
        // pending SSM checkpoints (byte-capped across turns), which take a
        // dedicated SSM-only append path (the KV chunks are all present, so
        // the extend machinery would pointlessly rewrite the tail chunk).
        var extend_idx: ?usize = null;
        var ssm_only_idx: ?usize = null;
        for (self.entries.items, 0..) |*e, i| {
            if (e.kind != .kv) continue;
            if (e.poisoned) continue; // dead: never superseded, never extended
            if (e.has_tools != has_tools) continue;
            if (!std.meta.eql(e.quant, config)) continue;
            if (e.tokens.len >= tokens.len) {
                if (std.mem.eql(u32, e.tokens[0..tokens.len], tokens)) {
                    // v9: supersede / incremental-resume requires the media
                    // lists to agree across the WHOLE committed record — the
                    // same u32 tokens can sit under different pixels, and rows
                    // already on disk under a divergent list are not this
                    // commit's state.
                    if (mediaSharedBound(e.media, media) < tokens.len) continue;
                    if (e.kv_len >= kv_target) {
                        if (!self.ssmWorkPending(e, ssm_checkpoints, @intCast(e.tokens.len)) and
                            !specWorkPending(e, dflash_snap, mtp_snap))
                        {
                            // Superseded: the tier already holds this prefix in full.
                            e.last_used = self.bump();
                            return .persisted;
                        }
                        ssm_only_idx = i;
                        break;
                    }
                    // Same token record, SHORTER persisted KV — a byte-capped
                    // incremental flush in progress. Resume into its dir.
                    extend_idx = i;
                }
            } else if (std.mem.eql(u32, e.tokens, tokens[0..e.tokens.len])) {
                // v9: extending an entry keeps its on-disk chunks, so its span
                // list must agree with this commit's across everything the
                // entry has already persisted a record for.
                if (mediaSharedBound(e.media, media) < e.tokens.len) continue;
                // This commit extends `e` — reuse its directory and chunks.
                extend_idx = i;
            }
        }
        // Re-derive the budget from free space before every store, and only a store: the
        // purgeable-space query is slow and the idle spill reaches this point once per idle entry.
        // Its eviction swap-removes, so the target crosses it by id; an evicted target is a fresh store.
        const extend_id: ?u64 = if (extend_idx) |i| self.entries.items[i].id else null;
        const ssm_only_id: ?u64 = if (ssm_only_idx) |i| self.entries.items[i].id else null;
        if (self.ssd_first) self.refreshDiskBudget();
        // The refresh gates THIS store, not merely the next one.
        if (self.store_declined) return .skipped;
        extend_idx = if (extend_id) |x| self.indexOfId(x) else null;
        ssm_only_idx = if (ssm_only_id) |x| self.indexOfId(x) else null;
        if (ssm_only_idx) |i| return self.appendSsmOnly(i, ssm_checkpoints, dflash_snap, mtp_snap, s);
        // Ring layers go only into the chunks their rings still hold whole: a prefix shorter than the first of them
        // plus the window restores nothing.
        if (ring) |r| if (ring_base > 0) {
            const kept: u32 = if (extend_idx) |i| self.entries.items[i].kv_len / self.chunk_tokens else 0;
            const from = self.ringFromChunk(ring_base, kept, if (extend_idx) |i| ringFromOf(&self.entries.items[i]) else 0);
            if (r.at(from).floor(self.chunk_tokens) >= kv_target) {
                log.debug("  [disk-cache] skip: the sliding rings hold no restorable prefix\n", .{});
                return .skipped;
            }
        };

        const sw = io_util.Stopwatch.init(self.io);

        const id: u64 = if (extend_idx) |i| self.entries.items[i].id else blk: {
            const nid = self.next_id;
            self.next_id += 1;
            break :blk nid;
        };
        const dir_rel = try std.fmt.allocPrint(self.allocator, "{s}/e{d}", .{ self.root, id });
        defer self.allocator.free(dir_rel);
        try std.Io.Dir.cwd().createDirPath(self.io, dir_rel);

        // Chunks [0, keep) are full chunks already on disk from the entry we
        // extend; everything from `keep` on (the old partial tail + the new
        // positions) is (re)written — up to the per-flush byte cap. Stopping
        // early lands on a full-chunk boundary; the entry then records the
        // shorter kv_len and the NEXT flush resumes from there.
        //
        // A fresh entry may inherit its leading whole chunks from a resident entry that shares a
        // prefix, by hard link: a persisted entry's tokens are `prompt ++ generated`, so the next
        // turn diverges inside the generated span and used to rewrite every chunk. Off on a synchronous RAM-first tier.
        const old_kv: u32 = if (extend_idx) |i| self.entries.items[i].kv_len else 0;
        // A ring that dropped rows links nothing: the check above read the chunks this commit keeps.
        const donor = if (extend_idx == null and ring_base == 0) self.chunkShareDonor(tokens, kv_target, has_tools, config, media) else null;
        var inherited: u32 = if (extend_idx) |i| self.entries.items[i].inherited_chunks else if (donor) |d| d.chunks else 0;
        var keep: u32 = if (extend_idx != null) old_kv / self.chunk_tokens else inherited;
        const n_chunks: u32 = @intCast((@as(u64, kv_target) + self.chunk_tokens - 1) / self.chunk_tokens);

        var chunk_sizes = std.ArrayList(u64).empty;
        errdefer chunk_sizes.deinit(self.allocator);
        if (extend_idx) |i| {
            const old_cb = self.entries.items[i].chunk_bytes;
            try chunk_sizes.appendSlice(self.allocator, old_cb[0..@min(keep, old_cb.len)]);
        } else if (donor) |d| {
            // Only the donor's landed chunks are linked (a contiguous prefix); may be zero.
            const linked = self.linkInheritedChunks(d, id, &chunk_sizes) catch 0;
            if (linked == 0) chunk_sizes.clearRetainingCapacity();
            inherited = linked;
            keep = linked;
        }
        var inherited_qsa = if (extend_idx) |i| self.entries.items[i].inherited_qsa else false;
        var inherited_qsa_rows: u32 = if (extend_idx) |i| self.entries.items[i].qsa_history_rows else 0;
        var inherited_qsa_bytes: u64 = if (extend_idx) |i| self.entries.items[i].qsa_history_bytes else 0;
        // A real check: a rewrite must never land on a link (the sync arm truncates in place).
        if (keep < inherited) {
            var root_dir = std.Io.Dir.openDirAbsolute(self.io, self.root, .{}) catch null;
            defer if (root_dir) |*rd| rd.close(self.io);
            if (root_dir) |rd| self.unlinkChunkRange(rd, id, keep, inherited);
            log.warn("  [disk-cache] chunk share: e{d} would rewrite an inherited chunk (keep {d} < inherited {d}) — writing from {d} instead\n", .{ id, keep, inherited, keep });
            inherited = keep;
            if (chunk_sizes.items.len > keep) chunk_sizes.shrinkRetainingCapacity(keep);
        }
        const kept_from: u32 = if (extend_idx) |i| ringFromOf(&self.entries.items[i]) else if (donor) |d| ringFromOf(&self.entries.items[d.idx]) else 0;
        const ring_from: u32 = if (ring != null) self.ringFromChunk(ring_base, keep, kept_from) else 0;
        if (donor) |d| {
            if (inherited > 0 and self.linkInheritedQsa(d, id)) {
                inherited_qsa = true;
                inherited_qsa_rows = self.entries.items[d.idx].qsa_history_rows;
                inherited_qsa_bytes = self.entries.items[d.idx].qsa_history_bytes;
            }
        }

        // Phase 3 FIRST: checkpoints come off the TOP of the flush budget —
        // chunk-first budgeting starved them to ZERO on turns appending ≥
        // the cap in chunks (cancel-salvage retries at
        // +16 chunks ≈ 544 MB vs a 512 MB cap left no checkpoint budget,
        // ever; every entry of the Sep-4 disk wave landed KV-only and
        // unrestorable). Their share is capped at half the budget so chunk
        // progress never stalls entirely. The eligibility bound is the
        // TARGET length, not the chunk progress: a checkpoint beyond the
        // chunks this flush reaches is still written (position-keyed,
        // immutable) and becomes restorable when a later flush extends
        // kv_len past it.
        //
        // A fresh entry that hard-linked its leading chunks also links the donor's
        // checkpoints at or below the shared prefix, so a fork into the inherited
        // span keeps an anchor once the donor is evicted. Linked files bill 0.
        var linked_ssm_pos = std.ArrayList(u32).empty;
        defer linked_ssm_pos.deinit(self.allocator);
        var linked_ssm_bytes = std.ArrayList(u64).empty;
        defer linked_ssm_bytes.deinit(self.allocator);
        if (donor) |d| if (inherited > 0) {
            const de = &self.entries.items[d.idx];
            const bound: u32 = @intCast(@min(@min(@min(commonPrefixLen(de.tokens, tokens), @as(usize, de.kv_len)), @as(usize, kv_target)), mediaSharedBound(de.media, media)));
            self.linkInheritedSsm(d, id, bound, &linked_ssm_pos, &linked_ssm_bytes);
        };
        errdefer for (linked_ssm_pos.items) |p| self.deleteSsmFile(id, p);
        const old_ssm_pos: []const u32 = if (extend_idx) |i| self.entries.items[i].ssm_positions else linked_ssm_pos.items;
        const old_ssm_bytes: []const u64 = if (extend_idx) |i| self.entries.items[i].ssm_bytes else linked_ssm_bytes.items;
        var written_bytes: u64 = 0;
        var ssm_res = self.persistSsmCheckpoints(id, dir_rel, kv_target, old_ssm_pos, old_ssm_bytes, ssm_checkpoints, &written_bytes, s, self.max_flush_bytes / 2) catch |err| {
            // errdefer already owns chunk_sizes + ssm_res; a manual deinit here
            // would double-free (the fault-injection test segfaulted on exactly this).
            return err;
        };
        errdefer ssm_res.deinit(self.allocator);

        // Chunks [0, keep) are full chunks already on disk (see above); the
        // rewrite runs from `keep` up to the REMAINDER of the flush bound —
        // the checkpoints above already came off the top of it.
        var chunk_i: u32 = keep;
        while (chunk_i < n_chunks) : (chunk_i += 1) {
            if (written_bytes >= flush_bound and chunk_i > keep) break;
            const c0: u32 = chunk_i * self.chunk_tokens;
            const c1: u32 = @intCast(@min(@as(u64, c0) + self.chunk_tokens, kv_target));
            const csize = try self.writeChunkFile(kv_entries, config, dir_rel, chunk_i, c0, c1, chunk_i >= ring_from, s);
            written_bytes += csize;
            try chunk_sizes.append(self.allocator, csize);
        }
        const chunks_done: u32 = chunk_i;
        const chunk_complete = chunks_done == n_chunks;
        const kv_len: u32 = if (chunk_complete) kv_target else chunks_done * self.chunk_tokens;
        if (kv_len <= old_kv and ssm_res.positions.len == old_ssm_pos.len) {
            // Cap so tight nothing new landed — nothing to commit (a
            // checkpoint-only write still counts as progress).
            chunk_sizes.deinit(self.allocator);
            ssm_res.deinit(self.allocator);
            return if (chunk_complete) .persisted else .partial;
        }

        const prefix_rows: u32 = if (donor) |d|
            @intCast(@min(@min(commonPrefixLen(self.entries.items[d.idx].tokens, tokens), @as(usize, kv_len)),
                mediaSharedBound(self.entries.items[d.idx].media, media)))
        else
            kv_len;
        if (inherited_qsa) inherited_qsa_rows = @min(inherited_qsa_rows, prefix_rows);
        const qsa_res = try self.persistQsaHistory(dir_rel, ssm_checkpoints, inherited_qsa, inherited_qsa_rows, inherited_qsa_bytes, prefix_rows, s);
        const complete = chunk_complete and ssm_res.complete;

        // v4 spec snapshots — one sidecar file, REPLACED wholesale by every
        // commit (a commit with no payload deletes a stale one, the RAM
        // tier's supersede rule). Best-effort DRAFT-side state: a failed
        // write costs the entry its spec, never the entry.
        const spec_res: SpecSidecarResult = self.writeSpecSidecar(dir_rel, dflash_snap, mtp_snap, s) catch |err| blk: {
            log.warn("  [disk-cache] spec persist failed: {s} — entry keeps no spec\n", .{@errorName(err)});
            break :blk .{};
        };

        // Token record — the LONGER of the existing record and this commit's
        // tokens (a resumed incremental flush must not shrink the record its
        // earlier chunks were committed against). Rewritten only on growth;
        // tens of KB at most.
        const record: []const u32 = if (extend_idx) |i| blk: {
            const et = self.entries.items[i].tokens;
            break :blk if (et.len >= tokens.len) et else tokens;
        } else tokens;
        if (extend_idx == null or record.ptr == tokens.ptr) {
            const tpath = try std.fmt.allocPrint(self.allocator, "{s}/tokens.bin", .{dir_rel});
            defer self.allocator.free(tpath);
            const f = try std.Io.Dir.createFileAbsolute(self.io, tpath, .{});
            defer f.close(self.io);
            var wb: [8192]u8 = undefined;
            var fw = f.writer(self.io, &wb);
            try fw.interface.writeSliceEndian(u32, record, .little);
            try fw.interface.flush();
        }

        // `bytes` is what this entry created on disk: inherited (linked) chunks bill 0.
        var non_chunk: u64 = @as(u64, record.len) * 4 + spec_res.bytes;
        for (ssm_res.positions, ssm_res.bytes) |p, b| {
            // A checkpoint linked from the donor (fresh entry only) bills 0, like an inherited chunk.
            if (extend_idx == null and std.mem.indexOfScalar(u32, linked_ssm_pos.items, p) != null) continue;
            non_chunk += b;
        }
        if (!qsa_res.inherited) non_chunk += qsa_res.bytes;
        var bytes: u64 = non_chunk;
        for (chunk_sizes.items[@min(inherited, chunk_sizes.items.len)..]) |b| bytes += b;

        var new_entry: IndexEntry = .{
            .id = id,
            .tokens = try self.allocator.dupe(u32, record),
            .kv_len = kv_len,
            .has_tools = has_tools,
            .quant = config,
            .bytes = bytes,
            .chunk_bytes = try chunk_sizes.toOwnedSlice(self.allocator),
            .inherited_chunks = inherited,
            .ssm_positions = ssm_res.positions,
            .ssm_bytes = ssm_res.bytes,
            .spec_bytes = spec_res.bytes,
            .spec_dflash = spec_res.dflash,
            .spec_mtp = spec_res.mtp,
            .qsa_history_bytes = if (qsa_res.inherited) inherited_qsa_bytes else qsa_res.bytes,
            .qsa_history_rows = if (qsa_res.inherited) inherited_qsa_rows else qsa_res.rows,
            .inherited_qsa = qsa_res.inherited,
            .media = try self.allocator.dupe(MediaSpan, media),
            .ring = if (ring) |r| r.at(ring_from) else null,
            .last_used = self.bump(),
        };
        errdefer {
            self.allocator.free(new_entry.tokens);
            self.allocator.free(new_entry.chunk_bytes);
            self.allocator.free(new_entry.media);
        }

        if (extend_idx) |i| {
            const e = &self.entries.items[i];
            // An extension's delta is file-based; `e.bytes` after a `scan` may include chunks
            // the manifest lists as inherited (their donor died first), so it is carried forward.
            var delta: i64 = @as(i64, @intCast(non_chunk)) - @as(i64, @intCast(nonChunkBytes(e)));
            for (new_entry.chunk_bytes[@min(keep, new_entry.chunk_bytes.len)..]) |b| delta += @as(i64, @intCast(b));
            if (e.chunk_bytes.len > keep) delta -= @as(i64, @intCast(e.chunk_bytes[keep]));
            delta += @as(i64, @intCast(ssm_res.still_linked));
            new_entry.bytes = clampAdd(e.bytes, delta);
            // meta.json is the commit point: written last, atomically.
            try self.writeMeta(new_entry);
            self.total_bytes = clampAdd(self.total_bytes, delta);
            // ssm_positions/ssm_bytes ownership moved into new_entry.ssm_res —
            // free only the fields NOT carried forward.
            self.allocator.free(e.tokens);
            self.allocator.free(e.chunk_bytes);
            self.allocator.free(e.ssm_positions);
            self.allocator.free(e.ssm_bytes);
            self.allocator.free(e.media);
            e.* = new_entry;
        } else {
            // meta.json is the commit point: written last, atomically.
            try self.writeMeta(new_entry);
            try self.entries.append(self.allocator, new_entry);
            self.total_bytes += new_entry.bytes;
        }
        self.bytes_persisted += written_bytes;
        self.gcToBudget();

        const wrote_mb = @as(f64, @floatFromInt(written_bytes)) / (1024.0 * 1024.0);
        const ms: u64 = sw.read() / std.time.ns_per_ms;
        log.info("  [disk-cache] persisted {d}/{d} tokens (+{d} chunks, {d} ssm-cp, {d:.1} MB, {d}ms); resident={d:.1} MB ({d} entries)\n", .{
            kv_len,                                                        kv_target,              chunks_done - keep, new_entry.ssm_positions.len, wrote_mb, ms,
            @as(f64, @floatFromInt(self.total_bytes)) / (1024.0 * 1024.0), self.entries.items.len,
        });
        // The one completion marker: every chunk and every wanted checkpoint is staged. A
        // bounded flush leaves it out and `disk_dirty` set. A write that already failed for this
        // entry makes `.persisted` a promise nothing can keep.
        var whole = complete;
        if (whole) {
            _ = self.harvestWriteFailures();
            if (self.entryPoisoned(id)) whole = false;
        }
        if (whole) {
            log.info("  [disk-cache] e{d} complete on disk: {d} tokens, {d} chunks, {d} ssm-cp\n", .{ id, kv_len, new_entry.chunk_bytes.len, new_entry.ssm_positions.len });
        }
        return if (whole) .persisted else .partial;
    }

    /// Does the index agree that this tier holds a complete, restorable copy of `tokens`? Two
    /// bars before a RAM entry may be discarded: the token record covers `tokens` at the same
    /// key with `kv_len` reaching the persist target, and `chunk_bytes` has one non-zero entry
    /// per implied chunk.
    pub fn holdsFullPrefix(
        self: *const DiskTier,
        kv_entries: []const transformer_mod.KVCacheEntry,
        step: usize,
        tokens: []const u32,
        has_tools: bool,
        config: kv_quant.KVQuantConfig,
        media: []const MediaSpan,
    ) bool {
        return self.fullPrefixEntryId(kv_entries, step, tokens, has_tools, config, media) != null;
    }

    /// `holdsFullPrefix`, returning the entry's id so the caller can ask
    /// `entryWritesPending`. The record must carry a span list agreeing
    /// across `tokens` (`media` empty = a text turn).
    pub fn fullPrefixEntryId(
        self: *const DiskTier,
        kv_entries: []const transformer_mod.KVCacheEntry,
        step: usize,
        tokens: []const u32,
        has_tools: bool,
        config: kv_quant.KVQuantConfig,
        media: []const MediaSpan,
    ) ?u64 {
        const target = persistTargetLen(kv_entries, step, tokens.len);
        if (target == 0) return null;
        for (self.entries.items) |*e| {
            if (e.kind != .kv) continue;
            if (e.poisoned) continue;
            if (e.has_tools != has_tools) continue;
            if (!std.meta.eql(e.quant, config)) continue;
            if (e.tokens.len < tokens.len) continue;
            if (!std.mem.eql(u32, e.tokens[0..tokens.len], tokens)) continue;
            if (mediaSharedBound(e.media, media) < tokens.len) continue;
            if (e.kv_len < target) continue;
            const want: usize = (@as(usize, e.kv_len) + self.chunk_tokens - 1) / self.chunk_tokens;
            if (e.chunk_bytes.len < want) continue;
            var whole = true;
            for (e.chunk_bytes[0..want]) |b| {
                if (b == 0) whole = false;
            }
            if (whole) return e.id;
        }
        return null;
    }

    /// Sidecar-only append: KV chunks are already fully on disk (superseded
    /// on KV) but the entry has pending SSM checkpoints (byte-capped across
    /// turns) and/or a missing spec snapshot this commit carries. Writes the
    /// missing pieces into the existing dir + rewrites meta. Never touches
    /// the KV chunks or the token record.
    fn appendSsmOnly(
        self: *DiskTier,
        idx: usize,
        ssm_checkpoints: ?[]const transformer_mod.SSMCheckpoint,
        dflash_snap: ?SpecCommit,
        mtp_snap: ?SpecCommit,
        s: mlx.mlx_stream,
    ) !PersistOutcome {
        const dir_rel = try std.fmt.allocPrint(self.allocator, "{s}/e{d}", .{ self.root, self.entries.items[idx].id });
        defer self.allocator.free(dir_rel);
        const e = &self.entries.items[idx];
        // Chunks and the token record are untouched here, so the bill moves by the non-chunk files.
        const old_non_chunk = nonChunkBytes(e);
        var written_bytes: u64 = 0;
        // Write-ahead bound: the token record, not the flushed kv_len — a
        // checkpoint beyond the current chunks is position-keyed and becomes
        // restorable when a later extend raises kv_len past it.
        var ssm_res = try self.persistSsmCheckpoints(e.id, dir_rel, @intCast(e.tokens.len), e.ssm_positions, e.ssm_bytes, ssm_checkpoints, &written_bytes, s, self.max_flush_bytes);
        errdefer ssm_res.deinit(self.allocator);
        const qsa_res = try self.persistQsaHistory(dir_rel, ssm_checkpoints, e.inherited_qsa, e.qsa_history_rows, e.qsa_history_bytes, e.kv_len, s);

        if (specWorkPending(e, dflash_snap, mtp_snap)) {
            const spec_res: SpecSidecarResult = self.writeSpecSidecar(dir_rel, dflash_snap, mtp_snap, s) catch |err| blk: {
                log.warn("  [disk-cache] spec persist failed: {s} — entry keeps its old spec\n", .{@errorName(err)});
                break :blk .{ .bytes = e.spec_bytes, .dflash = e.spec_dflash, .mtp = e.spec_mtp };
            };
            e.spec_bytes = spec_res.bytes;
            e.spec_dflash = spec_res.dflash;
            e.spec_mtp = spec_res.mtp;
        }

        self.allocator.free(e.ssm_positions);
        self.allocator.free(e.ssm_bytes);
        e.ssm_positions = ssm_res.positions;
        e.ssm_bytes = ssm_res.bytes;
        const still_linked = ssm_res.still_linked;
        // The arrays are the entry's from here: disarm the errdefer, or a failed
        // writeMeta frees what the entry owns and the next removal double-frees.
        ssm_res.positions = &.{};
        ssm_res.bytes = &.{};
        if (qsa_res.inherited) {
            e.inherited_qsa = true;
        } else if (qsa_res.bytes > 0) {
            e.qsa_history_bytes = qsa_res.bytes;
            e.qsa_history_rows = qsa_res.rows;
            e.inherited_qsa = false;
        }
        const delta: i64 = @as(i64, @intCast(nonChunkBytes(e))) - @as(i64, @intCast(old_non_chunk)) + @as(i64, @intCast(still_linked));
        e.bytes = clampAdd(e.bytes, delta);
        self.total_bytes = clampAdd(self.total_bytes, delta);
        e.last_used = self.bump();
        try self.writeMeta(e.*);
        self.bytes_persisted += written_bytes;
        self.gcToBudget();
        return if (ssm_res.complete) .persisted else .partial;
    }

    // ── Spec-snapshot persistence (v4: dflash context / MTP history) ──

    const SpecSidecarResult = struct {
        bytes: u64 = 0,
        dflash: ?SpecMeta = null,
        mtp: ?SpecMeta = null,
    };

    /// Does this commit carry a spec payload the entry lacks? Mirrors
    /// `ssmWorkPending`'s role for the superseded no-op decision. A present
    /// spec is never "updated" at the same tokens — same tokens, same
    /// committed state.
    fn specWorkPending(e: *const IndexEntry, dflash: ?SpecCommit, mtp: ?SpecCommit) bool {
        if (dflash != null and e.spec_dflash == null) return true;
        const incoming = mtp orelse return false;
        const stored = e.spec_mtp orelse return true;
        if (!std.meta.eql(stored.quant, incoming.config)) return true;
        if (incoming.head_aux != null and stored.head == null) return true;
        // Rewriting the whole sidecar for a carry must not discard a longer history or a saved head.
        const tail = incoming.tail_hidden orelse return false;
        return stored.tail_width == 0 and stored.base == incoming.base_pos and stored.step == incoming.step and
            stored.head == null and e.spec_dflash == null and specTailWidth(tail) > 0;
    }

    /// Write (or delete) the entry's ONE spec sidecar from this commit's
    /// snapshots. Tensors are sliced to `step` positions (the snapshot buffer
    /// can hold a stale draft tail past it) and keyed `d{layer}.*` /
    /// `m{layer}.*` with the trunk chunks' kind suffixes.
    fn writeSpecSidecar(self: *DiskTier, dir_abs: []const u8, dflash: ?SpecCommit, mtp: ?SpecCommit, s: mlx.mlx_stream) !SpecSidecarResult {
        // Best-effort by contract: the callers log the failure and keep going. The
        // latch a raise plants is process-wide, so a write we already reported must
        // drop what it set — or the next decode tick fails an unrelated request.
        const had_error = mlx.errorPending();
        errdefer mlx.dropLatchedErrorUnless(had_error);
        const path = try std.fmt.allocPrint(self.allocator, "{s}/spec.safetensors\x00", .{dir_abs});
        defer self.allocator.free(path);
        if (dflash == null and mtp == null) {
            std.Io.Dir.deleteFileAbsolute(self.io, path[0 .. path.len - 1]) catch {};
            return .{};
        }
        const tensor_map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(tensor_map);
        const meta_map = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta_map);
        var res: SpecSidecarResult = .{};
        if (dflash) |dc| res.dflash = try self.insertSpecTensors(tensor_map, "d", dc, s);
        if (mtp) |mc| res.mtp = try self.insertSpecTensors(tensor_map, "m", mc, s);
        try mlx.check(mlx.mlx_save_safetensors(@ptrCast(path.ptr), tensor_map, meta_map));
        res.bytes = fileSize(self.io, path[0 .. path.len - 1]) orelse 0;
        return res;
    }

    fn insertSpecTensors(self: *DiskTier, map: mlx.mlx_map_string_to_array, prefix: []const u8, sc: SpecCommit, s: mlx.mlx_stream) !SpecMeta {
        if (sc.step == 0) return error.DiskCacheEmptyEntry;
        const limit: u32 = @intCast(sc.step);
        const is_quant = sc.config.isQuant();
        const has_biases = sc.config.hasBiases();
        for (sc.entries, 0..) |*entry, li| {
            if (!entry.initialized) continue;
            try self.insertSpecSlice(map, prefix, li, "k", try splitRows(entry.prefix_keys, entry.keys, @intCast(entry.prefix_len), 0, limit, s));
            try self.insertSpecSlice(map, prefix, li, "v", try splitRows(entry.prefix_values, entry.values, @intCast(entry.prefix_len), 0, limit, s));
            if (is_quant) {
                try self.insertSpecSlice(map, prefix, li, "ks", try sliceRows(entry.keys_scales, 0, limit, s));
                if (has_biases) try self.insertSpecSlice(map, prefix, li, "kb", try sliceRows(entry.keys_biases, 0, limit, s));
                try self.insertSpecSlice(map, prefix, li, "vs", try sliceRows(entry.values_scales, 0, limit, s));
                if (has_biases) try self.insertSpecSlice(map, prefix, li, "vb", try sliceRows(entry.values_biases, 0, limit, s));
            }
        }
        // v5 head half: the QSA raw-key history and pooled bank go in whole.
        var head: ?SpecHeadMeta = null;
        if (sc.head_aux) |a| {
            // A history that is not exactly `limit` rows is not persistable: drop the head half, keep the KV.
            const hist: c_int = if (a.qsa_rows > 0) a.qsa_rows else blk: {
                if (a.aux_state.ctx == null) break :blk 0;
                const sh = mlx.getShape(a.aux_state);
                break :blk if (sh.len >= 2) sh[1] else 0;
            };
            // `qsa_rows` reports the checkpoint position even when the raw ring is
            // gone, so a pooled-only head has no `h.aux` to write: the loader refuses
            // a head half without it, and an empty array raises inside mlx.
            const rows_ok = hist == @as(c_int, @intCast(limit)) and a.aux_state.ctx != null;
            if (rows_ok) {
                try self.insertSpecArray(map, prefix, "h.aux", a.aux_state);
                if (a.qsa_pooled.ctx != null) try self.insertSpecArray(map, prefix, "h.pooled", a.qsa_pooled);
                var hm: SpecHeadMeta = .{
                    .pos_base = sc.head_pos_base,
                    .ratio = a.qsa_ratio,
                    .pooled = a.qsa_pooled.ctx != null,
                    .rows = hist,
                };
                // v8: the leftovers a warm clamp reads, one tensor each (at most ratio-1 rows).
                for (sc.head_marks) |mk| {
                    if (mk.rows.ctx == null or mk.pos > hist) continue;
                    if (hm.mark_count == transformer_mod.QSA_HEAD_MARKS_MAX) break;
                    var kind_buf: [16]u8 = undefined;
                    const kind = try std.fmt.bufPrint(&kind_buf, "h.lv{d}", .{hm.mark_count});
                    try self.insertSpecArray(map, prefix, kind, mk.rows);
                    hm.marks[hm.mark_count] = mk.pos;
                    hm.mark_count += 1;
                }
                head = hm;
            }
        }
        const tail_width = if (sc.tail_hidden) |h| specTailWidth(h) else 0;
        if (tail_width > 0) try self.insertSpecArray(map, prefix, "tail", sc.tail_hidden.?);
        return .{
            .base = sc.base_pos,
            .step = limit,
            .layers = @intCast(sc.entries.len),
            .quant = sc.config,
            .head = head,
            .tail_width = tail_width,
        };
    }

    fn insertSpecArray(self: *DiskTier, map: mlx.mlx_map_string_to_array, prefix: []const u8, kind: []const u8, arr: mlx.mlx_array) !void {
        const key = try std.fmt.allocPrint(self.allocator, "{s}{s}\x00", .{ prefix, kind });
        defer self.allocator.free(key);
        try mlx.check(mlx.mlx_map_string_to_array_insert(map, @ptrCast(key.ptr), arr));
    }

    fn insertSpecSlice(self: *DiskTier, map: mlx.mlx_map_string_to_array, prefix: []const u8, layer: usize, kind: []const u8, sliced: mlx.mlx_array) !void {
        defer _ = mlx.mlx_array_free(sliced);
        const key = try std.fmt.allocPrint(self.allocator, "{s}{d}.{s}\x00", .{ prefix, layer, kind });
        defer self.allocator.free(key);
        try mlx.check(mlx.mlx_map_string_to_array_insert(map, @ptrCast(key.ptr), sliced));
    }

    /// Load one persisted spec snapshot as a transient `KVCacheSnapshot` the
    /// caller restores from and then deinits. Best-effort in every direction:
    /// null when the entry has none, the recorded geometry doesn't fit the
    /// target (layer count / quant config — `KVCache.restore` asserts equal
    /// lengths, so the check lives here), or the file is unreadable. The
    /// caller then starts blind, never wrong.
    pub fn loadSpecSnap(
        self: *DiskTier,
        idx: usize,
        which: SpecKind,
        expected_layers: usize,
        target_config: kv_quant.KVQuantConfig,
    ) ?struct {
        snap: transformer_mod.KVCacheSnapshot,
        base: usize,
        /// v5 qwen4_exp head half; null on every other entry.
        head_aux: ?transformer_mod.SSMCacheEntrySnapshot = null,
        head_pos_base: c_int = 0,
        /// v8: the head's checkpoint-position leftovers. Empty on a v5..v7 sidecar, which
        /// clamps as it does today (a mid-block warm clamp declines, head starts blind).
        head_marks: transformer_mod.QsaHeadMarkSet = .{},
        /// Decode-end carry row (`{prefix}tail`), or null when absent or unreadable.
        tail_hidden: ?mlx.mlx_array = null,
    } {
        if (idx >= self.entries.items.len or self.entries.items[idx].kind != .kv) return null;
        const e = &self.entries.items[idx];
        const meta = (switch (which) {
            .dflash => e.spec_dflash,
            .mtp => e.spec_mtp,
        }) orelse return null;
        if (meta.layers != expected_layers) return null;
        if (!std.meta.eql(meta.quant, target_config)) {
            log.info("  [disk-cache] spec sidecar declined (quant mismatch)\n", .{});
            return null;
        }

        // A broken optional sidecar is a miss. Keep its MLX error out of the next forward.
        const had_error = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had_error);
        const load_s = mlx.weightLoadStream();
        defer _ = mlx.mlx_stream_free(load_s);
        const path = std.fmt.allocPrint(self.allocator, "{s}/e{d}/spec.safetensors\x00", .{ self.root, e.id }) catch return null;
        defer self.allocator.free(path);
        var tensor_map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(tensor_map);
        var meta_map = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta_map);
        mlx.check(mlx.mlx_load_safetensors(&tensor_map, &meta_map, @ptrCast(path.ptr), load_s)) catch return null;

        const prefix: []const u8 = switch (which) {
            .dflash => "d",
            .mtp => "m",
        };
        const kinds: []const []const u8 = kvKinds(meta.quant.scheme);
        if (meta.quant.scheme == .sym_i8 and (meta.quant.bits != 8 or meta.quant.group_size != kv_quant.sym_i8_group_size)) {
            return null;
        }

        const entries = self.allocator.alloc(transformer_mod.KVCacheEntry, expected_layers) catch return null;
        for (entries) |*en| en.* = transformer_mod.newEmptyKVEntry();
        var snap: transformer_mod.KVCacheSnapshot = .{
            .entries = entries,
            .step = meta.step,
            .allocator = self.allocator,
            .config = meta.quant,
        };
        var ok = true;
        outer: for (entries, 0..) |*en, li| {
            for (kinds, 0..) |kind, ki| {
                const key = std.fmt.allocPrint(self.allocator, "{s}{d}.{s}\x00", .{ prefix, li, kind }) catch {
                    ok = false;
                    break :outer;
                };
                defer self.allocator.free(key);
                var arr = mlx.mlx_array_new();
                if (mlx.mlx_map_string_to_array_get(&arr, tensor_map, @ptrCast(key.ptr)) != 0) {
                    _ = mlx.mlx_array_free(arr);
                    if (ki == 0) continue :outer; // layer absent — stays uninitialized
                    ok = false; // partial layer = corrupt
                    break :outer;
                }
                if (!validateKvTensorLayout(meta.quant, ki, arr)) {
                    _ = mlx.mlx_array_free(arr);
                    ok = false;
                    break :outer;
                }
                // transfer the +1 handed by _get, replacing the empty handle
                if (meta.quant.scheme == .sym_i8) {
                    switch (ki) {
                        0 => {
                            _ = mlx.mlx_array_free(en.keys);
                            en.keys = arr;
                        },
                        1 => {
                            _ = mlx.mlx_array_free(en.values);
                            en.values = arr;
                        },
                        2 => {
                            _ = mlx.mlx_array_free(en.keys_scales);
                            en.keys_scales = arr;
                        },
                        3 => {
                            _ = mlx.mlx_array_free(en.values_scales);
                            en.values_scales = arr;
                        },
                        else => unreachable,
                    }
                } else {
                    switch (ki) {
                        0 => {
                            _ = mlx.mlx_array_free(en.keys);
                            en.keys = arr;
                        },
                        1 => {
                            _ = mlx.mlx_array_free(en.values);
                            en.values = arr;
                        },
                        2 => {
                            _ = mlx.mlx_array_free(en.keys_scales);
                            en.keys_scales = arr;
                        },
                        3 => {
                            _ = mlx.mlx_array_free(en.keys_biases);
                            en.keys_biases = arr;
                        },
                        4 => {
                            _ = mlx.mlx_array_free(en.values_scales);
                            en.values_scales = arr;
                        },
                        5 => {
                            _ = mlx.mlx_array_free(en.values_biases);
                            en.values_biases = arr;
                        },
                        else => unreachable,
                    }
                }
            }
            if (meta.quant.scheme == .sym_i8 and !validateSym8LayerWidths(en.keys, en.keys_scales, en.values, en.values_scales, meta.quant.group_size)) {
                ok = false;
                break :outer;
            }
            en.offset = meta.step;
            en.initialized = true;
        }
        if (!ok) {
            snap.deinit();
            return null;
        }
        // Checked eval: a corrupt file surfaces its MLX error HERE (lazy Load
        // reads data at eval), not mid-forward after the restore.
        {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            var count: usize = 0;
            for (entries) |*en| {
                if (!en.initialized) continue;
                _ = mlx.mlx_vector_array_append_value(vec, en.keys);
                _ = mlx.mlx_vector_array_append_value(vec, en.values);
                if (meta.quant.isQuant()) {
                    _ = mlx.mlx_vector_array_append_value(vec, en.keys_scales);
                    _ = mlx.mlx_vector_array_append_value(vec, en.values_scales);
                    if (meta.quant.hasBiases()) {
                        _ = mlx.mlx_vector_array_append_value(vec, en.keys_biases);
                        _ = mlx.mlx_vector_array_append_value(vec, en.values_biases);
                    }
                }
                count += 1;
            }
            if (count > 0) {
                mlx.check(mlx.mlx_eval(vec)) catch {
                    snap.deinit();
                    return null;
                };
            }
        }
        // v5 head half, best-effort: a pre-v5 sidecar returns none and the head declines the adoption.
        var head_aux: ?transformer_mod.SSMCacheEntrySnapshot = null;
        var head_pos_base: c_int = 0;
        var head_marks: transformer_mod.QsaHeadMarkSet = .{};
        if (meta.head) |hm| head: {
            const aux = getSpecArray(tensor_map, self.allocator, prefix, "h.aux") orelse break :head;
            var snap_aux: transformer_mod.SSMCacheEntrySnapshot = .{
                .conv_state = mlx.mlx_array_new(),
                .ssm_state = mlx.mlx_array_new(),
                .initialized = true,
                .aux_state = aux,
                .qsa_ratio = hm.ratio,
            };
            if (hm.pooled) {
                snap_aux.qsa_pooled = getSpecArray(tensor_map, self.allocator, prefix, "h.pooled") orelse {
                    transformer_mod.ssmSnapshotDeinit(&snap_aux);
                    break :head;
                };
            }
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            _ = mlx.mlx_vector_array_append_value(vec, snap_aux.aux_state);
            if (snap_aux.qsa_pooled.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, snap_aux.qsa_pooled);
            mlx.check(mlx.mlx_eval(vec)) catch {
                transformer_mod.ssmSnapshotDeinit(&snap_aux);
                break :head;
            };
            snap_aux.qsa_rows = hm.rows;
            head_aux = snap_aux;
            head_pos_base = hm.pos_base;
            for (hm.marks[0..hm.mark_count], 0..) |pos, mi| {
                var kind_buf: [16]u8 = undefined;
                const kind = std.fmt.bufPrint(&kind_buf, "h.lv{d}", .{mi}) catch break;
                const arr = getSpecArray(tensor_map, self.allocator, prefix, kind) orelse break;
                const one = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(one);
                _ = mlx.mlx_vector_array_append_value(one, arr);
                mlx.check(mlx.mlx_eval(one)) catch {
                    _ = mlx.mlx_array_free(arr);
                    break;
                };
                head_marks.put(pos, arr);
            }
        }
        const tail_hidden = if (which == .mtp and meta.tail_width > 0) self.loadSpecTail(tensor_map, prefix, meta.tail_width) else null;
        return .{ .snap = snap, .base = meta.base, .head_aux = head_aux, .head_pos_base = head_pos_base, .head_marks = head_marks, .tail_hidden = tail_hidden };
    }

    fn specTailWidth(tail: mlx.mlx_array) u32 {
        if (tail.ctx == null) return 0;
        const shape = mlx.getShape(tail);
        if (shape.len != 3 or shape[0] != 1 or shape[1] != 1 or shape[2] <= 0) return 0;
        return switch (mlx.mlx_array_dtype(tail)) {
            .bfloat16, .float16, .float32 => @intCast(shape[2]),
            else => 0,
        };
    }

    fn loadSpecTail(self: *DiskTier, map: mlx.mlx_map_string_to_array, prefix: []const u8, width: u32) ?mlx.mlx_array {
        const tail = getSpecArray(map, self.allocator, prefix, "tail") orelse return null;
        if (specTailWidth(tail) == width) {
            if (mlx.check(mlx.mlx_array_eval(tail))) return tail else |_| {}
        }
        _ = mlx.mlx_array_free(tail);
        return null;
    }

    /// One optional non-layer tensor out of the loaded sidecar map (+1 handle), or null.
    fn getSpecArray(map: mlx.mlx_map_string_to_array, allocator: std.mem.Allocator, prefix: []const u8, kind: []const u8) ?mlx.mlx_array {
        const key = std.fmt.allocPrint(allocator, "{s}{s}\x00", .{ prefix, kind }) catch return null;
        defer allocator.free(key);
        var arr = mlx.mlx_array_new();
        if (mlx.mlx_map_string_to_array_get(&arr, map, @ptrCast(key.ptr)) != 0) {
            _ = mlx.mlx_array_free(arr);
            return null;
        }
        return arr;
    }

    /// One staged tensor on the way to a safetensors file.
    pub const NamedTensor = struct { key: []u8, arr: mlx.mlx_array };

    pub fn freeNamed(self: *DiskTier, list: *std.ArrayList(NamedTensor)) void {
        for (list.items) |*t| {
            self.allocator.free(t.key);
            _ = mlx.mlx_array_free(t.arr);
        }
        list.deinit(self.allocator);
    }

    /// The first chunk holding the ring layers once chunks [0, kept) stay as they are (holding them from `kept_from`)
    /// and the rest are written from rings whose rows start at `ring_base`.
    fn ringFromChunk(self: *const DiskTier, ring_base: usize, kept: u32, kept_from: u32) u32 {
        const first_whole: u32 = @intCast((ring_base + self.chunk_tokens - 1) / self.chunk_tokens);
        return if (first_whole > kept) first_whole else @min(kept_from, kept);
    }

    /// Write (or, under SSD-first, stage) one KV chunk; ring layers only `with_rings`. Returns the file's byte size.
    fn writeChunkFile(
        self: *DiskTier,
        kv_entries: []const transformer_mod.KVCacheEntry,
        config: kv_quant.KVQuantConfig,
        dir_abs: []const u8,
        chunk_idx: u32,
        c0: u32,
        c1: u32,
        with_rings: bool,
        s: mlx.mlx_stream,
    ) !u64 {
        var list = std.ArrayList(NamedTensor).empty;
        defer self.freeNamed(&list);

        const is_quant = config.isQuant();
        const has_biases = config.hasBiases();
        for (kv_entries, 0..) |*entry, li| {
            if (!entry.initialized) continue;
            if (entry.keep > 0 and !with_rings) continue;
            if (entry.base > c0) return error.SlidingRowsDropped;
            const r0: u32 = c0 - @as(u32, @intCast(entry.base));
            const r1: u32 = c1 - @as(u32, @intCast(entry.base));
            try self.appendSlice(&list, li, "k", try splitRows(entry.prefix_keys, entry.keys, @intCast(entry.prefix_len), r0, r1, s));
            try self.appendSlice(&list, li, "v", try splitRows(entry.prefix_values, entry.values, @intCast(entry.prefix_len), r0, r1, s));
            if (is_quant) {
                try self.appendSlice(&list, li, "ks", try sliceRows(entry.keys_scales, r0, r1, s));
                if (has_biases) try self.appendSlice(&list, li, "kb", try sliceRows(entry.keys_biases, r0, r1, s));
                try self.appendSlice(&list, li, "vs", try sliceRows(entry.values_scales, r0, r1, s));
                if (has_biases) try self.appendSlice(&list, li, "vb", try sliceRows(entry.values_biases, r0, r1, s));
            }
        }

        const path = try std.fmt.allocPrint(self.allocator, "{s}/c{d:0>6}.safetensors", .{ dir_abs, chunk_idx });
        if (self.writer) |w| {
            // The readback stays here (mlx arrays are inference-thread-owned); only bytes cross.
            const bytes = self.serializeSafetensors(list.items, no_meta, s) catch |err| {
                self.allocator.free(path);
                return err;
            };
            const n = bytes.len;
            w.submit(path, bytes); // takes both buffers
            return n;
        }
        defer self.allocator.free(path);
        const tensor_map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(tensor_map);
        const meta_map = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta_map);
        for (list.items) |*t| {
            const key_z = try std.fmt.allocPrint(self.allocator, "{s}\x00", .{t.key});
            defer self.allocator.free(key_z);
            try mlx.check(mlx.mlx_map_string_to_array_insert(tensor_map, @ptrCast(key_z.ptr), t.arr));
        }
        const path_z = try std.fmt.allocPrint(self.allocator, "{s}\x00", .{path});
        defer self.allocator.free(path_z);
        try mlx.check(mlx.mlx_save_safetensors(@ptrCast(path_z.ptr), tensor_map, meta_map));
        return fileSize(self.io, path) orelse 0;
    }

    fn splitRows(prefix: mlx.mlx_array, tail: mlx.mlx_array, plen: u32, c0: u32, c1: u32, s: mlx.mlx_stream) !mlx.mlx_array {
        if (c0 >= plen) return sliceRows(tail, c0 - plen, c1 - plen, s);
        if (c1 <= plen) return sliceRows(prefix, c0, c1, s);
        const ps = try sliceRows(prefix, c0, plen, s);
        defer _ = mlx.mlx_array_free(ps);
        const ts = try sliceRows(tail, 0, c1 - plen, s);
        defer _ = mlx.mlx_array_free(ts);
        const parts = [_]mlx.mlx_array{ ps, ts };
        const vec = mlx.mlx_vector_array_new_data(&parts, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        var joined = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(joined);
        try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 2, s));
        return joined;
    }

    fn sliceRows(buf: mlx.mlx_array, c0: u32, c1: u32, s: mlx.mlx_stream) !mlx.mlx_array {
        if (buf.ctx == null) return error.DiskCacheBadShape;
        const shape = mlx.getShape(buf);
        if (shape.len != 4 or shape[2] < c1) return error.DiskCacheBadShape;
        var sliced = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(sliced);
        const st = [_]c_int{ 0, 0, @intCast(c0), 0 };
        const sp = [_]c_int{ shape[0], shape[1], @intCast(c1), shape[3] };
        const sd = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&sliced, buf, &st, 4, &sp, 4, &sd, 4, s));
        return sliced;
    }

    fn appendSlice(self: *DiskTier, list: *std.ArrayList(NamedTensor), layer: usize, kind: []const u8, sliced: mlx.mlx_array) !void {
        errdefer _ = mlx.mlx_array_free(sliced);
        const key = try std.fmt.allocPrint(self.allocator, "l{d}.{s}", .{ layer, kind });
        errdefer self.allocator.free(key);
        try list.append(self.allocator, .{ .key = key, .arr = sliced });
    }

    /// Make every tensor contiguous in place and materialize the list with exactly one batched
    /// `mlx_eval`, as `mlx::core::save_safetensors` does. A per-tensor eval is a full GPU sync each.
    fn materializeContiguous(tensors: []NamedTensor, s: mlx.mlx_stream) !void {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (tensors) |*t| {
            var cont = mlx.mlx_array_new();
            {
                // `cont` is owned locally only until the transfer below; nothing fallible may sit
                // between this scope's close and `t.arr = cont`, or the list's `freeNamed` double-frees.
                errdefer _ = mlx.mlx_array_free(cont);
                try mlx.check(mlx.mlx_contiguous(&cont, t.arr, false, s));
            }
            _ = mlx.mlx_array_free(t.arr);
            t.arr = cont;
            try mlx.check(mlx.mlx_vector_array_append_value(vec, t.arr));
        }
        _ = serialize_eval_count.fetchAdd(1, .monotonic);
        try mlx.check(mlx.mlx_eval(vec));
    }

    /// Serialize a tensor list into one safetensors byte image, exactly as `mlx::core::save_safetensors` does.
    fn serializeSafetensors(self: *DiskTier, tensors: []NamedTensor, meta: []const MetaPair, s: mlx.mlx_stream) ![]u8 {
        try materializeContiguous(tensors, s);
        return self.encodeSafetensors(tensors, meta);
    }

    /// One `__metadata__` entry. The encoder refuses anything needing JSON escaping.
    pub const MetaPair = struct { key: []const u8, value: []const u8 };

    const no_meta: []const MetaPair = &[_]MetaPair{};

    /// Is `v` safe inside a JSON string with no escaping?
    fn plainJsonAscii(v: []const u8) bool {
        for (v) |c| {
            if (c < 0x20 or c > 0x7e or c == '"' or c == '\\') return false;
        }
        return true;
    }

    /// Header + payload encode over an already-materialized tensor list. Evaluates nothing.
    fn encodeSafetensors(self: *DiskTier, tensors: []const NamedTensor, meta: []const MetaPair) ![]u8 {
        var data_len: u64 = 0;
        for (tensors) |*t| data_len += nbytesOf(t.arr);

        var header = std.ArrayList(u8).empty;
        defer header.deinit(self.allocator);
        const hw = &header;
        try hw.appendSlice(self.allocator, "{\"__metadata__\":{");
        for (meta, 0..) |m, mi| {
            if (!plainJsonAscii(m.key) or !plainJsonAscii(m.value)) return error.DiskCacheBadMetadata;
            if (mi > 0) try hw.appendSlice(self.allocator, ",");
            try hw.print(self.allocator, "\"{s}\":\"{s}\"", .{ m.key, m.value });
        }
        try hw.appendSlice(self.allocator, "}");
        var off: u64 = 0;
        for (tensors) |*t| {
            const nb = nbytesOf(t.arr);
            const dname = safetensorsDtypeName(mlx.mlx_array_dtype(t.arr)) orelse return error.DiskCacheBadDtype;
            try hw.print(self.allocator, ",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ t.key, dname });
            for (mlx.getShape(t.arr), 0..) |d, i| {
                if (i > 0) try hw.appendSlice(self.allocator, ",");
                try hw.print(self.allocator, "{d}", .{d});
            }
            try hw.print(self.allocator, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + nb });
            off += nb;
        }
        try hw.appendSlice(self.allocator, "}");

        const total = 8 + header.items.len + data_len;
        const out = try self.blob_allocator.alloc(u8, total);
        errdefer self.blob_allocator.free(out);
        std.mem.writeInt(u64, out[0..8], @intCast(header.items.len), .little);
        @memcpy(out[8 .. 8 + header.items.len], header.items);
        var cursor: usize = 8 + header.items.len;
        for (tensors) |*t| {
            const nb: usize = @intCast(nbytesOf(t.arr));
            if (nb == 0) continue;
            const src = rawBytes(t.arr) orelse return error.DiskCacheUnreadable;
            @memcpy(out[cursor .. cursor + nb], src[0..nb]);
            cursor += nb;
        }
        return out;
    }

    // ── SSM checkpoint persistence (Phase 3, hybrid archs) ──

    const SsmPersistResult = struct {
        /// Persisted checkpoint positions, sorted ascending. Owned.
        positions: []u32,
        /// Per-file byte sizes, parallel to `positions`. Owned.
        bytes: []u64,
        /// All target checkpoints made it to disk this flush (false → the
        /// per-flush byte cap deferred some; the caller keeps the entry dirty).
        complete: bool,
        /// Bytes of retention-dropped files another entry still hard-links (a
        /// chunk-share heir or donor): the volume did not get them back, so a
        /// delta-billed caller must not drop them from `total_bytes`.
        still_linked: u64 = 0,

        fn deinit(self: *SsmPersistResult, allocator: std.mem.Allocator) void {
            allocator.free(self.positions);
            allocator.free(self.bytes);
        }
    };

    fn findCp(cps: []const transformer_mod.SSMCheckpoint, pos: u32) ?*const transformer_mod.SSMCheckpoint {
        for (cps) |*cp| if (cp.pos == pos) return cp;
        return null;
    }

    /// The set of checkpoint positions that SHOULD be on disk after this
    /// flush: `SSM_DISK_MAX_PER_ENTRY` of (already-persisted ∪ newly-eligible), thinned
    /// span-preservingly. Eligible = a RAM checkpoint at a position within the
    /// KV now on disk (a hybrid restore needs KV covering [0, cp_pos)).
    /// Sorted ascending; caller frees.
    fn ssmTargetPositions(self: *DiskTier, old_positions: []const u32, cps: []const transformer_mod.SSMCheckpoint, kv_len: u32) ![]u32 {
        var set = std.ArrayList(u32).empty;
        errdefer set.deinit(self.allocator);
        try set.appendSlice(self.allocator, old_positions);
        for (cps) |*cp| {
            if (cp.pos == 0 or cp.pos > kv_len) continue;
            const p: u32 = @intCast(cp.pos);
            if (std.mem.indexOfScalar(u32, set.items, p) == null) try set.append(self.allocator, p);
        }
        std.mem.sort(u32, set.items, {}, std.sort.asc(u32));
        // Only the span-preserving policies get anchors; the legacy `.oldest`
        // retention (the highest N) is left exactly as it was.
        const anchors = if (self.cp_thin == .oldest) 0 else self.ssm_low_anchors;
        while (set.items.len > self.ssm_max_per_entry) {
            _ = set.orderedRemove(transformer_mod.positionDropIndexLowAnchored(set.items, self.cp_thin, anchors));
        }
        return set.toOwnedSlice(self.allocator);
    }

    /// Would persisting `cps` add or drop any file for entry `e`? Drives the
    /// superseded no-op vs SSM-only-append decision. Conservative on alloc
    /// failure (returns false → the commit is a harmless no-op; the RAM tier
    /// still holds the checkpoints).
    fn ssmWorkPending(self: *DiskTier, e: *const IndexEntry, cps_opt: ?[]const transformer_mod.SSMCheckpoint, kv_limit: u32) bool {
        const cps = cps_opt orelse return false;
        if (cps.len == 0) return false;
        const target = self.ssmTargetPositions(e.ssm_positions, cps, kv_limit) catch return false;
        defer self.allocator.free(target);
        // A target position missing from disk, OR an on-disk position no
        // longer in target (retention would drop it), is pending work.
        if (target.len != e.ssm_positions.len) return true;
        for (target) |p| {
            if (std.mem.indexOfScalar(u32, e.ssm_positions, p) == null) return true;
        }
        return false;
    }

    /// Persist the eligible SSM checkpoints for one entry: write target
    /// positions not yet on disk (highest-first — the end-of-prompt
    /// checkpoint is the most valuable), delete retention-dropped
    /// positions, and return the resulting on-disk set. `written_bytes`
    /// accumulates the bytes this call wrote; `max_spend` is this call's
    /// own byte share of the flush budget (the caller decides how much of
    /// `max_flush_bytes` the checkpoints get — chunk-first budgeting
    /// starved them to zero on chunk-heavy turns, live).
    /// `kv_limit` is the WRITE-AHEAD bound, not the flushed kv_len: a
    /// checkpoint beyond the chunks this flush reaches is still written
    /// (position-keyed, immutable) and becomes restorable when a later
    /// flush extends the entry's kv_len past it.
    fn persistSsmCheckpoints(
        self: *DiskTier,
        id: u64,
        dir_rel: []const u8,
        kv_limit: u32,
        old_positions: []const u32,
        old_bytes: []const u64,
        cps_opt: ?[]const transformer_mod.SSMCheckpoint,
        written_bytes: *u64,
        s: mlx.mlx_stream,
        max_spend: u64,
    ) !SsmPersistResult {
        const cps: []const transformer_mod.SSMCheckpoint = cps_opt orelse &[_]transformer_mod.SSMCheckpoint{};
        if (cps.len == 0 and old_positions.len == 0) {
            return .{
                .positions = try self.allocator.alloc(u32, 0),
                .bytes = try self.allocator.alloc(u64, 0),
                .complete = true,
            };
        }
        const target = try self.ssmTargetPositions(old_positions, cps, kv_limit);
        defer self.allocator.free(target);

        // Delete positions retention drops (present on disk, absent from target).
        var still_linked: u64 = 0;
        for (old_positions, old_bytes) |p, b| {
            if (std.mem.indexOfScalar(u32, target, p) != null) continue;
            if (self.ssmFileShared(id, p)) still_linked += b;
            self.deleteSsmFile(id, p);
        }

        const Pair = struct { pos: u32, bytes: u64 };
        var pairs = std.ArrayList(Pair).empty;
        defer pairs.deinit(self.allocator);
        var complete = true;

        // Carry over old positions kept by retention (already on disk).
        for (target) |p| {
            if (std.mem.indexOfScalar(u32, old_positions, p)) |oi| {
                try pairs.append(self.allocator, .{ .pos = p, .bytes = old_bytes[oi] });
            }
        }
        // Write new target positions, highest-first.
        var ti = target.len;
        while (ti > 0) : (ti -= 1) {
            const p = target[ti - 1];
            if (std.mem.indexOfScalar(u32, old_positions, p) != null) continue; // already on disk
            const cp = findCp(cps, p) orelse continue;
            // Under SSD-first a checkpoint is written beside its chunk, outside the byte budget;
            // elsewhere its share of the flush budget is bounded by `max_spend` (half the cap —
            // chunk-first budgeting starved them to zero, live).
            if (!self.ssd_first and written_bytes.* >= max_spend) {
                complete = false;
                continue; // share exhausted — persist on a later flush
            }
            const sz = try self.writeSsmFile(dir_rel, cp, s);
            written_bytes.* += sz;
            try pairs.append(self.allocator, .{ .pos = p, .bytes = sz });
        }

        std.mem.sort(Pair, pairs.items, {}, struct {
            fn lt(_: void, a: Pair, b: Pair) bool {
                return a.pos < b.pos;
            }
        }.lt);
        const positions = try self.allocator.alloc(u32, pairs.items.len);
        errdefer self.allocator.free(positions);
        const bytes = try self.allocator.alloc(u64, pairs.items.len);
        for (pairs.items, 0..) |pr, i| {
            positions[i] = pr.pos;
            bytes[i] = pr.bytes;
        }
        return .{ .positions = positions, .bytes = bytes, .complete = complete, .still_linked = still_linked };
    }

    /// `<root>/e<id>/s<pos>.safetensors`, owned by the caller; null when out of memory.
    fn ssmPath(self: *DiskTier, id: u64, pos: u64) ?[]u8 {
        return std.fmt.allocPrint(self.allocator, "{s}/e{d}/s{d:0>7}.safetensors", .{ self.root, id, pos }) catch null;
    }

    /// What deleting the file at `path` (taken) returns to the volume: its size when no other entry
    /// links it, else 0; `missing` when it cannot be named or stat'ed.
    fn freedBytes(self: *DiskTier, path: ?[]u8, missing: u64) u64 {
        const p = path orelse return missing;
        defer self.allocator.free(p);
        const st = statFile(self.io, p) orelse return missing;
        return if (st.nlink <= 1) st.size else 0;
    }

    /// The scan's bill for the file at `path` (taken): a linked inode is paid by the first entry
    /// that sees it; `missing` when it cannot be named or stat'ed.
    fn billedOnce(self: *DiskTier, path: ?[]u8, missing: u64, seen: *std.AutoHashMap(u64, void)) u64 {
        const p = path orelse return missing;
        defer self.allocator.free(p);
        const st = statFile(self.io, p) orelse return missing;
        if (st.nlink <= 1) return st.size;
        const gop = seen.getOrPut(@intCast(st.inode)) catch return st.size;
        return if (gop.found_existing) 0 else st.size;
    }

    /// Is `e<id>/s<pos>` a hard link another entry also holds?
    fn ssmFileShared(self: *DiskTier, id: u64, pos: u32) bool {
        const path = self.ssmPath(id, pos) orelse return false;
        defer self.allocator.free(path);
        const st = statFile(self.io, path) orelse return false;
        return st.nlink > 1;
    }

    /// Write (or, under SSD-first, stage) one SSM checkpoint as `s{pos:0>7}.safetensors`.
    /// Per-layer tensors keyed "l{i}.conv"/"l{i}.ssm"; the `initialized` bitmap rides the
    /// metadata map. Staged because this runs inside the prefill chunk loop, where a
    /// synchronous ~56 MB write was the largest term of the mid-prefill write-through.
    fn writeSsmFile(
        self: *DiskTier,
        dir_rel: []const u8,
        cp: *const transformer_mod.SSMCheckpoint,
        s: mlx.mlx_stream,
    ) !u64 {
        var list = std.ArrayList(NamedTensor).empty;
        defer self.freeNamed(&list);
        var meta = std.ArrayList(MetaPair).empty;
        defer meta.deinit(self.allocator);

        var lc_buf: [24]u8 = undefined;
        const lc = try std.fmt.bufPrint(&lc_buf, "{d}\x00", .{cp.layers.len});
        try meta.append(self.allocator, .{ .key = "layers", .value = lc[0 .. lc.len - 1] });

        var init_buf = std.ArrayList(u8).empty;
        defer init_buf.deinit(self.allocator);
        var num_buf: [16]u8 = undefined;
        for (cp.layers, 0..) |l, li| {
            if (!l.initialized) continue;
            if (init_buf.items.len > 0) try init_buf.append(self.allocator, ',');
            const ns = std.fmt.bufPrint(&num_buf, "{d}", .{li}) catch unreachable;
            try init_buf.appendSlice(self.allocator, ns);
        }
        const init_len = init_buf.items.len;
        try init_buf.append(self.allocator, 0); // NUL-terminate for the C API
        // Taken after the last append: an earlier slice would dangle across list growth.
        try meta.append(self.allocator, .{ .key = "init", .value = init_buf.items[0..init_len] });

        // qwen4_exp aux state rides the same file: `l{d}.aux` / `l{d}.pooled`
        // tensors and `l{d}.ple` = uint32 [9] (valid flag, then the 8 token
        // history slots); the compress ratio is one `qsa_ratio` metadata key.
        var ratio_buf: [16]u8 = undefined;
        var rows_buf: [16]u8 = undefined;
        var ratio_written = false;
        var rows_written = false;
        for (cp.layers, 0..) |l, li| {
            const qsa_hist = transformer_mod.snapshotHasQsaHistory(&l);
            const names = .{ "conv", "ssm", "aux", "pooled" };
            const arrs = .{ l.conv_state, l.ssm_state, l.aux_state, l.qsa_pooled };
            inline for (names, arrs) |name, arr| {
                const skip_qsa = qsa_hist and !test_ssm_write_qsa_aux and (comptime std.mem.eql(u8, name, "pooled"));
                if (arr.ctx != null and !skip_qsa) {
                    const key = try std.fmt.allocPrint(self.allocator, "l{d}." ++ name, .{li});
                    errdefer self.allocator.free(key);
                    // The list owns every handle it holds, so a borrowed checkpoint handle is retained first.
                    var owned = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(owned);
                    try mlx.check(mlx.mlx_array_set(&owned, arr));
                    try list.append(self.allocator, .{ .key = key, .arr = owned });
                }
            }
            if (l.ple_prev_valid) {
                var ple: [9]u32 = undefined;
                ple[0] = 1;
                for (l.ple_prev, 0..) |t, i| ple[1 + i] = t;
                // `mlx_array_new_data` copies, so `ple` may die at the end of this block.
                const ple_arr = mlx.mlx_array_new_data(&ple, &[_]c_int{9}, 1, .uint32);
                errdefer _ = mlx.mlx_array_free(ple_arr);
                const key = try std.fmt.allocPrint(self.allocator, "l{d}.ple", .{li});
                errdefer self.allocator.free(key);
                try list.append(self.allocator, .{ .key = key, .arr = ple_arr });
            }
            if (!ratio_written and (l.qsa_rows > 0 or l.aux_state.ctx != null or l.qsa_pooled.ctx != null)) {
                const rs = try std.fmt.bufPrint(&ratio_buf, "{d}\x00", .{l.qsa_ratio});
                try meta.append(self.allocator, .{ .key = "qsa_ratio", .value = rs[0 .. rs.len - 1] });
                ratio_written = true;
            }
            if (!rows_written and l.qsa_rows > 0) {
                const rs = try std.fmt.bufPrint(&rows_buf, "{d}\x00", .{l.qsa_rows});
                try meta.append(self.allocator, .{ .key = "qsa_rows", .value = rs[0 .. rs.len - 1] });
                rows_written = true;
            }
        }

        if (self.writer) |w| {
            const path = try std.fmt.allocPrint(self.allocator, "{s}/s{d:0>7}.safetensors", .{ dir_rel, cp.pos });
            const bytes = self.serializeSafetensors(list.items, meta.items, s) catch |err| {
                self.allocator.free(path);
                return err;
            };
            const n = bytes.len;
            w.submit(path, bytes); // takes both buffers
            return n;
        }

        const tensor_map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(tensor_map);
        const meta_map = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta_map);
        for (meta.items) |m| {
            const kz = try std.fmt.allocPrint(self.allocator, "{s}\x00", .{m.key});
            defer self.allocator.free(kz);
            const vz = try std.fmt.allocPrint(self.allocator, "{s}\x00", .{m.value});
            defer self.allocator.free(vz);
            try mlx.check(mlx.mlx_map_string_to_string_insert(meta_map, @ptrCast(kz.ptr), @ptrCast(vz.ptr)));
        }
        for (list.items) |*t| {
            const kz = try std.fmt.allocPrint(self.allocator, "{s}\x00", .{t.key});
            defer self.allocator.free(kz);
            try mlx.check(mlx.mlx_map_string_to_array_insert(tensor_map, @ptrCast(kz.ptr), t.arr));
        }
        const path = try std.fmt.allocPrint(self.allocator, "{s}/s{d:0>7}.safetensors\x00", .{ dir_rel, cp.pos });
        defer self.allocator.free(path);
        try mlx.check(mlx.mlx_save_safetensors(@ptrCast(path.ptr), tensor_map, meta_map));
        return fileSize(self.io, path[0 .. path.len - 1]) orelse 0;
    }

    fn qsaHistoryRowsOf(cp: *const transformer_mod.SSMCheckpoint) c_int {
        var r: c_int = 0;
        for (cp.layers) |*l| {
            if (l.qsa_rows > r) r = l.qsa_rows;
            if (!transformer_mod.snapshotHasQsaHistory(l)) continue;
            if (l.aux_state.ctx != null) {
                const sh = mlx.getShape(l.aux_state);
                if (sh.len >= 2 and sh[1] > r) r = sh[1];
            }
        }
        return r;
    }

    fn newestQsaCheckpoint(cps: []const transformer_mod.SSMCheckpoint) ?*const transformer_mod.SSMCheckpoint {
        var i = cps.len;
        while (i > 0) {
            i -= 1;
            if (transformer_mod.checkpointHasQsaPooled(&cps[i])) return &cps[i];
        }
        return null;
    }

    const QsaHistoryResult = struct { bytes: u64 = 0, rows: u32 = 0, inherited: bool = false };

    fn writeQsaHistoryFile(
        self: *DiskTier,
        dir_rel: []const u8,
        cp: *const transformer_mod.SSMCheckpoint,
        s: mlx.mlx_stream,
    ) !u64 {
        var list = std.ArrayList(NamedTensor).empty;
        defer self.freeNamed(&list);
        var meta = std.ArrayList(MetaPair).empty;
        defer meta.deinit(self.allocator);
        var ratio_buf: [16]u8 = undefined;
        var rows_buf: [16]u8 = undefined;
        var ratio_written = false;
        const rows = DiskTier.qsaHistoryRowsOf(cp);
        if (rows > 0) {
            const rs = try std.fmt.bufPrint(&rows_buf, "{d}\x00", .{rows});
            try meta.append(self.allocator, .{ .key = "qsa_rows", .value = rs[0 .. rs.len - 1] });
        }
        for (cp.layers, 0..) |l, li| {
            const names = .{ "aux", "pooled" };
            const arrs = .{ l.aux_state, l.qsa_pooled };
            inline for (names, arrs) |name, arr| {
                if (arr.ctx != null) {
                    const key = try std.fmt.allocPrint(self.allocator, "l{d}." ++ name, .{li});
                    errdefer self.allocator.free(key);
                    var owned = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(owned);
                    try mlx.check(mlx.mlx_array_set(&owned, arr));
                    try list.append(self.allocator, .{ .key = key, .arr = owned });
                }
            }
            if (!ratio_written and (l.aux_state.ctx != null or l.qsa_pooled.ctx != null)) {
                const rs = try std.fmt.bufPrint(&ratio_buf, "{d}\x00", .{l.qsa_ratio});
                try meta.append(self.allocator, .{ .key = "qsa_ratio", .value = rs[0 .. rs.len - 1] });
                ratio_written = true;
            }
        }
        if (list.items.len == 0) return 0;
        if (self.writer) |w| {
            const path = try std.fmt.allocPrint(self.allocator, "{s}/qsa.safetensors", .{dir_rel});
            const bytes = self.serializeSafetensors(list.items, meta.items, s) catch |err| {
                self.allocator.free(path);
                return err;
            };
            const n = bytes.len;
            w.submit(path, bytes);
            return n;
        }
        const tensor_map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(tensor_map);
        const meta_map = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta_map);
        for (meta.items) |m| {
            const kz = try std.fmt.allocPrint(self.allocator, "{s}\x00", .{m.key});
            defer self.allocator.free(kz);
            const vz = try std.fmt.allocPrint(self.allocator, "{s}\x00", .{m.value});
            defer self.allocator.free(vz);
            try mlx.check(mlx.mlx_map_string_to_string_insert(meta_map, @ptrCast(kz.ptr), @ptrCast(vz.ptr)));
        }
        for (list.items) |*t| {
            const kz = try std.fmt.allocPrint(self.allocator, "{s}\x00", .{t.key});
            defer self.allocator.free(kz);
            try mlx.check(mlx.mlx_map_string_to_array_insert(tensor_map, @ptrCast(kz.ptr), t.arr));
        }
        const path = try std.fmt.allocPrint(self.allocator, "{s}/qsa.safetensors\x00", .{dir_rel});
        defer self.allocator.free(path);
        try mlx.check(mlx.mlx_save_safetensors(@ptrCast(path.ptr), tensor_map, meta_map));
        return fileSize(self.io, path[0 .. path.len - 1]) orelse 0;
    }

    fn loadQsaHistoryFile(self: *DiskTier, id: u64, n_layers: usize) !transformer_mod.SSMCheckpoint {
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        const path = try std.fmt.allocPrint(self.allocator, "{s}/e{d}/qsa.safetensors\x00", .{ self.root, id });
        defer self.allocator.free(path);
        if (fileSize(self.io, path[0 .. path.len - 1]) == null) return error.DiskCacheNoCheckpoint;
        var tensor_map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(tensor_map);
        var meta_map = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta_map);
        try mlx.check(mlx.mlx_load_safetensors(&tensor_map, &meta_map, @ptrCast(path.ptr), cpu));

        const layers = try self.allocator.alloc(transformer_mod.SSMCacheEntrySnapshot, n_layers);
        for (layers) |*l| l.* = .{
            .conv_state = mlx.mlx_array_new(),
            .ssm_state = mlx.mlx_array_new(),
            .initialized = false,
        };
        var cp: transformer_mod.SSMCheckpoint = .{ .pos = 0, .layers = layers };
        errdefer cp.deinit(self.allocator);
        for (layers, 0..) |*l, li| {
            const akey = try std.fmt.allocPrint(self.allocator, "l{d}.aux\x00", .{li});
            defer self.allocator.free(akey);
            var aux = mlx.mlx_array_new();
            if (mlx.mlx_map_string_to_array_get(&aux, tensor_map, @ptrCast(akey.ptr)) == 0) {
                l.aux_state = aux;
            } else {
                _ = mlx.mlx_array_free(aux);
            }
            const pkey = try std.fmt.allocPrint(self.allocator, "l{d}.pooled\x00", .{li});
            defer self.allocator.free(pkey);
            var pooled = mlx.mlx_array_new();
            if (mlx.mlx_map_string_to_array_get(&pooled, tensor_map, @ptrCast(pkey.ptr)) == 0) {
                l.qsa_pooled = pooled;
            } else {
                _ = mlx.mlx_array_free(pooled);
            }
        }
        var ratio_c: [*:0]const u8 = undefined;
        if (mlx.mlx_map_string_to_string_get(&ratio_c, meta_map, "qsa_ratio") == 0) {
            const ratio = std.fmt.parseInt(c_int, std.mem.span(ratio_c), 10) catch return error.DiskCacheCorruptSsm;
            for (layers) |*l| l.qsa_ratio = ratio;
        }
        var rows_c: [*:0]const u8 = undefined;
        if (mlx.mlx_map_string_to_string_get(&rows_c, meta_map, "qsa_rows") == 0) {
            const rows = std.fmt.parseInt(c_int, std.mem.span(rows_c), 10) catch return error.DiskCacheCorruptSsm;
            for (layers) |*l| l.qsa_rows = rows;
            cp.pos = @intCast(rows);
        } else {
            cp.pos = @intCast(DiskTier.qsaHistoryRowsOf(&cp));
        }
        {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            var count: usize = 0;
            for (layers) |*l| {
                inline for (.{ l.aux_state, l.qsa_pooled }) |arr| {
                    if (arr.ctx != null) {
                        _ = mlx.mlx_vector_array_append_value(vec, arr);
                        count += 1;
                    }
                }
            }
            if (count > 0) try mlx.check(mlx.mlx_eval(vec));
        }
        if (cp.pos == 0) cp.pos = @intCast(DiskTier.qsaHistoryRowsOf(&cp));
        // A v7 file holds the WHOLE raw history, and a mid-block checkpoint's leftover is
        // interior to it: the ring truncation belongs to the live entry the restore seeds,
        // not to the file it slices that ring out of.
        for (layers) |*l| {
            if (l.qsa_rows == 0) l.qsa_rows = @intCast(cp.pos);
        }
        if (!transformer_mod.checkpointHasQsaHistory(&cp)) return error.DiskCacheNoCheckpoint;
        return cp;
    }

    fn persistQsaHistory(
        self: *DiskTier,
        dir_rel: []const u8,
        cps_opt: ?[]const transformer_mod.SSMCheckpoint,
        inherited: bool,
        inherited_rows: u32,
        held_bytes: u64,
        prefix_rows: u32,
        s: mlx.mlx_stream,
    ) !QsaHistoryResult {
        // A commit with no QSA checkpoint leaves the entry's own file on disk, so it keeps its bill.
        const kept: QsaHistoryResult = .{ .inherited = inherited, .rows = inherited_rows, .bytes = if (inherited) 0 else held_bytes };
        const cps = cps_opt orelse return kept;
        const src = DiskTier.newestQsaCheckpoint(cps) orelse return kept;
        const rows: u32 = @intCast(DiskTier.qsaHistoryRowsOf(src));
        if (inherited and rows > 0 and rows <= inherited_rows and rows <= prefix_rows) {
            return .{ .inherited = true, .rows = @min(inherited_rows, prefix_rows), .bytes = 0 };
        }
        if (inherited) {
            const qpath = try std.fmt.allocPrint(self.allocator, "{s}/qsa.safetensors", .{dir_rel});
            defer self.allocator.free(qpath);
            if (self.writer) |w| w.fence(qpath);
            std.Io.Dir.deleteFileAbsolute(self.io, qpath) catch {};
        }
        const bytes = try self.writeQsaHistoryFile(dir_rel, src, s);
        return .{ .bytes = bytes, .rows = rows, .inherited = false };
    }

    fn deleteSsmFile(self: *DiskTier, id: u64, pos: u32) void {
        const path = self.ssmPath(id, pos) orelse return;
        defer self.allocator.free(path);
        // Drop any queued write for `path` and hand off to the background writer if `path` is mid-write,
        // without blocking prefill on unrelated in-flight writes.
        if (self.writer) |w| {
            if (w.unlinkAsync(path)) return;
        }
        std.Io.Dir.deleteFileAbsolute(self.io, path) catch {};
    }

    // ── Invalidation (mirrors the RAM cache API) ──

    pub fn invalidateAll(self: *DiskTier) void {
        var i = self.entries.items.len;
        while (i > 0) {
            i -= 1;
            self.removeAt(i);
        }
    }

    pub fn invalidateNewest(self: *DiskTier) void {
        if (self.entries.items.len == 0) return;
        var newest_idx: usize = 0;
        var newest_used: u64 = 0;
        for (self.entries.items, 0..) |*e, i| {
            if (e.last_used >= newest_used) {
                newest_used = e.last_used;
                newest_idx = i;
            }
        }
        self.removeAt(newest_idx);
    }

    // ── Internals ──

    fn bump(self: *DiskTier) u64 {
        self.counter += 1;
        return self.counter;
    }

    fn removeAt(self: *DiskTier, idx: usize) void {
        if (self.entries.items[idx].kind == .module) {
            self.retireModuleEntry(&self.entries.items[idx], .cancelled, "module record removed");
            _ = self.cleanupModuleAt(idx);
            return;
        }
        var e = self.entries.swapRemove(idx);
        self.total_bytes -|= self.bytesFreedByRemoving(&e);
        self.deleteEntryDir(e.id);
        self.freeIndexEntryOwned(&e);
    }

    /// Bytes deleting `e`'s directory returns to the volume: its non-chunk files plus every
    /// chunk file nobody else links (`nlink == 1`). The filesystem is the refcount.
    fn bytesFreedByRemoving(self: *DiskTier, e: *const IndexEntry) u64 {
        if (e.kind == .module) return 0;
        const dir_abs = std.fmt.allocPrint(self.allocator, "{s}/e{d}/", .{ self.root, e.id }) catch return e.bytes;
        defer self.allocator.free(dir_abs);
        if (self.writer) |w| w.fence(dir_abs);
        var freed: u64 = @as(u64, e.tokens.len) * 4 + e.spec_bytes;
        // Checkpoints, the QSA history and chunks may be hard links a chunk-share heir or donor
        // also holds: only the last link returns its bytes.
        for (e.ssm_positions, e.ssm_bytes) |pos, b| freed += self.freedBytes(self.ssmPath(e.id, pos), b);
        if (e.qsa_history_bytes > 0) {
            const qp = std.fmt.allocPrint(self.allocator, "{s}qsa.safetensors", .{dir_abs}) catch null;
            freed += self.freedBytes(qp, if (e.inherited_qsa) 0 else e.qsa_history_bytes);
        }
        for (e.chunk_bytes, 0..) |cb, i| {
            const cp = std.fmt.allocPrint(self.allocator, "{s}c{d:0>6}.safetensors", .{ dir_abs, i }) catch null;
            freed += self.freedBytes(cp, if (i >= e.inherited_chunks) cb else 0);
        }
        return freed;
    }

    /// The resident entry whose leading chunk files a new entry for `tokens` may hard-link:
    /// same tool flag and kv-quant config, most whole chunks below the common prefix. Null on
    /// a synchronous RAM-first tier or with chunk sharing off.
    fn chunkShareDonor(self: *DiskTier, tokens: []const u32, kv_target: u32, has_tools: bool, config: kv_quant.KVQuantConfig, media: []const MediaSpan) ?ChunkDonor {
        if (!(self.ssd_first or self.writer != null) or !chunkShareEnabled()) return null;
        // `media` (v9): chunks may only be linked below the point where the two
        // span lists can diverge — above it the donor's rows describe different
        // pixels, not this commit's state.
        var best: ?ChunkDonor = null;
        for (self.entries.items, 0..) |*e, i| {
            if (e.kind != .kv) continue;
            if (e.poisoned) continue; // never inherit from a dead entry
            if (e.has_tools != has_tools) continue;
            if (!std.meta.eql(e.quant, config)) continue;
            const shared: u64 = @min(@min(@min(@as(u64, commonPrefixLen(e.tokens, tokens)), @as(u64, kv_target)),
                @as(u64, e.kv_len)), @as(u64, mediaSharedBound(e.media, media)));
            const whole: u32 = @intCast(shared / self.chunk_tokens);
            const usable: u32 = @min(whole, @as(u32, @intCast(e.chunk_bytes.len)));
            if (usable == 0) continue;
            if (best == null or usable > best.?.chunks) best = .{ .idx = i, .id = e.id, .chunks = usable };
        }
        return best;
    }

    const ChunkDonor = struct { idx: usize, id: u64, chunks: u32 };

    /// Hard-link the donor's leading landed chunk files into `e<id>/`; returns how many. Stops
    /// at the first chunk not landed and never touches the donor's queue (`Writer.fence` would
    /// discard it). A link failure unwinds and the caller writes every chunk itself.
    fn linkInheritedChunks(self: *DiskTier, d: ChunkDonor, id: u64, chunk_sizes: *std.ArrayList(u64)) !u32 {
        var root_dir = try std.Io.Dir.openDirAbsolute(self.io, self.root, .{});
        defer root_dir.close(self.io);
        const donor_cb = self.entries.items[d.idx].chunk_bytes;
        var linked: u32 = 0;
        errdefer self.unlinkChunkRange(root_dir, id, 0, linked);
        var i: u32 = 0;
        while (i < d.chunks) : (i += 1) {
            const old_abs = try std.fmt.allocPrint(self.allocator, "{s}/e{d}/c{d:0>6}.safetensors", .{ self.root, d.id, i });
            defer self.allocator.free(old_abs);
            if (!self.chunkLanded(old_abs, donor_cb[i])) break;
            const old_sub = try std.fmt.allocPrint(self.allocator, "e{d}/c{d:0>6}.safetensors", .{ d.id, i });
            defer self.allocator.free(old_sub);
            const new_sub = try std.fmt.allocPrint(self.allocator, "e{d}/c{d:0>6}.safetensors", .{ id, i });
            defer self.allocator.free(new_sub);
            std.Io.Dir.hardLink(root_dir, old_sub, root_dir, new_sub, self.io, .{}) catch |err| {
                log.warn("  [disk-cache] chunk share: link e{d}/c{d} -> e{d} failed: {s} — writing the chunks instead\n", .{ d.id, i, id, @errorName(err) });
                return error.ChunkShareLinkFailed;
            };
            linked += 1;
            try chunk_sizes.append(self.allocator, donor_cb[i]);
        }
        if (linked == 0) return 0;
        var mb: f64 = 0;
        for (donor_cb[0..linked]) |b| mb += @as(f64, @floatFromInt(b));
        mb /= 1024.0 * 1024.0;
        log.info("  [disk-cache] chunk share: e{d} inherits {d} chunks ({d:.1} MB) from e{d} by hard link\n", .{ id, linked, mb, d.id });
        return linked;
    }

    /// Best-effort hard link of the donor's landed SSM checkpoints at positions in (0, `bound`] into
    /// `e<id>/`, appending each position and the donor's recorded size to the out lists. A checkpoint
    /// at `p` depends only on `tokens[0..p)`, so any one at or below the common prefix is valid here.
    fn linkInheritedSsm(self: *DiskTier, d: ChunkDonor, id: u64, bound: u32, pos_out: *std.ArrayList(u32), bytes_out: *std.ArrayList(u64)) void {
        if (bound == 0) return;
        var root_dir = std.Io.Dir.openDirAbsolute(self.io, self.root, .{}) catch return;
        defer root_dir.close(self.io);
        const de = &self.entries.items[d.idx];
        var ob: [64]u8 = undefined;
        var nb: [64]u8 = undefined;
        for (de.ssm_positions, de.ssm_bytes) |p, sz| {
            if (p == 0 or p > bound) continue;
            const old_abs = self.ssmPath(d.id, p) orelse continue;
            defer self.allocator.free(old_abs);
            if (!self.chunkLanded(old_abs, sz)) continue; // still staged in the writer: skip it
            const old_sub = std.fmt.bufPrint(&ob, "e{d}/s{d:0>7}.safetensors", .{ d.id, p }) catch continue;
            const new_sub = std.fmt.bufPrint(&nb, "e{d}/s{d:0>7}.safetensors", .{ id, p }) catch continue;
            std.Io.Dir.hardLink(root_dir, old_sub, root_dir, new_sub, self.io, .{}) catch |err| {
                log.warn("  [disk-cache] ssm share: link e{d}/s{d} -> e{d} failed: {s}\n", .{ d.id, p, id, @errorName(err) });
                continue;
            };
            pos_out.append(self.allocator, p) catch {
                self.deleteSsmFile(id, p);
                break;
            };
            bytes_out.append(self.allocator, sz) catch {
                _ = pos_out.pop();
                self.deleteSsmFile(id, p);
                break;
            };
        }
        if (pos_out.items.len > 0)
            log.info("  [disk-cache] ssm share: e{d} inherits {d} checkpoints (<= {d}) from e{d} by hard link\n", .{ id, pos_out.items.len, bound, d.id });
    }

    fn linkInheritedQsa(self: *DiskTier, d: ChunkDonor, id: u64) bool {
        const donor = &self.entries.items[d.idx];
        if (donor.qsa_history_bytes == 0 or donor.qsa_history_rows == 0) return false;
        const old_abs = std.fmt.allocPrint(self.allocator, "{s}/e{d}/qsa.safetensors", .{ self.root, d.id }) catch return false;
        defer self.allocator.free(old_abs);
        if (!self.chunkLanded(old_abs, donor.qsa_history_bytes)) return false;
        var root_dir = std.Io.Dir.openDirAbsolute(self.io, self.root, .{}) catch return false;
        defer root_dir.close(self.io);
        const old_sub = std.fmt.allocPrint(self.allocator, "e{d}/qsa.safetensors", .{d.id}) catch return false;
        defer self.allocator.free(old_sub);
        const new_sub = std.fmt.allocPrint(self.allocator, "e{d}/qsa.safetensors", .{id}) catch return false;
        defer self.allocator.free(new_sub);
        std.Io.Dir.hardLink(root_dir, old_sub, root_dir, new_sub, self.io, .{}) catch |err| {
            log.warn("  [disk-cache] chunk share: link e{d}/qsa -> e{d} failed: {s} — writing the history instead\n", .{ d.id, id, @errorName(err) });
            return false;
        };
        log.info("  [disk-cache] chunk share: e{d} inherits qsa history from e{d} by hard link\n", .{ id, d.id });
        return true;
    }

    /// Has a chunk file landed: final name, recorded size, and no write to it queued or in flight?
    fn chunkLanded(self: *DiskTier, abs_path: []const u8, want_size: u64) bool {
        const st = statFile(self.io, abs_path) orelse return false;
        if (st.size != want_size) return false;
        if (self.writer) |w| {
            if (w.isPending(abs_path)) return false;
        }
        return true;
    }

    fn unlinkChunkRange(self: *DiskTier, root_dir: std.Io.Dir, id: u64, from: u32, to: u32) void {
        var i: u32 = from;
        while (i < to) : (i += 1) {
            const sub = std.fmt.allocPrint(self.allocator, "e{d}/c{d:0>6}.safetensors", .{ id, i }) catch continue;
            defer self.allocator.free(sub);
            root_dir.deleteFile(self.io, sub) catch {};
        }
    }

    fn deleteEntryDir(self: *DiskTier, id: u64) void {
        if (self.moduleIndex(id)) |idx| {
            self.retireModuleEntry(&self.entries.items[idx], .cancelled, "module directory removed");
            _ = self.cleanupModuleAt(idx);
            return;
        }
        // Epoch fence, the one removal site: staged bytes for this directory are discarded.
        const dir_abs = std.fmt.allocPrint(self.allocator, "{s}/e{d}/", .{ self.root, id }) catch null;
        defer if (dir_abs) |da| self.allocator.free(da);
        if (self.writer) |w| w.fence(dir_abs);
        const rel = std.fmt.allocPrint(self.allocator, "e{d}", .{id}) catch return;
        defer self.allocator.free(rel);
        var root_dir = std.Io.Dir.openDirAbsolute(self.io, self.root, .{ .iterate = true }) catch return;
        defer root_dir.close(self.io);
        root_dir.deleteTree(self.io, rel) catch {};
    }

    fn gcToBudget(self: *DiskTier) void {
        if (self.max_bytes == 0) return;
        while (self.total_bytes > self.max_bytes) {
            const lru_idx = self.diskLruCandidate() orelse return;
            if (self.entries.items.len == 1 and self.entries.items[lru_idx].kind == .kv) return;
            const mb = @as(f64, @floatFromInt(self.entries.items[lru_idx].bytes)) / (1024.0 * 1024.0);
            log.info("  [disk-cache] evicted LRU entry (byte budget; {d:.1} MB)\n", .{mb});
            self.removeAt(lru_idx);
        }
    }

    fn writeMeta(self: *DiskTier, e: IndexEntry) !void {
        if (e.kind != .kv) return error.DiskCacheWrongKind;
        var buf = std.ArrayList(u8).empty;
        defer buf.deinit(self.allocator);
        try self.renderMeta(&buf, e);

        const final_path = try std.fmt.allocPrint(self.allocator, "{s}/e{d}/meta.json", .{ self.root, e.id });
        // One owner per branch: the staged branch's cleanup is an `errdefer` scoped to it (a
        // `defer` does not cancel an enclosing `errdefer`, and that was a double free on ENOSPC).
        if (self.writer) |w| {
            // The index rides the same FIFO queue as the chunks, so it is the last file to land.
            errdefer self.allocator.free(final_path);
            const bytes = try self.blob_allocator.dupe(u8, buf.items);
            w.submit(final_path, bytes);
            return;
        }
        defer self.allocator.free(final_path);
        const tmp_path = try std.fmt.allocPrint(self.allocator, "{s}/e{d}/meta.json.tmp", .{ self.root, e.id });
        defer self.allocator.free(tmp_path);
        {
            const f = try std.Io.Dir.createFileAbsolute(self.io, tmp_path, .{});
            defer f.close(self.io);
            var wb: [1024]u8 = undefined;
            var fw = f.writer(self.io, &wb);
            try fw.interface.writeAll(buf.items);
            try fw.interface.flush();
        }
        try std.Io.Dir.renameAbsolute(tmp_path, final_path, self.io);
    }

    /// The lowest manifest version that describes this entry. The version is a compatibility
    /// claim: an older reader accepts only 2..4, so stamping v6 unconditionally made a binary
    /// downgrade discard the whole tier. v6 = inherited chunks, v5 = the MTP head's QSA half.
    fn metaVersionFor(e: IndexEntry) u8 {
        if (e.kind == .module) return 10;
        // v12 = a cache variant's rows: an older reader would serve them to any request.
        if (e.quant.variant != 0) return 12;
        // v11 = ring layers missing from the chunks before `ring.from`: an older reader would restore them short.
        if (e.ring != null) return 11;
        // v9 = media-keyed identity: an older reader must NOT load these into
        // token-only matching (it would restore past a placeholder under a
        // possibly different image), so a media entry claims a version the old
        // reader gate rejects.
        if (e.media.len > 0) return 9;
        if (e.qsa_history_rows > 0 or e.qsa_history_bytes > 0) return 8;
        if (e.inherited_chunks > 0) return 6;
        if (e.spec_mtp) |m| if (m.head) |h| return if (h.mark_count > 0) 8 else 5;
        return 4;
    }

    /// The meta.json body; one renderer for the synchronous and the staged path.
    fn renderMeta(self: *DiskTier, out: *std.ArrayList(u8), e: IndexEntry) !void {
        if (e.kind == .module) return out.appendSlice(self.allocator, e.module.?.meta);
        const a = self.allocator;
        try out.print(
            a,
            "{{\"v\":{d},\"kv_len\":{d},\"tokens\":{d},\"has_tools\":{},\"scheme\":\"{s}\",\"bits\":{d},\"group_size\":{d},\"chunk_tokens\":{d},\"inherited_chunks\":{d},\"bytes\":{d},\"chunk_bytes\":[",
            .{
                metaVersionFor(e),
                e.kv_len,
                e.tokens.len,
                e.has_tools,
                @tagName(e.quant.scheme),
                e.quant.bits,
                e.quant.group_size,
                self.chunk_tokens,
                e.inherited_chunks,
                e.bytes,
            },
        );
        for (e.chunk_bytes, 0..) |cb, i| {
            if (i > 0) try out.appendSlice(a, ",");
            try out.print(a, "{d}", .{cb});
        }
        // v3: SSM checkpoints as [{pos,bytes},...] (sorted ascending).
        try out.appendSlice(a, "],\"ssm\":[");
        for (e.ssm_positions, e.ssm_bytes, 0..) |pos, sz, i| {
            if (i > 0) try out.appendSlice(a, ",");
            try out.print(a, "{{\"pos\":{d},\"bytes\":{d}}}", .{ pos, sz });
        }
        try out.appendSlice(a, "]");
        // Signed decimal, as media keys below: the reader yields a signed integer.
        if (e.quant.variant != 0) try out.print(a, ",\"variant\":{d}", .{@as(i64, @bitCast(e.quant.variant))});
        if (e.qsa_history_rows > 0 or e.qsa_history_bytes > 0) {
            try out.print(a, ",\"qsa_history\":{{\"bytes\":{d},\"rows\":{d},\"inherited\":{}}}", .{
                e.qsa_history_bytes,
                e.qsa_history_rows,
                e.inherited_qsa,
            });
        }
        // v4: spec snapshots (dflash context / MTP history); a size mismatch drops only the spec.
        if (e.spec_bytes > 0 and (e.spec_dflash != null or e.spec_mtp != null)) {
            try out.print(a, ",\"spec\":{{\"bytes\":{d}", .{e.spec_bytes});
            if (e.spec_dflash) |sm| try writeSpecMetaJson(a, out, "dflash", sm);
            if (e.spec_mtp) |sm| try writeSpecMetaJson(a, out, "mtp", sm);
            try out.appendSlice(a, "}");
        }
        // v9: media spans as [[start,key],...] — the entry's media identity.
        if (e.media.len > 0) {
            try out.appendSlice(a, ",\"media\":[");
            for (e.media, 0..) |sp, i| {
                if (i > 0) try out.appendSlice(a, ",");
                // Signed decimal: the JSON reader yields a SIGNED integer, and a
                // pixel hash is a full u64 (high bit set about half the time). An
                // unsigned print makes those metas unparseable — the entry would
                // be dropped at scan. `loadEntry` bit-casts it back, so the u64
                // bits round-trip exactly.
                try out.print(a, "[{d},{d}]", .{ sp.start, @as(i64, @bitCast(sp.key)) });
            }
            try out.appendSlice(a, "]");
        }
        // v11: the ring layers and the first chunk holding them.
        if (e.ring) |r| {
            try out.print(a, ",\"ring\":{{\"from\":{d},\"keep\":{d},\"window\":{d},\"layers\":[", .{ r.from, r.keep, r.window });
            var it = r.layers.iterator(.{});
            var first = true;
            while (it.next()) |li| : (first = false) try out.print(a, "{s}{d}", .{ if (first) "" else ",", li });
            try out.appendSlice(a, "]}");
        }
        try out.appendSlice(a, "}");
    }

    fn scan(self: *DiskTier) !void {
        var root_dir = std.Io.Dir.openDirAbsolute(self.io, self.root, .{ .iterate = true }) catch return;
        defer root_dir.close(self.io);

        // Collected (entry, mtime) pairs; sorted by mtime → LRU order.
        const Pending = struct { e: IndexEntry, mtime: i128 };
        var pending = std.ArrayList(Pending).empty;
        defer pending.deinit(self.allocator);

        var it = root_dir.iterate();
        while (it.next(self.io) catch null) |dent| {
            if (dent.kind != .directory) continue;
            if (dent.name.len < 2 or dent.name[0] != 'e') continue;
            const id = std.fmt.parseInt(u64, dent.name[1..], 10) catch continue;
            // Never reuse an id that has ever existed on disk — even a
            // dropped leftover's delete could fail and leave a dirty dir.
            if (id >= self.next_id) self.next_id = id +| 1;
            if (self.loadEntry(id)) |loaded| {
                pending.append(self.allocator, .{ .e = loaded.e, .mtime = loaded.mtime }) catch {
                    var le = loaded.e;
                    self.freeIndexEntryOwned(&le);
                    continue;
                };
            } else {
                // Crash leftover / corrupt — remove it.
                log.info("  [disk-cache] dropping incomplete entry e{d}\n", .{id});
                self.deleteEntryDir(id);
            }
        }

        std.mem.sort(Pending, pending.items, {}, struct {
            fn lessThan(_: void, a: Pending, b: Pending) bool {
                return a.mtime < b.mtime;
            }
        }.lessThan);

        // Shared chunk files are counted once.
        var seen = std.AutoHashMap(u64, void).init(self.allocator);
        defer seen.deinit();
        for (pending.items) |*p| {
            p.e.last_used = self.bump();
            self.billChunksOnce(&p.e, &seen);
            self.entries.append(self.allocator, p.e) catch {
                self.freeIndexEntryOwned(&p.e);
                continue;
            };
            self.total_bytes += p.e.bytes;
        }
        if (self.entries.items.len > 0) {
            log.info("  [disk-cache] scanned {d} persisted entries ({d:.1} MB) at {s}\n", .{
                self.entries.items.len,
                @as(f64, @floatFromInt(self.total_bytes)) / (1024.0 * 1024.0),
                self.root,
            });
        }
    }

    /// Re-bill a scanned entry's chunk files against the inodes already counted this scan: the
    /// first entry to see an inode pays for it.
    fn billChunksOnce(self: *DiskTier, e: *IndexEntry, seen: *std.AutoHashMap(u64, void)) void {
        if (e.kind == .module) {
            e.bytes = e.module.?.manifest.bytes;
            return;
        }
        var billed: u64 = @as(u64, e.tokens.len) * 4 + e.spec_bytes;
        for (e.ssm_positions, e.ssm_bytes) |pos, b| billed += self.billedOnce(self.ssmPath(e.id, pos), b, seen);
        if (e.qsa_history_bytes > 0) {
            const qp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/qsa.safetensors", .{ self.root, e.id }) catch null;
            billed += self.billedOnce(qp, if (e.inherited_qsa) 0 else e.qsa_history_bytes, seen);
        }
        for (e.chunk_bytes, 0..) |cb, i| {
            const cp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/c{d:0>6}.safetensors", .{ self.root, e.id, i }) catch null;
            billed += self.billedOnce(cp, cb, seen);
        }
        e.bytes = billed;
    }

    fn loadModuleEntry(self: *DiskTier, id: u64, meta: []const u8, mtime: i128) !LoadedEntry {
        const context = self.module_context orelse return error.BadModuleHeader;
        const header_path = try std.fmt.allocPrint(self.allocator, "{s}/e{d}/module.header", .{ self.root, id });
        defer self.allocator.free(header_path);
        const header = readFileAlloc(self.allocator, self.io, header_path, module_record.MAX_HEADER_BYTES) orelse return error.BadModuleHeader;
        defer self.allocator.free(header);
        var record = try module_record.Record.parse(self.allocator, meta, header);
        errdefer record.deinit();
        const m = record.manifest;
        if (!std.mem.eql(u8, context.identity, m.identity)) return error.BadModuleHeader;
        if (!context.validate(context.user, header, &m)) return error.BadModuleHeader;
        const quant = try moduleQuant(m);
        record.directory = try std.fmt.allocPrint(record.arena.allocator(), "{s}/e{d}/", .{ self.root, id });
        const path = try std.fmt.allocPrint(self.allocator, "{s}tokens.bin", .{record.directory});
        defer self.allocator.free(path);
        if (fileSize(self.io, path) != m.token_bytes) return error.BadModuleTokens;
        const raw = readFileAlloc(self.allocator, self.io, path, @intCast(m.token_bytes)) orelse return error.BadModuleTokens;
        defer self.allocator.free(raw);
        if (raw.len != m.token_bytes) return error.BadModuleTokens;
        const tokens = try self.allocator.alloc(u32, m.n);
        errdefer self.allocator.free(tokens);
        for (tokens, 0..) |*t, i| t.* = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
        const media = try self.allocator.alloc(MediaSpan, m.media.len);
        errdefer self.allocator.free(media);
        for (m.media, media) |sp, *out| out.* = .{ .start = sp.start, .key = @bitCast(sp.key) };
        const e: IndexEntry = .{
            .kind = .module, .module = record, .id = id, .tokens = tokens, .kv_len = m.n,
            .has_tools = m.has_tools, .quant = quant, .bytes = m.bytes, .media = media,
            .chunk_bytes = &.{}, .ssm_positions = &.{}, .ssm_bytes = &.{}, .last_used = 0,
        };
        try self.validateModuleFiles(&e);
        return .{ .e = e, .mtime = mtime };
    }

    fn moduleQuant(m: module_record.Envelope) !kv_quant.KVQuantConfig {
        const scheme = std.meta.stringToEnum(kv_quant.Scheme, m.scheme) orelse return error.BadModuleHeader;
        return switch (scheme) {
            .off => blk: {
                const dense = kv_quant.KVQuantConfig.dense;
                if (m.bits != dense.bits or m.group_size != dense.group_size) return error.BadModuleHeader;
                break :blk dense;
            },
            .affine => blk: {
                if ((m.bits != 4 and m.bits != 8) or m.group_size == 0) return error.BadModuleHeader;
                var quant = kv_quant.KVQuantConfig.affine(m.bits);
                quant.group_size = m.group_size;
                break :blk quant;
            },
            .sym_i8 => blk: {
                if (m.bits != 8 or m.group_size != kv_quant.sym_i8_group_size) return error.BadModuleHeader;
                break :blk kv_quant.KVQuantConfig.symI8();
            },
        };
    }

    fn loadEntry(self: *DiskTier, id: u64) ?LoadedEntry {
        const meta_path = std.fmt.allocPrint(self.allocator, "{s}/e{d}/meta.json", .{ self.root, id }) catch return null;
        defer self.allocator.free(meta_path);

        const stat = statFile(self.io, meta_path) orelse return null;
        const content = readFileAlloc(self.allocator, self.io, meta_path, 64 * 1024) orelse return null;
        defer self.allocator.free(content);

        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, content, .{}) catch return null;
        defer parsed.deinit();
        if (parsed.value != .object) return null;
        const obj = parsed.value.object;

        const version = jsonU64(obj, "v") orelse return null;
        if (version == 10) return self.loadModuleEntry(id, content, stat.mtime.nanoseconds) catch null;
        if (obj.contains("kind")) return null;
        // v2 = pure-attention (no ssm field); v3 adds SSM checkpoints; v4
        // adds optional spec snapshots; v5 the qwen4_exp MTP head's QSA half; v6 inherited
        // chunks. All restore; a lower-version entry just carries none of the newer state.
        // v9 adds media spans (meta "media"). A v9 entry read by an older binary
        // fails that binary's gate and is dropped — the honest outcome for
        // media-keyed rows, never a token-only restore past a placeholder.
        if (version < 2 or version > 12) return null;
        const ring: ?RingMeta = if (version == 11 or obj.contains("ring")) (parseRingMeta(obj) orelse return null) else null;
        // v6: the leading `inherited_chunks` chunk files are hard links into a donor's.
        const inherited_rec: u64 = jsonU64(obj, "inherited_chunks") orelse 0;
        var kv_len = jsonU64(obj, "kv_len") orelse return null;
        const n_tokens = jsonU64(obj, "tokens") orelse return null;
        const chunk_tokens = jsonU64(obj, "chunk_tokens") orelse return null;
        const has_tools_v = obj.get("has_tools") orelse return null;
        if (has_tools_v != .bool) return null;
        const chunk_bytes_v = obj.get("chunk_bytes") orelse return null;
        if (chunk_bytes_v != .array) return null;

        // Chunk geometry must match this tier's configuration — a stale root
        // written under a different chunk size can't be extended coherently.
        if (chunk_tokens != self.chunk_tokens) return null;
        if (kv_len == 0 or kv_len > n_tokens) return null;

        var quant = manifestQuant(obj) orelse return null;
        if (version == 12) quant.variant = @bitCast(jsonInt(i64, obj, "variant") orelse return null);

        const n_chunks: u64 = (kv_len + chunk_tokens - 1) / chunk_tokens;
        if (chunk_bytes_v.array.items.len != n_chunks) return null;

        // Validate each chunk file's size against the recorded one. A kill -9
        // mid-flush truncates the chunk being (re)written while meta still
        // describes the previous valid state — restoring it would poison the
        // cache (live: MLX "invalid data offsets exceeding the size of the
        // file"). Clamp to the last contiguous valid chunk and salvage the
        // prefix.
        var valid_chunks: u64 = 0;
        while (valid_chunks < n_chunks) : (valid_chunks += 1) {
            const want_v = chunk_bytes_v.array.items[@intCast(valid_chunks)];
            if (want_v != .integer or want_v.integer < 0) break;
            const cp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/c{d:0>6}.safetensors", .{ self.root, id, valid_chunks }) catch return null;
            defer self.allocator.free(cp);
            const have = fileSize(self.io, cp) orelse break;
            if (have != @as(u64, @intCast(want_v.integer))) break;
        }
        if (valid_chunks < n_chunks) {
            const salvaged = valid_chunks * chunk_tokens;
            log.info("  [disk-cache] e{d}: chunk {d} invalid — salvaging {d}/{d} tokens\n", .{ id, valid_chunks, salvaged, kv_len });
            kv_len = salvaged;
            if (kv_len < MIN_PERSIST_TOKENS) return null;
        }

        const chunk_bytes = self.allocator.alloc(u64, @intCast(valid_chunks)) catch return null;
        for (chunk_bytes, 0..) |*cb, i| cb.* = @intCast(chunk_bytes_v.array.items[i].integer);

        // Token record.
        const tokens_path = std.fmt.allocPrint(self.allocator, "{s}/e{d}/tokens.bin", .{ self.root, id }) catch {
            self.allocator.free(chunk_bytes);
            return null;
        };
        defer self.allocator.free(tokens_path);
        const raw = readFileAlloc(self.allocator, self.io, tokens_path, 64 * 1024 * 1024) orelse {
            self.allocator.free(chunk_bytes);
            return null;
        };
        defer self.allocator.free(raw);
        if (raw.len != n_tokens * 4) {
            self.allocator.free(chunk_bytes);
            return null;
        }
        const tokens = self.allocator.alloc(u32, n_tokens) catch {
            self.allocator.free(chunk_bytes);
            return null;
        };
        for (tokens, 0..) |*t, i| {
            t.* = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
        }

        const inherited: u32 = @intCast(@min(inherited_rec, chunk_bytes.len));
        var total: u64 = @as(u64, tokens.len) * 4;
        for (chunk_bytes[inherited..]) |cb| total += cb;

        // v3 SSM checkpoints (v2 entries have no "ssm" field → pure-attention,
        // stays empty). Each file's size is validated against the recorded one
        // — the same kill -9 salvage as chunks: a position whose file mismatches
        // (or now sits beyond a salvaged-down kv_len) is dropped individually.
        var ssm_positions: []u32 = &[_]u32{};
        var ssm_bytes: []u64 = &[_]u64{};
        var had_ssm_listed = false;
        if (obj.get("ssm")) |ssm_v| {
            if (ssm_v == .array) {
                had_ssm_listed = ssm_v.array.items.len > 0;
                var pos_list = std.ArrayList(u32).empty;
                defer pos_list.deinit(self.allocator);
                var byte_list = std.ArrayList(u64).empty;
                defer byte_list.deinit(self.allocator);
                for (ssm_v.array.items) |it_v| {
                    if (it_v != .object) continue;
                    const o = it_v.object;
                    const pos = jsonU64(o, "pos") orelse continue;
                    const szrec = jsonU64(o, "bytes") orelse continue;
                    if (pos == 0 or pos > kv_len) continue; // beyond the salvaged KV → unusable
                    const sp = self.ssmPath(id, pos) orelse continue;
                    defer self.allocator.free(sp);
                    const have = fileSize(self.io, sp) orelse continue;
                    if (have != szrec) continue; // truncated mid-flush — drop this position
                    pos_list.append(self.allocator, @intCast(pos)) catch continue;
                    byte_list.append(self.allocator, szrec) catch {
                        _ = pos_list.pop();
                        continue;
                    };
                }
                if (pos_list.items.len > 0) {
                    // meta lists positions ascending, but re-sort defensively so
                    // highestSsmPosAtOrBelow / retention can trust the order.
                    const Pair = struct { pos: u32, bytes: u64 };
                    const pairs = self.allocator.alloc(Pair, pos_list.items.len) catch {
                        self.allocator.free(tokens);
                        self.allocator.free(chunk_bytes);
                        return null;
                    };
                    defer self.allocator.free(pairs);
                    for (pairs, 0..) |*pr, i| pr.* = .{ .pos = pos_list.items[i], .bytes = byte_list.items[i] };
                    std.mem.sort(Pair, pairs, {}, struct {
                        fn lt(_: void, a: Pair, b: Pair) bool {
                            return a.pos < b.pos;
                        }
                    }.lt);
                    const sp_arr = self.allocator.alloc(u32, pairs.len) catch {
                        self.allocator.free(tokens);
                        self.allocator.free(chunk_bytes);
                        return null;
                    };
                    const sb_arr = self.allocator.alloc(u64, pairs.len) catch {
                        self.allocator.free(sp_arr);
                        self.allocator.free(tokens);
                        self.allocator.free(chunk_bytes);
                        return null;
                    };
                    for (pairs, 0..) |pr, i| {
                        sp_arr[i] = pr.pos;
                        sb_arr[i] = pr.bytes;
                        total += pr.bytes;
                    }
                    ssm_positions = sp_arr;
                    ssm_bytes = sb_arr;
                }
            }
        }
        // A hybrid entry (SSM listed in meta) whose checkpoints ALL failed
        // validation is unusable — KV without any SSM state can't restore a
        // recurrent arch (the RAM path resets to cold in that case too). Drop
        // it wholesale.
        if (had_ssm_listed and ssm_positions.len == 0) {
            log.info("  [disk-cache] e{d}: all SSM checkpoints invalid — dropping hybrid entry\n", .{id});
            self.allocator.free(tokens);
            self.allocator.free(chunk_bytes);
            return null;
        }

        var qsa_history_bytes: u64 = 0;
        var qsa_history_rows: u32 = 0;
        var inherited_qsa = false;
        if (obj.get("qsa_history")) |qh_v| qh_blk: {
            if (qh_v != .object) break :qh_blk;
            const qo = qh_v.object;
            const rec_bytes = jsonU64(qo, "bytes") orelse break :qh_blk;
            const rec_rows = jsonInt(u32, qo, "rows") orelse break :qh_blk;
            const inh_v = qo.get("inherited");
            inherited_qsa = inh_v != null and inh_v.? == .bool and inh_v.?.bool;
            const qp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/qsa.safetensors", .{ self.root, id }) catch break :qh_blk;
            defer self.allocator.free(qp);
            const have = fileSize(self.io, qp) orelse break :qh_blk;
            if (have != rec_bytes) {
                log.info("  [disk-cache] e{d}: qsa history size mismatch — dropping the history\n", .{id});
                break :qh_blk;
            }
            qsa_history_bytes = rec_bytes;
            qsa_history_rows = rec_rows;
            if (!inherited_qsa) total += rec_bytes;
        }

        // v4 spec snapshots: validated by recorded file size (kill -9
        // salvage), but a bad spec drops only the SPEC — a restore then
        // starts blind, which is today's v2/v3 behavior anyway.
        var spec_bytes: u64 = 0;
        var spec_dflash: ?SpecMeta = null;
        var spec_mtp: ?SpecMeta = null;
        if (obj.get("spec")) |spec_v| parse_spec: {
            if (spec_v != .object) break :parse_spec;
            const so = spec_v.object;
            const rec_bytes = jsonU64(so, "bytes") orelse break :parse_spec;
            const sp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/spec.safetensors", .{ self.root, id }) catch break :parse_spec;
            defer self.allocator.free(sp);
            const have = fileSize(self.io, sp) orelse break :parse_spec;
            if (have != rec_bytes) {
                log.info("  [disk-cache] e{d}: spec sidecar size mismatch — dropping the spec\n", .{id});
                break :parse_spec;
            }
            spec_dflash = parseSpecMeta(so, "dflash");
            spec_mtp = parseSpecMeta(so, "mtp");
            if (spec_dflash == null and spec_mtp == null) break :parse_spec;
            spec_bytes = rec_bytes;
            total += rec_bytes;
        }
        // v9: media spans [[start,key],...] — the key is the u64 pixel hash
        // printed as its SIGNED decimal (bit-exact round-trip past 2^63). An
        // unreadable, empty, out-of-order, or version-inconsistent list drops
        // the WHOLE entry: loading a media record as text-only would let
        // token-prefix matching restore rows past a placeholder under a
        // possibly different image — a wrong restore, the one failure mode
        // worse than slow. Spans at/above kv_len stay loaded: the token record
        // reaches them in the supersede gate even while an incremental flush
        // has not persisted their rows yet.
        var media: []MediaSpan = &[_]MediaSpan{};
        var media_ok = false;
        media_parse: {
            const mv = obj.get("media") orelse break :media_parse;
            if (mv != .array or mv.array.items.len == 0) break :media_parse;
            if (version < 9) break :media_parse; // a media list on a pre-v9 stamp is a lie
            var list = std.ArrayList(MediaSpan).empty;
            defer list.deinit(self.allocator);
            for (mv.array.items) |sp_v| {
                if (sp_v != .array or sp_v.array.items.len != 2 or
                    sp_v.array.items[0] != .integer or sp_v.array.items[1] != .integer) break :media_parse;
                const st = std.math.cast(u32, sp_v.array.items[0].integer) orelse break :media_parse;
                if (@as(u64, st) >= n_tokens) break :media_parse; // span past the token record
                if (list.items.len > 0 and st <= list.items[list.items.len - 1].start) break :media_parse;
                list.append(self.allocator, .{ .start = st, .key = @bitCast(sp_v.array.items[1].integer) }) catch break :media_parse;
            }
            media = self.allocator.dupe(MediaSpan, list.items) catch break :media_parse;
            media_ok = true;
        }
        if ((obj.contains("media") or version == 9) and !media_ok) {
            log.info("  [disk-cache] e{d}: media record unreadable — dropping the entry (never restore text-only past an item)\n", .{id});
            self.allocator.free(tokens);
            self.allocator.free(chunk_bytes);
            self.allocator.free(ssm_positions);
            self.allocator.free(ssm_bytes);
            return null;
        }

        return .{
            .e = .{
                .id = id,
                .tokens = tokens,
                .kv_len = @intCast(kv_len),
                .has_tools = has_tools_v.bool,
                .quant = quant,
                .bytes = total,
                .inherited_chunks = inherited,
                .chunk_bytes = chunk_bytes,
                .ssm_positions = ssm_positions,
                .ssm_bytes = ssm_bytes,
                .spec_bytes = spec_bytes,
                .spec_dflash = spec_dflash,
                .spec_mtp = spec_mtp,
                .qsa_history_bytes = qsa_history_bytes,
                .qsa_history_rows = qsa_history_rows,
                .inherited_qsa = inherited_qsa,
                .media = media,
                .ring = ring,
                .last_used = 0,
            },
            .mtime = stat.mtime.nanoseconds,
        };
    }
};

// ── Model fingerprint ──

/// Identity of the weights the persisted KV was computed against: absolute
/// model dir + config.json size/mtime. A re-downloaded or re-quantized
/// checkpoint rewrites config.json, which rolls the fingerprint and orphans
/// the stale KV (GC'd by the disk budget eventually; different fingerprint
/// dirs never mix). 16 hex chars of XxHash64.
/// Root-wide LRU sweep across sibling model fingerprints (never `keep_root`, which the tier's
/// own `scan` owns, nor a root a server holds), oldest first until they fit `sibling_budget`, plus
/// index-less strays that are old enough to be crash leftovers. Best effort.
pub fn sweepBase(
    allocator: std.mem.Allocator,
    io: std.Io,
    base_dir: []const u8,
    keep_root: []const u8,
    sibling_budget: u64,
) void {
    var base = std.Io.Dir.openDirAbsolute(io, base_dir, .{ .iterate = true }) catch return;
    defer base.close(io);

    const Victim = struct { path: []u8, bytes: u64, mtime: i128 };
    var victims = std.ArrayList(Victim).empty;
    defer {
        for (victims.items) |v| allocator.free(v.path);
        victims.deinit(allocator);
    }
    var total: u64 = 0;
    var strays: usize = 0;

    var fps = base.iterate();
    while (fps.next(io) catch null) |fp| {
        if (fp.kind != .directory) continue;
        const fp_abs = std.fmt.allocPrint(allocator, "{s}/{s}", .{ base_dir, fp.name }) catch continue;
        defer allocator.free(fp_abs);
        if (std.mem.eql(u8, fp_abs, keep_root)) continue; // the live tier owns its own
        // Another loaded model's (or server's) live root: its owner keeps it to its own budget.
        const lock = DiskTier.lockRoot(allocator, io, base_dir, fp.name) catch continue;
        lock.close(io);

        var fpd = std.Io.Dir.openDirAbsolute(io, fp_abs, .{ .iterate = true }) catch continue;
        defer fpd.close(io);
        var es = fpd.iterate();
        while (es.next(io) catch null) |dent| {
            if (dent.kind != .directory) continue;
            if (dent.name.len < 2 or dent.name[0] != 'e') continue;
            const e_abs = std.fmt.allocPrint(allocator, "{s}/{s}", .{ fp_abs, dent.name }) catch continue;
            const meta = std.fmt.allocPrint(allocator, "{s}/meta.json", .{e_abs}) catch {
                allocator.free(e_abs);
                continue;
            };
            defer allocator.free(meta);
            const st = std.Io.Dir.cwd().statFile(io, meta, .{}) catch {
                // No index: a crash leftover, OR another server's flush in progress (meta lands
                // last). Age is the only signal.
                if (dirYoungerThan(io, e_abs, STRAY_MIN_AGE_NS)) {
                    allocator.free(e_abs);
                    continue;
                }
                deleteTreeAbsolute(io, e_abs);
                allocator.free(e_abs);
                strays += 1;
                continue;
            };
            // A `.tmp` older than the same bar is a crash leftover of the writer's tmp+rename.
            reapStaleTmp(io, e_abs);
            victims.append(allocator, .{ .path = e_abs, .bytes = 0, .mtime = st.mtime.nanoseconds }) catch {
                allocator.free(e_abs);
            };
        }
    }

    if (strays > 0) log.info("  [disk-cache] swept {d} stray entry directories under {s}\n", .{ strays, base_dir });
    std.mem.sort(Victim, victims.items, {}, struct {
        fn lt(_: void, a: Victim, b: Victim) bool {
            return a.mtime < b.mtime;
        }
    }.lt);
    // Chunk share hard-links one file into several entries: it is billed once, to the newest, the last one
    // whose removal frees it.
    var seen = Inodes.init(allocator);
    defer seen.deinit();
    var i = victims.items.len;
    while (i > 0) {
        i -= 1;
        victims.items[i].bytes = dirBytes(io, victims.items[i].path, &seen);
        total += victims.items[i].bytes;
    }
    if (total <= sibling_budget) return;
    var freed: u64 = 0;
    for (victims.items) |v| {
        if (total -| freed <= sibling_budget) break;
        deleteTreeAbsolute(io, v.path);
        freed += v.bytes;
    }
    if (freed > 0) {
        log.info("  [disk-cache] root-wide LRU freed {d} MB across other models ({d} MB held, {d} MB budget)\n", .{
            freed >> 20,
            total >> 20,
            sibling_budget >> 20,
        });
    }
}

/// How old an index-less entry directory must be before a sweep may treat it as a crash leftover.
const STRAY_MIN_AGE_NS: i128 = 10 * 60 * @as(i128, std.time.ns_per_s);

/// True when any regular file directly inside `dir_abs` was modified within `age_ns`. Unreadable = young.
fn dirYoungerThan(io: std.Io, dir_abs: []const u8, age_ns: i128) bool {
    var d = std.Io.Dir.openDirAbsolute(io, dir_abs, .{ .iterate = true }) catch return true;
    defer d.close(io);
    const now = std.Io.Timestamp.now(io, .real).nanoseconds;
    var it = d.iterate();
    while (it.next(io) catch null) |dent| {
        if (dent.kind != .file) continue;
        const st = d.statFile(io, dent.name, .{}) catch return true;
        if (now -| st.mtime.nanoseconds < age_ns) return true;
    }
    return false;
}

/// Delete `.tmp` files in `dir_abs` older than `STRAY_MIN_AGE_NS`.
fn reapStaleTmp(io: std.Io, dir_abs: []const u8) void {
    var d = std.Io.Dir.openDirAbsolute(io, dir_abs, .{ .iterate = true }) catch return;
    defer d.close(io);
    const now = std.Io.Timestamp.now(io, .real).nanoseconds;
    var it = d.iterate();
    while (it.next(io) catch null) |dent| {
        if (dent.kind != .file) continue;
        if (!std.mem.endsWith(u8, dent.name, ".tmp")) continue;
        const st = d.statFile(io, dent.name, .{}) catch continue;
        if (now -| st.mtime.nanoseconds < STRAY_MIN_AGE_NS) continue;
        d.deleteFile(io, dent.name) catch {};
    }
}

/// Total bytes of the regular files directly inside `dir_abs`.
const Inodes = std.AutoHashMap(std.Io.File.INode, void);

/// Bytes of the files directly in `dir_abs`, less those `seen` already holds.
fn dirBytes(io: std.Io, dir_abs: []const u8, seen: ?*Inodes) u64 {
    var d = std.Io.Dir.openDirAbsolute(io, dir_abs, .{ .iterate = true }) catch return 0;
    defer d.close(io);
    var total: u64 = 0;
    var it = d.iterate();
    while (it.next(io) catch null) |dent| {
        if (dent.kind != .file) continue;
        const st = d.statFile(io, dent.name, .{}) catch continue;
        if (seen) |s| if ((s.fetchPut(st.inode, {}) catch null) != null) continue;
        total += st.size;
    }
    return total;
}

fn deleteTreeAbsolute(io: std.Io, dir_abs: []const u8) void {
    const parent = std.fs.path.dirname(dir_abs) orelse return;
    const name = std.fs.path.basename(dir_abs);
    var pd = std.Io.Dir.openDirAbsolute(io, parent, .{ .iterate = true }) catch return;
    defer pd.close(io);
    pd.deleteTree(io, name) catch {};
}

/// Historical fingerprint for the default cache layout. Kept as a wrapper so
/// existing callers and existing SSD roots remain stable.
pub fn modelFingerprint(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) ![]u8 {
    return modelFingerprintWithLayout(allocator, io, model_dir, null, null);
}

/// Fingerprint a model plus an optional cache-layout namespace
/// (`ModelConfig.cacheLayoutNamespace`). A layout that changes what the stored
/// K/V mean gets a versioned marker, so an old SSD root is never restored into
/// it; null keeps the historical fingerprint.
///
/// The weight shards' (name, size, mtime) stats ride in the fingerprint too, so a hot
/// weight reload under the same path — an RL loop rewriting its checkpoint in place —
/// rolls the root instead of restoring K/V computed by the previous weights (the LoRA
/// namespace's `hashAdapter` makes the same promise for a retrained adapter).
pub fn modelFingerprintWithLayout(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    layout_namespace: ?[]const u8,
    model_overrides: ?[]const u8,
) ![]u8 {
    if (model_dir.len == 0 or !std.fs.path.isAbsolute(model_dir)) return error.BadModelDir;
    var h = std.hash.XxHash64.init(0x6b76_6361_6368_6531);
    h.update(model_dir);
    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(cfg_path);
    if (statFile(io, cfg_path)) |st| {
        h.update(std.mem.asBytes(&st.size));
        const mt: i128 = st.mtime.nanoseconds;
        h.update(std.mem.asBytes(&mt));
    }
    try hashWeightFiles(allocator, io, model_dir, &h);
    if (model.getConfigOverrides()) |raw| h.update(raw);
    // A per-model `config_overrides` re-shapes the same geometry (a rope scaling, a window), so it rolls the root:
    // keys stored under another rope mean something else. It is the document the LOAD parsed, not a fresh read of
    // the file, so an edit landing mid-load cannot file this cache under the other rope's root.
    if (model_overrides) |ov| {
        h.update("\x00mlx-serve-model-overrides\x00");
        h.update(ov);
    }
    if (layout_namespace) |layout| {
        h.update("\x00mlx-serve-kv-layout\x00");
        h.update(layout);
    }
    return std.fmt.allocPrint(allocator, "{x:0>16}", .{h.final()});
}

const PrefillMode = @import("../../../../sdk/blocks/qmm/lane_qmm.zig").PrefillMode;

/// Each lossy prefill produces distinct K/V and recurrent state.
pub fn int8PrefillNamespace(buf: []u8, base: ?[]const u8, mode: PrefillMode) !?[]const u8 {
    const tag: []const u8 = switch (mode) {
        .off => return base,
        .lane => "int8-prefill-v1",
        .w8a8 => "w8a8-v1",
        .w8a8_experts => "w8a8-experts-v1",
    };
    return try std.fmt.bufPrint(buf, "{s}{s}{s}", .{ base orelse "", if (base != null) "+" else "", tag });
}

/// Default persistence root: `~/.mlx-serve/kv-cache`.
pub fn defaultBaseDir(allocator: std.mem.Allocator) ![]u8 {
    const home = std.mem.span(env.get(.HOME) orelse return error.NoHome);
    return std.fmt.allocPrint(allocator, "{s}/.mlx-serve/kv-cache", .{home});
}

// ── Small fs helpers ──

/// Bytes of an entry's files that are never shared: tokens.bin, the SSM checkpoints and the spec sidecar.
fn nonChunkBytes(e: *const IndexEntry) u64 {
    if (e.kind == .module) return e.bytes;
    var n: u64 = @as(u64, e.tokens.len) * 4 + e.spec_bytes;
    for (e.ssm_bytes) |b| n += b;
    if (!e.inherited_qsa) n += e.qsa_history_bytes;
    return n;
}

fn clampAdd(base: u64, delta: i64) u64 {
    const v: i128 = @as(i128, base) + @as(i128, delta);
    return if (v < 0) 0 else @intCast(v);
}

/// Length of the longest common prefix of two token slices.
pub fn commonPrefixLen(a: []const u32, b: []const u32) usize {
    return token_scan.commonPrefixLen(u32, a, b);
}

pub var chunk_share_override: ?bool = null;

/// The test seam's false restores the write-everything commit (SSD-first arm only).
pub fn chunkShareEnabled() bool {
    return chunk_share_override orelse true;
}

fn statFile(io: std.Io, abs_path: []const u8) ?std.Io.File.Stat {
    if (abs_path.len == 0 or !std.fs.path.isAbsolute(abs_path)) return null;
    const f = std.Io.Dir.openFileAbsolute(io, abs_path, .{}) catch return null;
    defer f.close(io);
    return f.stat(io) catch null;
}

/// The file kinds whose bytes decide the K/V: sharded or single-file weight sets.
fn isWeightFileName(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".safetensors") or
        std.mem.endsWith(u8, name, ".gguf") or
        std.mem.endsWith(u8, name, ".npz") or
        std.mem.endsWith(u8, name, ".bin");
}

/// Fold every weight file's (name, size, mtime) in `model_dir`'s top level into `h`,
/// sorted by name so the digest does not depend on directory iteration order. A dir that
/// cannot be scanned contributes nothing — its load would fail before the cache is asked.
fn hashWeightFiles(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, h: *std.hash.XxHash64) !void {
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{ .iterate = true }) catch return;
    defer dir.close(io);
    var names = std.ArrayList([]const u8).empty;
    defer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .file or !isWeightFileName(entry.name)) continue;
        try names.append(allocator, try allocator.dupe(u8, entry.name));
    }
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);
    h.update("\x00mlx-serve-weights\x00");
    for (names.items) |name| {
        h.update(name);
        const st = dir.statFile(io, name, .{}) catch continue;
        h.update(std.mem.asBytes(&st.size));
        const mt: i128 = st.mtime.nanoseconds;
        h.update(std.mem.asBytes(&mt));
    }
}

fn fileSize(io: std.Io, abs_path: []const u8) ?u64 {
    const st = statFile(io, abs_path) orelse return null;
    return st.size;
}

fn readFileAlloc(allocator: std.mem.Allocator, io: std.Io, abs_path: []const u8, limit: usize) ?[]u8 {
    if (abs_path.len == 0 or !std.fs.path.isAbsolute(abs_path)) return null;
    const f = std.Io.Dir.openFileAbsolute(io, abs_path, .{}) catch return null;
    defer f.close(io);
    var rb: [8192]u8 = undefined;
    var rs = f.reader(io, &rb);
    return rs.interface.allocRemaining(allocator, .limited(limit)) catch null;
}

/// meta.json v11 `ring`; null when absent or malformed.
fn parseRingMeta(obj: std.json.ObjectMap) ?RingMeta {
    const v = obj.get("ring") orelse return null;
    if (v != .object) return null;
    var r: RingMeta = .{
        .from = std.math.cast(u32, jsonU64(v.object, "from") orelse return null) orelse return null,
        .keep = std.math.cast(u32, jsonU64(v.object, "keep") orelse return null) orelse return null,
        .window = std.math.cast(u32, jsonU64(v.object, "window") orelse return null) orelse return null,
    };
    const layers = v.object.get("layers") orelse return null;
    if (layers != .array or layers.array.items.len == 0 or r.keep < r.window) return null;
    for (layers.array.items) |l| {
        if (l != .integer or l.integer < 0 or l.integer >= RingMeta.Layers.bit_length) return null;
        r.layers.set(@intCast(l.integer));
    }
    return r;
}

fn jsonU64(obj: std.json.ObjectMap, key: []const u8) ?u64 {
    const v = obj.get(key) orelse return null;
    if (v != .integer) return null;
    if (v.integer < 0) return null;
    return @intCast(v.integer);
}

/// A manifest scalar narrowed to the field that will hold it. meta.json is on disk and
/// hand-editable, so a value that does not fit drops its record rather than being cast.
fn jsonInt(comptime T: type, obj: std.json.ObjectMap, key: []const u8) ?T {
    const v = obj.get(key) orelse return null;
    if (v != .integer) return null;
    return std.math.cast(T, v.integer);
}

/// Tensor key suffixes persisted per layer for each KV quantization scheme.
fn kvKinds(scheme: kv_quant.Scheme) []const []const u8 {
    return switch (scheme) {
        .off => &.{ "k", "v" },
        .sym_i8 => &.{ "k", "v", "ks", "vs" },
        .affine => &.{ "k", "v", "ks", "kb", "vs", "vb" },
    };
}

/// Strict dtype and width validation for restored `.sym_i8` tensors.
fn validateKvTensorLayout(quant: kv_quant.KVQuantConfig, ki: usize, arr: mlx.mlx_array) bool {
    if (quant.scheme != .sym_i8) return true;
    if (quant.bits != 8 or quant.group_size != kv_quant.sym_i8_group_size) return false;
    const shape = mlx.getShape(arr);
    if (shape.len != 4 or shape[3] <= 0) return false;
    const dt = mlx.mlx_array_dtype(arr);
    return switch (ki) {
        0, 1 => dt == .uint32 and @rem(kv_quant.unpackedDim(shape[3], 8), @as(c_int, @intCast(quant.group_size))) == 0,
        2, 3 => dt == .float16,
        else => false,
    };
}

fn validateSym8LayerWidths(k: mlx.mlx_array, ks: mlx.mlx_array, v: mlx.mlx_array, vs: mlx.mlx_array, group_size: u32) bool {
    const gs: c_int = @intCast(group_size);
    const k_dim = kv_quant.unpackedDim(mlx.getShape(k)[3], 8);
    const v_dim = kv_quant.unpackedDim(mlx.getShape(v)[3], 8);
    if (k_dim <= 0 or v_dim <= 0 or @rem(k_dim, gs) != 0 or @rem(v_dim, gs) != 0) return false;
    return mlx.getShape(ks)[3] == @divExact(k_dim, gs) and mlx.getShape(vs)[3] == @divExact(v_dim, gs);
}

/// The KV quant config a manifest describes, or null when it is not one this build can hold.
fn manifestQuant(obj: std.json.ObjectMap) ?kv_quant.KVQuantConfig {
    const scheme_v = obj.get("scheme") orelse return null;
    if (scheme_v != .string) return null;
    const scheme = std.meta.stringToEnum(kv_quant.Scheme, scheme_v.string) orelse return null;
    return switch (scheme) {
        .off => kv_quant.KVQuantConfig.dense,
        .affine => blk: {
            const bits = jsonInt(u8, obj, "bits") orelse return null;
            if (bits != 4 and bits != 8) return null;
            const gs = jsonInt(u32, obj, "group_size") orelse return null;
            if (gs == 0) return null;
            var q = kv_quant.KVQuantConfig.affine(bits);
            q.group_size = gs;
            break :blk q;
        },
        .sym_i8 => blk: {
            const bits = jsonInt(u8, obj, "bits") orelse return null;
            const gs = jsonInt(u32, obj, "group_size") orelse return null;
            if (bits != 8 or gs != kv_quant.sym_i8_group_size) return null;
            break :blk kv_quant.KVQuantConfig.symI8();
        },
    };
}

fn writeSpecMetaJson(a: std.mem.Allocator, w: *std.ArrayList(u8), name: []const u8, sm: SpecMeta) !void {
    try w.print(a, ",\"{s}\":{{\"base\":{d},\"step\":{d},\"layers\":{d},\"scheme\":\"{s}\",\"bits\":{d},\"group_size\":{d}", .{
        name, sm.base, sm.step, sm.layers, @tagName(sm.quant.scheme), sm.quant.bits, sm.quant.group_size,
    });
    if (sm.head) |h| {
        try w.print(a, ",\"head\":{{\"pos_base\":{d},\"ratio\":{d},\"pooled\":{s},\"rows\":{d}", .{
            h.pos_base, h.ratio, if (h.pooled) "true" else "false", h.rows,
        });
        if (h.mark_count > 0) {
            try w.appendSlice(a, ",\"marks\":[");
            for (h.marks[0..h.mark_count], 0..) |pos, i| {
                if (i > 0) try w.appendSlice(a, ",");
                try w.print(a, "{d}", .{pos});
            }
            try w.appendSlice(a, "]");
        }
        try w.appendSlice(a, "}");
    }
    if (sm.tail_width > 0) try w.print(a, ",\"tail_width\":{d}", .{sm.tail_width});
    try w.appendSlice(a, "}");
}

fn parseSpecMeta(obj: std.json.ObjectMap, key: []const u8) ?SpecMeta {
    const v = obj.get(key) orelse return null;
    if (v != .object) return null;
    const o = v.object;
    const base = jsonU64(o, "base") orelse return null;
    const step = jsonInt(u32, o, "step") orelse return null;
    const layers = jsonInt(u32, o, "layers") orelse return null;
    if (step == 0 or layers == 0) return null;
    const quant = manifestQuant(o) orelse return null;
    // v5 head half; absent on every earlier manifest.
    var head: ?SpecHeadMeta = null;
    if (o.get("head")) |hv| head_blk: {
        if (hv != .object) break :head_blk;
        const ho = hv.object;
        const pb = jsonInt(i32, ho, "pos_base") orelse break :head_blk;
        const ratio = jsonInt(i32, ho, "ratio") orelse break :head_blk;
        if (ratio == 0) break :head_blk;
        const pooled_v = ho.get("pooled") orelse break :head_blk;
        if (pooled_v != .bool) break :head_blk;
        const rows = jsonInt(i32, ho, "rows") orelse 0;
        var hm: SpecHeadMeta = .{ .pos_base = pb, .ratio = ratio, .pooled = pooled_v.bool, .rows = rows };
        // v8 leftovers; absent on every earlier manifest.
        if (ho.get("marks")) |mv| {
            if (mv == .array) {
                for (mv.array.items) |iv| {
                    if (iv != .integer or hm.mark_count == transformer_mod.QSA_HEAD_MARKS_MAX) break;
                    hm.marks[hm.mark_count] = std.math.cast(i32, iv.integer) orelse break;
                    hm.mark_count += 1;
                }
            }
        }
        head = hm;
    }
    const tail_width = jsonInt(u32, o, "tail_width") orelse 0;
    return .{ .base = base, .step = step, .layers = layers, .quant = quant, .head = head, .tail_width = tail_width };
}

// ── Tests ──

const testing = std.testing;

fn fillCache(cache: *KVCache, s: mlx.mlx_stream, n_layers: u32, tokens: u32, head_dim: u32, seed: f64, dtype: mlx.mlx_dtype) !void {
    return fillCacheSpan(cache, s, n_layers, 0, tokens, head_dim, seed, dtype, null);
}

/// A sliding ring at `layer` (`KVCache.updateSliding`).
const TestRing = struct { layer: u32, window: u32, keep: u32 };

fn fillCacheSpan(cache: *KVCache, s: mlx.mlx_stream, n_layers: u32, from: u32, to: u32, head_dim: u32, seed: f64, dtype: mlx.mlx_dtype, ring: ?TestRing) !void {
    // Drive the cache through its real update path with deterministic
    // arange-derived K/V so restored values are checkable. Dense tests use
    // float32 (every position stays exactly distinguishable); the affine test
    // uses bf16, the production dtype the quant write path expects.
    var written: u32 = from;
    while (written < to) {
        const step: u32 = @min(64, to - written);
        var li: u32 = 0;
        while (li < n_layers) : (li += 1) {
            var flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(flat);
            const count: f64 = @floatFromInt(step * head_dim);
            const base: f64 = seed + @as(f64, @floatFromInt(written * head_dim + li * 1_000_000));
            try mlx.check(mlx.mlx_arange(&flat, base, base + count, 1.0, .float32, s));
            var shaped = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(shaped);
            const shape = [_]c_int{ 1, 1, @intCast(step), @intCast(head_dim) };
            try mlx.check(mlx.mlx_reshape(&shaped, flat, &shape, 4, s));
            var k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k);
            try mlx.check(mlx.mlx_astype(&k, shaped, dtype, s));
            // V = -K so a restore-side K/V swap can't false-pass.
            var v = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v);
            try mlx.check(mlx.mlx_negative(&v, k, s));
            var view = if (ring != null and ring.?.layer == li)
                try cache.updateSliding(li, k, v, s, ring.?.window + step - 1, ring.?.window, ring.?.keep)
            else
                try cache.update(li, k, v, s, 0);
            view.deinit();
        }
        written += step;
    }
}

fn cacheValueAt(cache: *KVCache, layer: u32, pos: u32, d: u32, s: mlx.mlx_stream) !f32 {
    return cacheBufValueAt(cache, layer, pos, d, s, false);
}

fn cacheBufValueAt(cache: *KVCache, layer: u32, pos: u32, d: u32, s: mlx.mlx_stream, values: bool) !f32 {
    const entry = &cache.entries[layer];
    var sliced = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sliced);
    const st = [_]c_int{ 0, 0, @intCast(pos), @intCast(d) };
    const sp = [_]c_int{ 1, 1, @intCast(pos + 1), @intCast(d + 1) };
    const sd = [_]c_int{ 1, 1, 1, 1 };
    const buf = if (values) entry.values else entry.keys;
    try mlx.check(mlx.mlx_slice(&sliced, buf, &st, 4, &sp, 4, &sd, 4, s));
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, sliced, .float32, s));
    _ = mlx.mlx_array_eval(f);
    const ptr = mlx.mlx_array_data_float32(f) orelse return error.NoData;
    return ptr[0];
}

fn tmpRoot(tmp: *std.testing.TmpDir, io: std.Io, buf: []u8) ![]const u8 {
    const n = try tmp.dir.realPath(io, buf);
    return buf[0..n];
}

test "DiskTier: chunked commit + restore round-trips exact KV, step, offsets" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-test", 0, 128);
    defer tier.deinit();

    // 600 tokens => 5 chunks at 128 (last partial: 88).
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    try testing.expectEqual(@as(usize, 600), cache.step);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());

    // Restore into a fresh cache (fresh tier too — proves the restart path).
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-test", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());

    const m = tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, &.{}).?;
    try testing.expectEqual(@as(u32, 600), m.usable);

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    const restored = try tier2.restoreInto(&cache2, m.idx, s);
    try testing.expectEqual(@as(u32, 600), restored);
    try testing.expectEqual(@as(usize, 600), cache2.step);
    for (cache2.entries) |*e| {
        try testing.expect(e.initialized);
        try testing.expectEqual(@as(usize, 600), e.offset);
    }

    // Spot-check exact values across chunk boundaries and layers.
    const probes = [_][2]u32{ .{ 0, 0 }, .{ 127, 7 }, .{ 128, 0 }, .{ 300, 3 }, .{ 511, 7 }, .{ 512, 0 }, .{ 599, 7 } };
    for (probes) |p| {
        var li: u32 = 0;
        while (li < 3) : (li += 1) {
            const want = try cacheValueAt(&cache, li, p[0], p[1], s);
            const got = try cacheValueAt(&cache2, li, p[0], p[1], s);
            try testing.expectEqual(want, got);
            // V was written as -K: restored values must mirror that, so a
            // restore-side K/V swap or shared-buffer mixup fails here.
            const got_v = try cacheBufValueAt(&cache2, li, p[0], p[1], s, true);
            try testing.expectEqual(-want, got_v);
        }
    }

    // Mismatched key never matches.
    try testing.expect(tier2.bestMatch(&tokens, true, kv_quant.KVQuantConfig.dense, &.{}) == null);
    try testing.expect(tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.affine(4), &.{}) == null);
}

test "DiskTier: a ring that dropped rows persists its full layers from 0 and its ring from the first chunk it holds whole" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-test", 0, 128);
    defer tier.deinit();

    // Layer 0 full, layer 1 a 24-row ring over an 8-key window: by 600 tokens it dropped rows 0..416.
    const ring: TestRing = .{ .layer = 1, .window = 8, .keep = 24 };
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCacheSpan(&cache, s, 2, 0, 600, 8, 0.0, .float32, ring);
    try testing.expectEqual(@as(usize, 416), cache.entries[1].base);
    var tokens: [700]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    try testing.expectEqual(PersistOutcome.persisted, try tier.appendCommit(cache.entries, cache.step, cache.config, tokens[0..600], false, null, s));

    // A fresh tier proves the restart path; the ring reads its newest rows from a 32-row block.
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-test", 0, 128);
    defer tier2.deinit();
    const m = tier2.bestMatch(tokens[0..600], false, kv_quant.KVQuantConfig.dense, &.{}).?;
    var cache2 = try KVCache.init(testing.allocator, 2);
    defer cache2.deinit();
    try tier2.restorePrefixInto(&cache2, m.idx, 599, s);
    try testing.expectEqual(@as(usize, 0), cache2.entries[0].base);
    try testing.expectEqual(@as(usize, 599), cache2.entries[0].offset);
    const r2 = &cache2.entries[1];
    try testing.expectEqual(@as(usize, 544), r2.base);
    try testing.expectEqual(@as(usize, 599), r2.offset);
    try testing.expectEqual(@as(usize, 24), r2.keep);
    try testing.expectEqual(@as(usize, 8), r2.window);
    for ([_]u32{ 0, 127, 128, 415, 543, 598 }) |p| try testing.expectEqual(try cacheValueAt(&cache, 0, p, 3, s), try cacheValueAt(&cache2, 0, p, 3, s));
    for ([_]u32{ 544, 575, 598 }) |p| {
        const want = try cacheValueAt(&cache, 1, p - 416, 3, s);
        try testing.expectEqual(want, try cacheValueAt(&cache2, 1, p - 544, 3, s));
        try testing.expectEqual(-want, try cacheBufValueAt(&cache2, 1, p - 544, 3, s, true));
    }

    // Below the first ring chunk plus the window nothing restores.
    var forked = tokens;
    forked[515] +%= 1;
    try testing.expect(tier2.bestMatch(forked[0..600], false, kv_quant.KVQuantConfig.dense, &.{}) == null);
    var cache3 = try KVCache.init(testing.allocator, 2);
    defer cache3.deinit();
    try testing.expectError(error.SlidingRowsDropped, tier2.restorePrefixInto(&cache3, m.idx, 519, s));

    // An extension whose ring moved past the kept chunks holds the ring from its new first whole chunk.
    try fillCacheSpan(&cache, s, 2, 600, 700, 8, 0.0, .float32, ring);
    try testing.expectEqual(@as(usize, 640), cache.entries[1].base);
    try testing.expectEqual(PersistOutcome.persisted, try tier2.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s));
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    try testing.expect(tier2.bestMatch(tokens[0..600], false, kv_quant.KVQuantConfig.dense, &.{}) == null);
    const m3 = tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, &.{}).?;
    try tier2.restorePrefixInto(&cache3, m3.idx, 699, s);
    try testing.expectEqual(@as(usize, 672), cache3.entries[1].base);
    try testing.expectEqual(try cacheValueAt(&cache, 1, 698 - 640, 3, s), try cacheValueAt(&cache3, 1, 698 - 672, 3, s));
    try testing.expectEqual(try cacheValueAt(&cache, 0, 600, 3, s), try cacheValueAt(&cache3, 0, 600, 3, s));
}

test "DiskTier: a ring whose first whole chunk plus its window reaches the end persists nothing" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-test", 0, 128);
    defer tier.deinit();

    // The ring holds rows from 416: chunk 4 (512) is its first whole one, and 512 + 8 is the whole record.
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCacheSpan(&cache, s, 2, 0, 520, 8, 0.0, .float32, .{ .layer = 1, .window = 8, .keep = 24 });
    try testing.expectEqual(@as(usize, 416), cache.entries[1].base);
    var tokens: [520]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    try testing.expectEqual(PersistOutcome.skipped, try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s));
    try testing.expectEqual(@as(usize, 0), tier.entryCount());
}

test "DiskTier: a sliding ring that has dropped no row persists from position 0" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-test", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    for (0..4) |_| {
        var k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k);
        try mlx.check(mlx.mlx_zeros(&k, &[_]c_int{ 1, 2, 150, 8 }, 4, .float32, s));
        var view = try cache.updateSliding(0, k, k, s, 8 + 150 - 1, 8, 1024);
        view.deinit();
    }
    try testing.expectEqual(@as(usize, 0), cache.entries[0].base);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    const out = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(PersistOutcome.persisted, out);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
}

test "DiskTier: extend commit appends only new chunks (full chunks untouched)" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ext", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
    var tokens: [900]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, tokens[0..600], false, null, s);

    // Tamper-mark chunk 0 (a FULL chunk): record its mtime, then extend the
    // entry and assert chunk 0 was not rewritten while chunk 4 (the old
    // partial) was, and new chunks appeared.
    const c0_path = try std.fmt.allocPrint(testing.allocator, "{s}/fp-ext/e1/c000000.safetensors", .{base});
    defer testing.allocator.free(c0_path);
    const c4_path = try std.fmt.allocPrint(testing.allocator, "{s}/fp-ext/e1/c000004.safetensors", .{base});
    defer testing.allocator.free(c4_path);
    const c6_path = try std.fmt.allocPrint(testing.allocator, "{s}/fp-ext/e1/c000006.safetensors", .{base});
    defer testing.allocator.free(c6_path);
    const c0_before = statFile(io, c0_path).?.mtime.nanoseconds;
    const c4_before = statFile(io, c4_path).?.mtime.nanoseconds;
    try testing.expect(fileSize(io, c6_path) == null);

    // Ensure the extend write lands at a measurably later mtime.
    std.Io.sleep(io, .fromMilliseconds(20), .real) catch {};

    // Same prefix, 300 more tokens.
    try fillCache(&cache, s, 1, 300, 8, 4800.0, .float32);
    try testing.expectEqual(@as(usize, 900), cache.step);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(@as(u32, 900), tier.entries.items[0].kv_len);

    try testing.expectEqual(c0_before, statFile(io, c0_path).?.mtime.nanoseconds); // untouched
    try testing.expect(statFile(io, c4_path).?.mtime.nanoseconds != c4_before); // partial rewritten
    try testing.expect(fileSize(io, c6_path) != null); // new tail chunk

    // Restore the extended entry and check a value in the extension range.
    var cache2 = try KVCache.init(testing.allocator, 1);
    defer cache2.deinit();
    const restored = try tier.restoreInto(&cache2, 0, s);
    try testing.expectEqual(@as(u32, 900), restored);
    const want = try cacheValueAt(&cache, 0, 750, 5, s);
    const got = try cacheValueAt(&cache2, 0, 750, 5, s);
    try testing.expectEqual(want, got);
}

test "DiskTier: identical re-commit is a no-op; shorter prefix is superseded" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-noop", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    const c0_path = try std.fmt.allocPrint(testing.allocator, "{s}/fp-noop/e1/c000000.safetensors", .{base});
    defer testing.allocator.free(c0_path);
    const before = statFile(io, c0_path).?.mtime.nanoseconds;

    std.Io.sleep(io, .fromMilliseconds(20), .real) catch {};

    // Identical commit — nothing rewritten, no second entry.
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(before, statFile(io, c0_path).?.mtime.nanoseconds);

    // A shorter-prefix commit of the same conversation is covered by the
    // existing entry — also a no-op.
    var short_cache = try KVCache.init(testing.allocator, 1);
    defer short_cache.deinit();
    try fillCache(&short_cache, s, 1, 512, 8, 0.0, .float32);
    _ = try tier.appendCommit(short_cache.entries, short_cache.step, short_cache.config, tokens[0..512], false, null, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
}

test "DiskTier: byte budget evicts LRU entries, keeps newest" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    // Budget deliberately tiny: every new entry evicts the previous one.
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-gc", 4096, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 520, 8, 0.0, .float32);

    var tokens_a: [520]u32 = undefined;
    for (&tokens_a, 0..) |*t, i| t.* = @intCast(i + 7);
    var tokens_b: [520]u32 = undefined;
    for (&tokens_b, 0..) |*t, i| t.* = @intCast(i + 900_000);

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens_a, false, null, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens_b, false, null, s);
    // Both entries exceed 4 KB each — only the newest survives.
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expect(std.mem.eql(u32, tier.entries.items[0].tokens, &tokens_b));

    // The evicted directory is gone from disk.
    const e1_meta = try std.fmt.allocPrint(testing.allocator, "{s}/fp-gc/e1/meta.json", .{base});
    defer testing.allocator.free(e1_meta);
    try testing.expect(statFile(io, e1_meta) == null);
}

test "DiskTier: scan drops crash leftovers (no meta.json)" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-crash", 0, 128);
        defer tier.deinit();
        var cache = try KVCache.init(testing.allocator, 1);
        defer cache.deinit();
        try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
        var tokens: [600]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
        // Simulate a crash mid-write of a SECOND entry: chunks, no meta.
        try tmp.dir.createDirPath(io, "fp-crash/e9");
        try tmp.dir.writeFile(io, .{ .sub_path = "fp-crash/e9/c000000.safetensors", .data = "junk" });
    }

    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-crash", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    // The leftover dir was removed.
    const leftover = try std.fmt.allocPrint(testing.allocator, "{s}/fp-crash/e9/c000000.safetensors", .{base});
    defer testing.allocator.free(leftover);
    try testing.expect(statFile(io, leftover) == null);
    // next_id moved past the dropped id (no reuse of a dirty dir name).
    try testing.expect(tier2.next_id >= 10);
}

test "DiskTier: affine-quant cache round-trips all six buffers" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-q", 0, 128);
    defer tier.deinit();

    const qcfg = kv_quant.KVQuantConfig.affine(4);
    var cache = try KVCache.initWithConfig(testing.allocator, 2, qcfg);
    defer cache.deinit();
    // head_dim must be a multiple of group_size (64) for affine quant.
    try fillCache(&cache, s, 2, 520, 64, 0.0, .bfloat16);
    try testing.expectEqual(@as(usize, 520), cache.step);

    var tokens: [520]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);

    var cache2 = try KVCache.initWithConfig(testing.allocator, 2, qcfg);
    defer cache2.deinit();
    const m = tier.bestMatch(&tokens, false, qcfg, &.{}).?;
    try testing.expectEqual(@as(u32, 520), m.usable);
    const restored = try tier.restoreInto(&cache2, m.idx, s);
    try testing.expectEqual(@as(u32, 520), restored);

    // Dense read-back through the cache's own dequant path must agree.
    // Truncate BOTH caches to the same length first — restore leaves views
    // empty (the KVCache.restore contract) and truncate to len < offset
    // rebuilds them on both sides identically.
    try cache.truncate(519, s);
    try cache2.truncate(519, s);
    var v1 = try cache.denseView(0, s);
    defer v1.deinit();
    var v2 = try cache2.denseView(0, s);
    defer v2.deinit();
    const probes = [_][2]u32{ .{ 0, 0 }, .{ 127, 63 }, .{ 128, 0 }, .{ 300, 5 }, .{ 511, 1 }, .{ 518, 63 } };
    for (probes) |p| {
        var d1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d1);
        var d2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d2);
        const st = [_]c_int{ 0, 0, @intCast(p[0]), @intCast(p[1]) };
        const sp = [_]c_int{ 1, 1, @intCast(p[0] + 1), @intCast(p[1] + 1) };
        const sd = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&d1, v1.k, &st, 4, &sp, 4, &sd, 4, s));
        try mlx.check(mlx.mlx_slice(&d2, v2.k, &st, 4, &sp, 4, &sd, 4, s));
        var f1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f1);
        var f2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f2);
        try mlx.check(mlx.mlx_astype(&f1, d1, .float32, s));
        try mlx.check(mlx.mlx_astype(&f2, d2, .float32, s));
        _ = mlx.mlx_array_eval(f1);
        _ = mlx.mlx_array_eval(f2);
        try testing.expectEqual(mlx.mlx_array_data_float32(f1).?[0], mlx.mlx_array_data_float32(f2).?[0]);
    }
}

test "DiskTier: truncated chunk file salvages the valid prefix at scan (kill -9 shape)" {
    // A kill -9 mid-flush leaves a chunk file truncated while meta.json (the
    // commit point, written last) still describes the PREVIOUS valid state —
    // whose recorded size for that chunk no longer matches the file. Live
    // capture: MLX "invalid data offsets exceeding the size of the file" on
    // restore. The scan must clamp the entry to the last contiguous chunk
    // whose size matches meta, salvaging the prefix instead of poisoning a
    // restore (or dropping everything).
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-trunc", 0, 128);
        defer tier.deinit();
        var cache = try KVCache.init(testing.allocator, 1);
        defer cache.deinit();
        try fillCache(&cache, s, 1, 700, 8, 0.0, .float32);
        var tokens: [700]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    }

    // Truncate chunk 4 (positions [512, 640)) — chunks 0-3 stay valid.
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-trunc/e1/c000004.safetensors", .data = "trunc" });

    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-trunc", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    // kv_len clamped to the last valid chunk boundary: 4 * 128 = 512.
    try testing.expectEqual(@as(u32, 512), tier2.entries.items[0].kv_len);

    // The salvaged prefix restores cleanly.
    var cache2 = try KVCache.init(testing.allocator, 1);
    defer cache2.deinit();
    const restored = try tier2.restoreInto(&cache2, 0, s);
    try testing.expectEqual(@as(u32, 512), restored);
    try testing.expectEqual(@as(usize, 512), cache2.step);
}

test "DiskTier: flush byte cap persists incrementally across commits" {
    // A 4 GB first-commit write used to stall the NEXT request ~2.5 s (the
    // flush runs on the inference thread). appendCommit caps the bytes
    // written per call at max_flush_bytes, persists a chunk-aligned prefix,
    // and reports incomplete so the caller re-flushes on later turns.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-cap", 0, 128);
    defer tier.deinit();
    tier.max_flush_bytes = 1; // every chunk write exceeds the cap -> 1 chunk/flush

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // First flush: 1 chunk (128 tokens), incomplete.
    const c1 = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(PersistOutcome.partial, c1);
    try testing.expectEqual(@as(u32, 128), tier.entries.items[0].kv_len);
    // Second flush continues from where it left off.
    const c2 = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(PersistOutcome.partial, c2);
    try testing.expectEqual(@as(u32, 256), tier.entries.items[0].kv_len);
    // Keep flushing until complete; entry must land at the full 600.
    var guard: u32 = 0;
    while (guard < 10) : (guard += 1) {
        if (try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s) == .persisted) break;
    }
    try testing.expectEqual(@as(u32, 600), tier.entries.items[0].kv_len);

    // Restored content from an incrementally-persisted entry is exact.
    var cache2 = try KVCache.init(testing.allocator, 1);
    defer cache2.deinit();
    const restored = try tier.restoreInto(&cache2, 0, s);
    try testing.expectEqual(@as(u32, 600), restored);
    const want = try cacheValueAt(&cache, 0, 599, 7, s);
    const got = try cacheValueAt(&cache2, 0, 599, 7, s);
    try testing.expectEqual(want, got);
}

test "DiskTier: cache ahead of the token record persists the clamped prefix (EOS-stop shape)" {
    // On an EOS stop the generator has forwarded the terminator tokens into
    // the cache but they're not part of the committed token record — live
    // capture: step=2054 vs tokens=2052. The RAM tier tolerates this
    // (truncate hides the tail); the disk tier must persist min(step,
    // tokens.len) positions instead of silently skipping the whole commit.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-eos", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 604, 8, 0.0, .float32); // 2 positions past the record
    var tokens: [602]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(@as(u32, 602), tier.entries.items[0].kv_len);

    var cache2 = try KVCache.init(testing.allocator, 1);
    defer cache2.deinit();
    const restored = try tier.restoreInto(&cache2, 0, s);
    try testing.expectEqual(@as(u32, 602), restored);
    const want = try cacheValueAt(&cache, 0, 601, 3, s);
    const got = try cacheValueAt(&cache2, 0, 601, 3, s);
    try testing.expectEqual(want, got);
}

// ── Phase 3: hybrid SSM checkpoint persistence ──

const SSMCacheEntry = transformer_mod.SSMCacheEntry;
const conv_shape = [_]c_int{ 1, 3, 8 }; // [B, kernel-1, conv_dim]
const ssm_shape = [_]c_int{ 1, 2, 4, 4 }; // [B, Hv, Dv, Dk]

fn makeArange(s: mlx.mlx_stream, shape: []const c_int, base: f64) mlx.mlx_array {
    var count: f64 = 1;
    for (shape) |d| count *= @floatFromInt(d);
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    _ = mlx.mlx_arange(&flat, base, base + count, 1.0, .float32, s);
    var out = mlx.mlx_array_new();
    _ = mlx.mlx_reshape(&out, flat, shape.ptr, @intCast(shape.len), s);
    _ = mlx.mlx_array_eval(out);
    return out;
}

/// A test tensor of `shape` filled with `v` (f32). Owned by the caller.
fn filledArray(shape: []const c_int, v: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    const scalar = mlx.mlx_array_new_float(v);
    defer _ = mlx.mlx_array_free(scalar);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_full(&out, shape.ptr, shape.len, scalar, .float32, s));
    return out;
}

fn ssmArrVal(arr: mlx.mlx_array, idx: usize, s: mlx.mlx_stream) f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    _ = mlx.mlx_astype(&f, arr, .float32, s);
    _ = mlx.mlx_array_eval(f);
    return mlx.mlx_array_data_float32(f).?[idx];
}

/// Three-layer synthetic hybrid SSM state, covering the full null-state
/// matrix: (0) a GatedDeltaNet layer with both conv+ssm, (1) an LFM2
/// gated-conv layer with conv only (null ssm_state), (2) a plain-attention
/// layer in the hybrid (uninitialized, both null). `conv_base`/`ssm_base`
/// make each capture position's values distinguishable, so a restore-side
/// conv/ssm KEY SWAP fails the value checks (the K/V-swap lesson).
fn buildHybridEntries(s: mlx.mlx_stream, conv_base: f64, ssm_base: f64) [3]SSMCacheEntry {
    return .{
        .{
            .conv_state = makeArange(s, &conv_shape, conv_base),
            .ssm_state = makeArange(s, &ssm_shape, ssm_base),
            .initialized = true,
        },
        .{
            .conv_state = makeArange(s, &conv_shape, conv_base + 10_000),
            .ssm_state = mlx.mlx_array_new(),
            .initialized = true,
        },
        .{
            .conv_state = mlx.mlx_array_new(),
            .ssm_state = mlx.mlx_array_new(),
            .initialized = false,
        },
    };
}

fn freeHybridEntries(e: *[3]SSMCacheEntry) void {
    for (e) |*x| {
        _ = mlx.mlx_array_free(x.conv_state);
        _ = mlx.mlx_array_free(x.ssm_state);
        if (x.aux_state.ctx != null) _ = mlx.mlx_array_free(x.aux_state);
        if (x.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(x.qsa_pooled);
    }
}

test "DiskTier: hybrid entry round-trips SSM checkpoints (Phase 3)" {
    // qwen3_5/3_6 GatedDeltaNet + lfm2 gated-conv (null ssm_state) + plain
    // attention (uninitialized) in one entry. No local hybrid checkpoint of
    // lfm2/nemotron_h exists, so those archs are covered here purely by the
    // null-state layer shapes (same SSMCacheEntrySnapshot contract).
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-hybrid", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32); // >= MIN_PERSIST_TOKENS
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Two checkpoints at 128 / 256 with distinguishable state (base 100/500
    // vs 200/600), captured through the real production capture path.
    var src128 = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src128);
    var src256 = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src256);
    // Layer 2 at 256 also carries qwen4_exp aux state: a QSA key history +
    // pooled block keys, and layer 1 the PLE token history.
    const aux_shape = [_]c_int{ 1, 256, 4 };
    const pooled_shape = [_]c_int{ 1, 64, 4 };
    src256[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src256[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src256[2].qsa_ratio = 4;
    src256[1].ple_prev = .{ 42, 43, 0, 0, 0, 0, 0, 0 };
    src256[1].ple_prev_valid = true;
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src128, 128, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src256, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(&cps, &src256, s);

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());

    // Fresh tier (restart): both checkpoint positions survive the scan.
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-hybrid", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    try testing.expectEqual(@as(?u32, 256), tier2.highestSsmPosAtOrBelow(0, 300));
    try testing.expectEqual(@as(?u32, 128), tier2.highestSsmPosAtOrBelow(0, 200));
    try testing.expectEqual(@as(?u32, null), tier2.highestSsmPosAtOrBelow(0, 100));

    // Restore at 256 into a fresh KVCache + ssm_entries.
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    const restored = try tier2.restoreIntoHybrid(&cache2, &dst, 0, 256, s);
    try testing.expectEqual(@as(u32, 256), restored);
    try testing.expectEqual(@as(usize, 256), cache2.step);

    // Layer 0: conv (base 200) + ssm (base 600) — a KEY SWAP would flip these.
    try testing.expect(dst[0].initialized);
    try testing.expectEqual(@as(f32, 200.0), ssmArrVal(dst[0].conv_state, 0, s));
    try testing.expectEqual(@as(f32, 200.0 + 23.0), ssmArrVal(dst[0].conv_state, 23, s));
    try testing.expectEqual(@as(f32, 600.0), ssmArrVal(dst[0].ssm_state, 0, s));
    try testing.expectEqual(@as(f32, 600.0 + 31.0), ssmArrVal(dst[0].ssm_state, 31, s));
    // Layer 1: LFM2 gated-conv — conv present (base 10200), ssm stays null.
    try testing.expect(dst[1].initialized);
    try testing.expectEqual(@as(f32, 10_200.0), ssmArrVal(dst[1].conv_state, 0, s));
    try testing.expect(dst[1].ssm_state.ctx == null);
    // Layer 2: uninitialized plain-attention layer — both null, but the
    // qwen4_exp aux state round-trips (key history 700.., pooled 800..).
    try testing.expect(!dst[2].initialized);
    try testing.expect(dst[2].conv_state.ctx == null);
    try testing.expect(dst[2].ssm_state.ctx == null);
    try testing.expect(dst[2].aux_state.ctx == null);
    try testing.expectEqual(@as(c_int, 256), dst[2].qsa_hist_rows);
    try testing.expectEqual(@as(f32, 800.0 + 11.0), ssmArrVal(dst[2].qsa_pooled, 11, s));
    try testing.expectEqual(@as(c_int, 4), dst[2].qsa_ratio);
    try testing.expect(dst[1].ple_prev_valid and dst[1].ple_prev[0] == 42 and dst[1].ple_prev[1] == 43);
    try testing.expect(!dst[0].ple_prev_valid and dst[0].aux_state.ctx == null);

    // KV rewound to 256 in lockstep, values byte-exact against the original.
    for (cache2.entries) |*ce| {
        try testing.expect(ce.initialized);
        try testing.expectEqual(@as(usize, 256), ce.offset);
    }
    try testing.expectEqual(
        try cacheValueAt(&cache, 1, 200, 3, s),
        try cacheValueAt(&cache2, 1, 200, 3, s),
    );

    // Restore at the lower checkpoint installs THAT position's state.
    var cache3 = try KVCache.init(testing.allocator, 3);
    defer cache3.deinit();
    var dst2: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst2);
    const restored128 = try tier2.restoreIntoHybrid(&cache3, &dst2, 0, 128, s);
    try testing.expectEqual(@as(u32, 128), restored128);
    try testing.expectEqual(@as(usize, 128), cache3.step);
    try testing.expectEqual(@as(f32, 100.0), ssmArrVal(dst2[0].conv_state, 0, s));
    try testing.expectEqual(@as(f32, 500.0), ssmArrVal(dst2[0].ssm_state, 0, s));

    // A position that was never checkpointed is rejected, not silently served.
    try testing.expectError(error.DiskCacheNoCheckpoint, tier2.restoreIntoHybrid(&cache3, &dst2, 0, 200, s));
}

test "DiskTier: a qwen4_exp checkpoint keeps its f32 GatedDeltaNet state through SSD and restore, at the bill the config predicts" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    const cfg = try model.parseConfigFromJson(testing.allocator, QWEN4_TINY_GDN);
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-q4", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 4);
    defer cache.deinit();
    try fillCache(&cache, s, 4, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Layers 0-2 hold the model's state, 1 + k/1024: exact in f32, rounded away in bf16.
    var src: [4]SSMCacheEntry = undefined;
    for (&src, 0..) |*e, i| {
        e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = i < 3 };
        if (i == 3) continue;
        const conv = makeArange(s, &.{ 1, 3, 16 }, 100.0);
        defer _ = mlx.mlx_array_free(conv);
        try mlx.check(mlx.mlx_astype(&e.conv_state, conv, .bfloat16, s));
        const raw = makeArange(s, &ssm_shape, 1024.0);
        defer _ = mlx.mlx_array_free(raw);
        const step = mlx.mlx_array_new_float(1.0 / 1024.0);
        defer _ = mlx.mlx_array_free(step);
        var scaled = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scaled);
        try mlx.check(mlx.mlx_multiply(&scaled, raw, step, s));
        try mlx.check(mlx.mlx_astype(&e.ssm_state, scaled, cfg.ssmStateDtype(), s));
    }
    var dst: [4]SSMCacheEntry = undefined;
    for (&dst) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
    defer for ([_]*[4]SSMCacheEntry{ &src, &dst }) |set| for (set) |*e| {
        _ = mlx.mlx_array_free(e.conv_state);
        _ = mlx.mlx_array_free(e.ssm_state);
    };
    var cps = [_]transformer_mod.SSMCheckpoint{try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s)};
    defer cps[0].deinit(testing.allocator);
    try testing.expectEqual(cfg.ssmCheckpointBytes(), transformer_mod.ssmCheckpointBytes(&cps[0]));

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-q4", 0, 128);
    defer tier2.deinit();
    var cache2 = try KVCache.init(testing.allocator, 4);
    defer cache2.deinit();
    try testing.expectEqual(@as(u32, 256), try tier2.restoreIntoHybrid(&cache2, &dst, 0, 256, s));
    for (dst[0..3]) |e| {
        try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(e.ssm_state));
        try testing.expectEqual(@as(f32, 1.0 + 5.0 / 1024.0), ssmArrVal(e.ssm_state, 5, s));
    }
}

fn stAuxPooledBytes(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !struct { aux: u64, pooled: u64 } {
    const raw = readFileAlloc(allocator, io, path, 4 * 1024 * 1024) orelse return error.TestUnexpectedResult;
    defer allocator.free(raw);
    if (raw.len < 8) return error.TestUnexpectedResult;
    const hdr_len = std.mem.readInt(u64, raw[0..8], .little);
    if (8 + hdr_len > raw.len) return error.TestUnexpectedResult;
    const hdr = raw[8 .. 8 + hdr_len];
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, hdr, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.TestUnexpectedResult;
    var aux: u64 = 0;
    var pooled: u64 = 0;
    var it = parsed.value.object.iterator();
    while (it.next()) |e| {
        if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
        if (e.value_ptr.* != .object) continue;
        const o = e.value_ptr.*.object;
        const dtype = if (o.get("dtype")) |d| d.string else continue;
        const shape_v = o.get("shape") orelse continue;
        if (shape_v != .array) continue;
        var el: u64 = 1;
        for (shape_v.array.items) |x| {
            if (x != .integer) continue;
            el *= @intCast(x.integer);
        }
        const b: u64 = el * switch (dtype[0]) {
            'F' => if (dtype.len > 1 and dtype[1] == '3') @as(u64, 4) else 2,
            'B' => 2,
            'U', 'I' => if (dtype.len > 1 and dtype[1] == '8') @as(u64, 1) else 4,
            else => 1,
        };
        if (std.mem.indexOf(u8, e.key_ptr.*, ".aux") != null) aux += b;
        if (std.mem.indexOf(u8, e.key_ptr.*, ".pooled") != null) pooled += b;
    }
    return .{ .aux = aux, .pooled = pooled };
}

test "DiskTier: QSA history bytes are O(rows), not O(checkpoints x rows)" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-once", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const aux_shape = [_]c_int{ 1, 256, 8 };
    const pooled_shape = [_]c_int{ 1, 64, 8 };
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 128, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(&cps, &src, s);

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    const s128 = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/s0000128.safetensors", .{ tier.root, tier.entries.items[0].id });
    defer testing.allocator.free(s128);
    const s256 = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/s0000256.safetensors", .{ tier.root, tier.entries.items[0].id });
    defer testing.allocator.free(s256);
    const qsa_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, tier.entries.items[0].id });
    defer testing.allocator.free(qsa_path);
    const a128 = try stAuxPooledBytes(testing.allocator, io, s128);
    const a256 = try stAuxPooledBytes(testing.allocator, io, s256);
    try testing.expectEqual(@as(u64, 0), a128.aux + a128.pooled);
    try testing.expectEqual(@as(u64, 0), a256.aux + a256.pooled);
    const hq = try stAuxPooledBytes(testing.allocator, io, qsa_path);
    const one: u64 = 64 * 8 * 4;
    try testing.expectEqual(one, hq.aux + hq.pooled);

    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-qsa-once", 0, 128);
    defer tier2.deinit();
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectEqual(@as(u32, 128), try tier2.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
    try testing.expectEqual(@as(c_int, 128), dst[2].qsa_hist_rows);
    try testing.expectEqual(@as(c_int, 32), mlx.getShape(dst[2].qsa_pooled)[1]);
}

test "DiskTier: a mid-block checkpoint restore overlays the pooled bank onto its own leftover" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-mid", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const aux_shape = [_]c_int{ 1, 256, 8 };
    const pooled_shape = [_]c_int{ 1, 64, 8 };
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    // 46 is not a multiple of the ratio, so this checkpoint carries a 2-row leftover — the
    // shape `SSM_SNAPSHOT_BACKOFF` puts the always-on snapshot at.
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 46, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(&cps, &src, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-qsa-mid", 0, 128);
    defer tier2.deinit();
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectEqual(@as(u32, 46), try tier2.restoreIntoHybrid(&cache2, &dst, 0, 46, s));
    try testing.expect(transformer_mod.entriesHaveQsaHistory(&dst));
    try testing.expectEqual(@as(c_int, 46), dst[2].qsa_hist_rows);
    // Pooled blocks 0..46/4 come from the history file; the leftover is the checkpoint's own.
    try testing.expect(dst[2].qsa_pooled.ctx != null);
    try testing.expectEqual(@as(c_int, 11), mlx.getShape(dst[2].qsa_pooled)[1]);
    try testing.expectEqual(@as(f32, 800.0), ssmArrVal(dst[2].qsa_pooled, 0, s));
    try testing.expectEqual(@as(f32, 880.0), ssmArrVal(dst[2].qsa_pooled, 80, s));
    try testing.expectEqual(@as(c_int, 2), mlx.getShape(dst[2].aux_state)[1]);
    try testing.expectEqual(@as(f32, 1052.0), ssmArrVal(dst[2].aux_state, 0, s));
}

test "DiskTier: a GDN-layer aux window is persisted in the checkpoint file" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ple-aux", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var src = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src);
    const ple_shape = [_]c_int{ 1, 3, 8 };
    src[0].aux_state = makeArange(s, &ple_shape, 900.0);
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 128, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try testing.expect(cps[0].layers[0].aux_state.ctx != null);
    try testing.expect(!transformer_mod.checkpointHasQsaHistory(&cps[0]));

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
    const sp = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/s0000128.safetensors", .{ tier.root, tier.entries.items[0].id });
    defer testing.allocator.free(sp);
    const fam = try stAuxPooledBytes(testing.allocator, io, sp);
    try testing.expectEqual(@as(u64, 3 * 8 * 4), fam.aux);

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectEqual(@as(u32, 128), try tier.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
    try testing.expectEqual(@as(f32, 900.0), ssmArrVal(dst[0].aux_state, 0, s));
    try testing.expectEqual(@as(f32, 900.0 + 23.0), ssmArrVal(dst[0].aux_state, 23, s));
}

test "DiskTier: a pre-v7 interior restore overlays QSA history from the latest s* file" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-prev7", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var src128 = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src128);
    var src256 = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src256);
    const aux_shape = [_]c_int{ 1, 256, 8 };
    const pooled_shape = [_]c_int{ 1, 64, 8 };
    src256[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src256[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src256[2].qsa_ratio = 4;
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src128, 128, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src256, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(&cps, &src256, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    const id = tier.entries.items[0].id;
    var latest = try tier.loadSsmFile(id, 256, 3);
    defer latest.deinit(testing.allocator);
    var qsa = try tier.loadQsaHistoryFile(id, 3);
    defer qsa.deinit(testing.allocator);
    for (latest.layers, qsa.layers) |*l, q| {
        if (q.aux_state.ctx != null) {
            if (l.aux_state.ctx != null) _ = mlx.mlx_array_free(l.aux_state);
            l.aux_state = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&l.aux_state, q.aux_state));
        }
        if (q.qsa_pooled.ctx != null) {
            if (l.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(l.qsa_pooled);
            l.qsa_pooled = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&l.qsa_pooled, q.qsa_pooled));
        }
        l.qsa_ratio = q.qsa_ratio;
    }
    const dir_rel = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ tier.root, id });
    defer testing.allocator.free(dir_rel);
    var interior = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src128, 128, s);
    defer interior.deinit(testing.allocator);
    _ = try tier.writeSsmFile(dir_rel, &interior, s);
    test_ssm_write_qsa_aux = true;
    defer test_ssm_write_qsa_aux = false;
    _ = try tier.writeSsmFile(dir_rel, &latest, s);
    const qsa_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, id });
    defer testing.allocator.free(qsa_path);
    try std.Io.Dir.deleteFileAbsolute(io, qsa_path);
    tier.entries.items[0].qsa_history_bytes = 0;
    tier.entries.items[0].qsa_history_rows = 0;
    tier.entries.items[0].inherited_qsa = false;
    try tier.writeMeta(tier.entries.items[0]);

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectEqual(@as(u32, 128), try tier.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
    try testing.expect(transformer_mod.entriesHaveQsaHistory(&dst));
    try testing.expectEqual(@as(c_int, 128), dst[2].qsa_hist_rows);
}

test "DiskTier: a pre-v7 interior restore misses when the latest s* file is gone" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-prev7-miss", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var src128 = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src128);
    var src256 = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src256);
    const aux_shape = [_]c_int{ 1, 256, 8 };
    const pooled_shape = [_]c_int{ 1, 64, 8 };
    src256[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src256[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src256[2].qsa_ratio = 4;
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src128, 128, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src256, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(&cps, &src256, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    const id = tier.entries.items[0].id;
    var latest = try tier.loadSsmFile(id, 256, 3);
    defer latest.deinit(testing.allocator);
    var qsa = try tier.loadQsaHistoryFile(id, 3);
    defer qsa.deinit(testing.allocator);
    for (latest.layers, qsa.layers) |*l, q| {
        if (q.aux_state.ctx != null) {
            if (l.aux_state.ctx != null) _ = mlx.mlx_array_free(l.aux_state);
            l.aux_state = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&l.aux_state, q.aux_state));
        }
        if (q.qsa_pooled.ctx != null) {
            if (l.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(l.qsa_pooled);
            l.qsa_pooled = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&l.qsa_pooled, q.qsa_pooled));
        }
        l.qsa_ratio = q.qsa_ratio;
    }
    const dir_rel = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ tier.root, id });
    defer testing.allocator.free(dir_rel);
    var interior = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src128, 128, s);
    defer interior.deinit(testing.allocator);
    _ = try tier.writeSsmFile(dir_rel, &interior, s);
    test_ssm_write_qsa_aux = true;
    defer test_ssm_write_qsa_aux = false;
    _ = try tier.writeSsmFile(dir_rel, &latest, s);
    const qsa_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, id });
    defer testing.allocator.free(qsa_path);
    try std.Io.Dir.deleteFileAbsolute(io, qsa_path);
    const latest_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/s0000256.safetensors", .{ tier.root, id });
    defer testing.allocator.free(latest_path);
    try std.Io.Dir.deleteFileAbsolute(io, latest_path);
    tier.entries.items[0].qsa_history_bytes = 0;
    tier.entries.items[0].qsa_history_rows = 0;
    tier.entries.items[0].inherited_qsa = false;
    try tier.writeMeta(tier.entries.items[0]);

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectError(error.DiskCacheQsaHistoryGap, tier.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
    try testing.expectEqual(@as(usize, 0), cache2.step);
    try testing.expect(dst[2].aux_state.ctx == null);
}

test "DiskTier: a v7 entry with missing or short qsa.safetensors misses before KV/SSM adopt" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const aux_shape = [_]c_int{ 1, 256, 8 };
    const pooled_shape = [_]c_int{ 1, 64, 8 };
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 128, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(&cps, &src, s);

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-gap", 0, 128);
        defer tier.deinit();
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        const id = tier.entries.items[0].id;
        const qsa_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/qsa.safetensors", .{ tier.root, id });
        defer testing.allocator.free(qsa_path);
        try std.Io.Dir.deleteFileAbsolute(io, qsa_path);

        var cache2 = try KVCache.init(testing.allocator, 3);
        defer cache2.deinit();
        var dst: [3]SSMCacheEntry = .{
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        };
        defer freeHybridEntries(&dst);
        try testing.expectError(error.DiskCacheQsaHistoryGap, tier.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
        try testing.expectEqual(@as(usize, 0), cache2.step);
        try testing.expect(dst[2].aux_state.ctx == null);
    }

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-short", 0, 128);
        defer tier.deinit();
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        const id = tier.entries.items[0].id;
        var src64 = buildHybridEntries(s, 200.0, 600.0);
        defer freeHybridEntries(&src64);
        const aux64 = [_]c_int{ 1, 64, 8 };
        const pooled64 = [_]c_int{ 1, 16, 8 };
        src64[2].aux_state = makeArange(s, &aux64, 700.0);
        src64[2].qsa_pooled = makeArange(s, &pooled64, 800.0);
        src64[2].qsa_ratio = 4;
        var cps64 = [_]transformer_mod.SSMCheckpoint{
            try transformer_mod.captureSsmCheckpoint(testing.allocator, &src64, 64, s),
        };
        defer for (&cps64) |*cp| cp.deinit(testing.allocator);
        try transformer_mod.attachQsaHistoryToLatest(&cps64, &src64, s);
        const dir_rel = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ tier.root, id });
        defer testing.allocator.free(dir_rel);
        _ = try tier.writeQsaHistoryFile(dir_rel, &cps64[0], s);

        var cache2 = try KVCache.init(testing.allocator, 3);
        defer cache2.deinit();
        var dst: [3]SSMCacheEntry = .{
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        };
        defer freeHybridEntries(&dst);
        try testing.expectError(error.DiskCacheQsaHistoryGap, tier.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
        try testing.expectEqual(@as(usize, 0), cache2.step);
        try testing.expect(dst[2].aux_state.ctx == null);
    }

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-wt", 0, 128);
        defer tier.deinit();
        var wt_cps = [_]transformer_mod.SSMCheckpoint{
            try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 128, s),
            try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
        };
        defer for (&wt_cps) |*cp| cp.deinit(testing.allocator);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &wt_cps, s);
        try testing.expectEqual(@as(u32, 0), tier.entries.items[0].qsa_history_rows);

        var cache2 = try KVCache.init(testing.allocator, 3);
        defer cache2.deinit();
        var dst: [3]SSMCacheEntry = .{
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        };
        defer freeHybridEntries(&dst);
        try testing.expectError(error.DiskCacheQsaHistoryGap, tier.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
        try testing.expectEqual(@as(usize, 0), cache2.step);
        try testing.expect(dst[2].aux_state.ctx == null);
    }
}

test "DiskTier: a QSA history short of the chosen checkpoint restores the highest one it covers" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-walk", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var plain = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&plain);
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    const aux_shape = [_]c_int{ 1, 256, 8 };
    const pooled_shape = [_]c_int{ 1, 64, 8 };
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &plain, 64, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &plain, 128, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(&cps, &src, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    // The persisted history covers only the first 128 rows.
    var src128 = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src128);
    const aux128 = [_]c_int{ 1, 128, 8 };
    const pooled128 = [_]c_int{ 1, 32, 8 };
    src128[2].aux_state = makeArange(s, &aux128, 700.0);
    src128[2].qsa_pooled = makeArange(s, &pooled128, 800.0);
    src128[2].qsa_ratio = 4;
    var cps128 = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src128, 128, s),
    };
    defer for (&cps128) |*cp| cp.deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(&cps128, &src128, s);
    const dir_rel = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ tier.root, tier.entries.items[0].id });
    defer testing.allocator.free(dir_rel);
    _ = try tier.writeQsaHistoryFile(dir_rel, &cps128[0], s);

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectError(error.DiskCacheQsaHistoryGap, tier.restoreIntoHybridCovered(&cache2, &dst, 0, 256, 129, s));
    try testing.expectEqual(@as(usize, 0), cache2.step);
    try testing.expectEqual(@as(u32, 128), try tier.restoreIntoHybridCovered(&cache2, &dst, 0, 256, 1, s));
    try testing.expectEqual(@as(usize, 128), cache2.step);
    try testing.expectEqual(@as(c_int, 128), dst[2].qsa_hist_rows);
}

test "DiskTier: a history tensor shorter than cp_pos is a miss, not a short hit" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-short-tensor", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const aux_shape = [_]c_int{ 1, 8, 8 };
    const pooled_shape = [_]c_int{ 1, 2, 8 };
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 16, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 64, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try testing.expectEqual(@as(c_int, 16), cps[0].layers[2].qsa_rows);
    try testing.expectEqual(@as(c_int, 64), cps[1].layers[2].qsa_rows);
    try transformer_mod.attachQsaHistoryToLatest(&cps, &src, s);
    try testing.expect(cps[1].layers[2].aux_state.ctx == null);
    try testing.expectEqual(@as(c_int, 64), cps[1].layers[2].qsa_rows);

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectError(error.DiskCacheQsaHistoryGap, tier.restoreIntoHybrid(&cache2, &dst, 0, 16, s));
    try testing.expectEqual(@as(usize, 0), cache2.step);
    try testing.expect(dst[2].aux_state.ctx == null);
}

test "DiskTier: a QSA overlay error resets the half-built restore" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-ovl", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const aux_shape = [_]c_int{ 1, 256, 8 };
    const pooled_shape = [_]c_int{ 1, 64, 8 };
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(&cps, &src, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    test_qsa_overlay_mismatch = true;
    defer test_qsa_overlay_mismatch = false;
    try testing.expectError(error.SsmCheckpointLayerMismatch, tier.restoreIntoHybrid(&cache2, &dst, 0, 256, s));
    try testing.expectEqual(@as(usize, 0), cache2.step);
}

test "DiskTier chunk share: a prefix-diverging entry hard-links qsa.safetensors" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    chunk_share_override = true;
    defer chunk_share_override = null;
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-share", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520);

    const aux_shape = [_]c_int{ 1, 256, 8 };
    const pooled_shape = [_]c_int{ 1, 64, 8 };
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(&cps, &src, s);

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, &cps, s);
    const donor_id = tier.entries.items[0].id;
    try testing.expect(tier.entries.items[0].qsa_history_bytes > 0);
    try testing.expectEqual(@as(u32, 256), tier.entries.items[0].qsa_history_rows);

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, &cps, s);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    const heir = &tier.entries.items[1];
    try testing.expect(heir.inherited_qsa);
    try testing.expectEqual(@as(u8, 8), DiskTier.metaVersionFor(heir.*));

    var pbuf: [1024]u8 = undefined;
    const dp = try std.fmt.bufPrint(&pbuf, "{s}/fp-qsa-share/e{d}/qsa.safetensors", .{ base, donor_id });
    const dstat = statFile(io, dp).?;
    var hbuf: [1024]u8 = undefined;
    const hp = try std.fmt.bufPrint(&hbuf, "{s}/fp-qsa-share/e{d}/qsa.safetensors", .{ base, heir.id });
    const hstat = statFile(io, hp).?;
    try testing.expectEqual(dstat.inode, hstat.inode);
    try testing.expectEqual(@as(u64, 2), @as(u64, @intCast(hstat.nlink)));

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    const m = tier.bestMatch(&toks.b, false, kv_quant.KVQuantConfig.dense, &.{}).?;
    try testing.expectEqual(@as(u32, 256), try tier.restoreIntoHybrid(&cache2, &dst, m.idx, 256, s));
    try testing.expect(dst[2].aux_state.ctx == null);
    try testing.expectEqual(@as(c_int, 256), dst[2].qsa_hist_rows);
}

test "DiskTier: an inherited QSA history is dropped on extend past the common prefix" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    chunk_share_override = true;
    defer chunk_share_override = null;
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-ext", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520);

    var donor_src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&donor_src);
    const donor_aux = [_]c_int{ 1, 600, 8 };
    const donor_pooled = [_]c_int{ 1, 150, 8 };
    donor_src[2].aux_state = makeArange(s, &donor_aux, 700.0);
    donor_src[2].qsa_pooled = makeArange(s, &donor_pooled, 800.0);
    donor_src[2].qsa_ratio = 4;
    var donor_cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &donor_src, 600, s),
    };
    defer for (&donor_cps) |*cp| cp.deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(&donor_cps, &donor_src, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, &donor_cps, s);

    var heir_src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&heir_src);
    const heir_aux1 = [_]c_int{ 1, 256, 8 };
    const heir_pooled1 = [_]c_int{ 1, 64, 8 };
    heir_src[2].aux_state = makeArange(s, &heir_aux1, 700.0);
    heir_src[2].qsa_pooled = makeArange(s, &heir_pooled1, 800.0);
    heir_src[2].qsa_ratio = 4;
    var heir_cps1 = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &heir_src, 256, s),
    };
    defer for (&heir_cps1) |*cp| cp.deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(&heir_cps1, &heir_src, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, &heir_cps1, s);
    try testing.expect(tier.entries.items[1].inherited_qsa);

    var heir_src2 = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&heir_src2);
    const heir_aux2 = [_]c_int{ 1, 560, 8 };
    const heir_pooled2 = [_]c_int{ 1, 140, 8 };
    heir_src2[2].aux_state = makeArange(s, &heir_aux2, 900.0);
    heir_src2[2].qsa_pooled = makeArange(s, &heir_pooled2, 1000.0);
    heir_src2[2].qsa_ratio = 4;
    var heir_cps2 = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &heir_src2, 256, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &heir_src2, 560, s),
    };
    defer for (&heir_cps2) |*cp| cp.deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(&heir_cps2, &heir_src2, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, &heir_cps2, s);

    const heir = &tier.entries.items[1];
    try testing.expect(!heir.inherited_qsa);
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    const m = tier.bestMatch(&toks.b, false, kv_quant.KVQuantConfig.dense, &.{}).?;
    try testing.expectEqual(@as(u32, 560), try tier.restoreIntoHybrid(&cache2, &dst, m.idx, 560, s));
    try testing.expect(dst[2].aux_state.ctx == null);
    try testing.expectEqual(@as(c_int, 560), dst[2].qsa_hist_rows);
}

test "DiskTier: SSM retention thins the interior, keeping both ends" {
    // Every turn adds an end-of-prompt checkpoint; unbounded, one entry grows
    // without limit. Retention keeps at most SSM_DISK_MAX_PER_ENTRY, thinning
    // the interior (#330): front-thinning end-anchored the survivors.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-retain", 0, 128);
    defer tier.deinit();
    // The span-preserving policy is qwen4_exp's; the tier's default is drop-oldest (below).
    tier.cp_thin = .min_span_recency;
    tier.ssm_max_per_entry = SSM_DISK_MAX_PER_ENTRY;

    // KV covering 0..(N*100) so every checkpoint position is ≤ kv_len.
    const N = SSM_DISK_MAX_PER_ENTRY + 1; // 9 positions, one over the cap
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, N * 100 + 50, 8, 0.0, .float32);
    var tokens: [SSM_DISK_MAX_PER_ENTRY * 100 + 150]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var srcs: [N][3]SSMCacheEntry = undefined;
    for (&srcs, 0..) |*src, i| src.* = buildHybridEntries(s, @floatFromInt((i + 1) * 1000), @floatFromInt((i + 1) * 2000));
    defer for (&srcs) |*src| freeHybridEntries(src);
    var cps: [N]transformer_mod.SSMCheckpoint = undefined;
    for (&cps, 0..) |*cp, i| cp.* = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[i], (i + 1) * 100, s);
    defer for (&cps) |*cp| cp.deinit(testing.allocator);

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    const e = &tier.entries.items[0];
    try testing.expectEqual(@as(usize, SSM_DISK_MAX_PER_ENTRY), e.ssm_positions.len);
    try testing.expectEqual(@as(u32, 100), e.ssm_positions[0]);
    try testing.expectEqual(@as(u32, @intCast(N * 100)), e.ssm_positions[e.ssm_positions.len - 1]);
    try testing.expect(std.mem.indexOfScalar(u32, e.ssm_positions, 200) == null);
    // The dropped position's file is gone.
    const dropped = try std.fmt.allocPrint(testing.allocator, "{s}/fp-retain/e1/s0000200.safetensors", .{base});
    defer testing.allocator.free(dropped);
    try testing.expect(statFile(io, dropped) == null);
    const kept = try std.fmt.allocPrint(testing.allocator, "{s}/fp-retain/e1/s0000100.safetensors", .{base});
    defer testing.allocator.free(kept);
    try testing.expect(statFile(io, kept) != null);
}

test "DiskTier: SSM salvage — one bad file drops that position, all bad drops the entry" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssmsalv", 0, 128);
        defer tier.deinit();
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
        var tokens: [600]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
        var src128 = buildHybridEntries(s, 100.0, 500.0);
        defer freeHybridEntries(&src128);
        var src256 = buildHybridEntries(s, 200.0, 600.0);
        defer freeHybridEntries(&src256);
        var cps = [_]transformer_mod.SSMCheckpoint{
            try transformer_mod.captureSsmCheckpoint(testing.allocator, &src128, 128, s),
            try transformer_mod.captureSsmCheckpoint(testing.allocator, &src256, 256, s),
        };
        defer for (&cps) |*cp| cp.deinit(testing.allocator);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
    }

    // Truncate the pos-256 checkpoint file → that position drops, 128 survives.
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-ssmsalv/e1/s0000256.safetensors", .data = "trunc" });
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-ssmsalv", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    try testing.expectEqual(@as(usize, 1), tier2.entries.items[0].ssm_positions.len);
    try testing.expectEqual(@as(u32, 128), tier2.entries.items[0].ssm_positions[0]);
    // The salvaged KV + surviving checkpoint still restore.
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectEqual(@as(u32, 128), try tier2.restoreIntoHybrid(&cache2, &dst, 0, 128, s));

    // Truncate the LAST surviving checkpoint too → hybrid entry dropped whole
    // (KV without any SSM state is unusable).
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-ssmsalv/e1/s0000128.safetensors", .data = "trunc" });
    var tier3 = try DiskTier.init(testing.allocator, io, base, "fp-ssmsalv", 0, 128);
    defer tier3.deinit();
    try testing.expectEqual(@as(usize, 0), tier3.entryCount());
}

test "DiskTier: SSM checkpoints persist incrementally under the flush byte cap" {
    // The per-flush byte cap covers BOTH chunks and checkpoints so a big 27B
    // turn never stalls the next request. Under a 1-byte cap the entry
    // persists one unit at a time and reports incomplete until KV + every
    // eligible checkpoint have landed.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssmcap", 0, 128);
    defer tier.deinit();
    tier.max_flush_bytes = 1; // one chunk/checkpoint per flush

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var src128 = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src128);
    var src512 = buildHybridEntries(s, 300.0, 700.0);
    defer freeHybridEntries(&src512);
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src128, 128, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src512, 512, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);

    // Drive to completion; it must take multiple flushes and only report
    // complete once BOTH checkpoints are on disk.
    var complete: PersistOutcome = .partial;
    var guard: u32 = 0;
    while (guard < 40) : (guard += 1) {
        complete = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        if (complete == .persisted) break;
    }
    try testing.expectEqual(PersistOutcome.persisted, complete);
    const e = &tier.entries.items[0];
    try testing.expectEqual(@as(u32, 600), e.kv_len);
    try testing.expectEqual(@as(usize, 2), e.ssm_positions.len);
    try testing.expectEqual(@as(u32, 128), e.ssm_positions[0]);
    try testing.expectEqual(@as(u32, 512), e.ssm_positions[1]);

    // The incrementally-persisted checkpoints restore correctly.
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectEqual(@as(u32, 512), try tier.restoreIntoHybrid(&cache2, &dst, 0, 512, s));
    try testing.expectEqual(@as(f32, 300.0), ssmArrVal(dst[0].conv_state, 0, s));
    try testing.expectEqual(@as(f32, 700.0), ssmArrVal(dst[0].ssm_state, 0, s));
}

test "DiskTier: short caches are never persisted" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-skip", 0, 128);
    defer tier.deinit();

    // Below MIN_PERSIST_TOKENS → skipped.
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 128, 8, 0.0, .float32);
    var tokens: [128]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(@as(usize, 0), tier.entryCount());
}

test "DiskTier: v4 spec snapshots round-trip; geometry mismatches decline; v3 restores clean" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-spec", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    // dflash assistant context: 2 layers over the full 600 positions, base 0;
    // MTP committed history: 1 layer, 590 (the deferred-stash lag), base 0.
    var dfl = try KVCache.init(testing.allocator, 2);
    defer dfl.deinit();
    try fillCache(&dfl, s, 2, 600, 8, 3.5, .float32);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 590, 8, 9.5, .float32);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        &.{},
        null,
        .{ .entries = dfl.entries, .step = dfl.step, .config = dfl.config, .base_pos = 0 },
        .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 },
        s,
    );
    try testing.expect(tier.entries.items[0].spec_bytes > 0);

    // Restart shape: a fresh tier over the same root re-reads the spec meta.
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-spec", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    const m = tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, &.{}).?;

    var loaded = tier2.loadSpecSnap(m.idx, .dflash, 2, kv_quant.KVQuantConfig.dense) orelse
        return error.TestExpectedSpecSnap;
    try testing.expectEqual(@as(usize, 0), loaded.base);
    try testing.expectEqual(@as(usize, 600), loaded.snap.step);
    var dfl2 = try KVCache.init(testing.allocator, 2);
    defer dfl2.deinit();
    try dfl2.restore(&loaded.snap);
    loaded.snap.deinit();
    // Exact values, K and V (V = -K in fillCache — a swap can't false-pass).
    const probes = [_][2]u32{ .{ 0, 0 }, .{ 300, 3 }, .{ 599, 7 } };
    for (probes) |p| {
        var li: u32 = 0;
        while (li < 2) : (li += 1) {
            try testing.expectEqual(
                try cacheValueAt(&dfl, li, p[0], p[1], s),
                try cacheValueAt(&dfl2, li, p[0], p[1], s),
            );
            try testing.expectEqual(
                try cacheBufValueAt(&dfl, li, p[0], p[1], s, true),
                try cacheBufValueAt(&dfl2, li, p[0], p[1], s, true),
            );
        }
    }

    var mloaded = tier2.loadSpecSnap(m.idx, .mtp, 1, kv_quant.KVQuantConfig.dense) orelse
        return error.TestExpectedSpecSnap;
    defer mloaded.snap.deinit();
    try testing.expectEqual(@as(usize, 590), mloaded.snap.step);

    // A target the geometry doesn't fit DECLINES (KVCache.restore asserts
    // equal layer counts — the check must fire before it).
    try testing.expect(tier2.loadSpecSnap(m.idx, .dflash, 3, kv_quant.KVQuantConfig.dense) == null);
    try testing.expect(tier2.loadSpecSnap(m.idx, .dflash, 2, kv_quant.KVQuantConfig.affine(8)) == null);
    try testing.expect(tier2.loadSpecSnap(m.idx, .mtp, 1, kv_quant.KVQuantConfig.affine(8)) == null);

    // A commit WITHOUT spec payloads carries none (and, per the supersede
    // rule, would delete a stale sidecar on its own entry).
    var tokens_b: [600]u32 = undefined;
    for (&tokens_b, 0..) |*t, i| t.* = @intCast(i + 900_000);
    _ = try tier2.appendCommit(cache.entries, cache.step, cache.config, &tokens_b, false, null, s);
    const mb = tier2.bestMatch(&tokens_b, false, kv_quant.KVQuantConfig.dense, &.{}).?;
    try testing.expect(tier2.loadSpecSnap(mb.idx, .dflash, 2, kv_quant.KVQuantConfig.dense) == null);

    // v3 entry (written by an older binary): rewrite the manifest to v3 with
    // no spec object — the entry must restore CLEAN, spec-less.
    {
        const e_id = tier2.entries.items[m.idx].id;
        const meta_path = try std.fmt.allocPrint(testing.allocator, "{s}/fp-spec/e{d}/meta.json", .{ base, e_id });
        defer testing.allocator.free(meta_path);
        const content = readFileAlloc(testing.allocator, io, meta_path, 64 * 1024) orelse return error.TestMetaUnreadable;
        defer testing.allocator.free(content);
        const spec_at = std.mem.indexOf(u8, content, ",\"spec\":") orelse return error.TestSpecFieldMissing;
        var rewritten = std.ArrayList(u8).empty;
        defer rewritten.deinit(testing.allocator);
        try rewritten.appendSlice(testing.allocator, content[0..spec_at]);
        try rewritten.append(testing.allocator, '}');
        // The manifest stamps the lowest version that describes the entry.
        _ = std.mem.replace(u8, rewritten.items, "\"v\":6", "\"v\":3", rewritten.items);
        _ = std.mem.replace(u8, rewritten.items, "\"v\":5", "\"v\":3", rewritten.items);
        _ = std.mem.replace(u8, rewritten.items, "\"v\":4", "\"v\":3", rewritten.items);
        const f = try std.Io.Dir.createFileAbsolute(io, meta_path, .{});
        defer f.close(io);
        var wb: [4096]u8 = undefined;
        var fw = f.writer(io, &wb);
        try fw.interface.writeAll(rewritten.items);
        try fw.interface.flush();
    }
    var tier3 = try DiskTier.init(testing.allocator, io, base, "fp-spec", 0, 128);
    defer tier3.deinit();
    try testing.expectEqual(@as(usize, 2), tier3.entryCount());
    const m3 = tier3.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, &.{}).?;
    try testing.expectEqual(@as(u32, 600), m3.usable);
    try testing.expect(tier3.loadSpecSnap(m3.idx, .dflash, 2, kv_quant.KVQuantConfig.dense) == null);
    var cache3 = try KVCache.init(testing.allocator, 2);
    defer cache3.deinit();
    const restored = try tier3.restoreInto(&cache3, m3.idx, s);
    try testing.expectEqual(@as(u32, 600), restored);
}

test "DiskTier: a dense MTP sidecar is rewritten at affine-8 on the next commit" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-mtp-rewrite", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var mtp_dense = try KVCache.init(testing.allocator, 1);
    defer mtp_dense.deinit();
    try fillCache(&mtp_dense, s, 1, 590, 8, 9.5, .float32);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        &.{},
        null,
        null,
        .{ .entries = mtp_dense.entries, .step = mtp_dense.step, .config = mtp_dense.config, .base_pos = 0 },
        s,
    );
    try testing.expectEqual(kv_quant.KVQuantConfig.dense, tier.entries.items[0].spec_mtp.?.quant);
    try testing.expect(tier.loadSpecSnap(0, .mtp, 1, kv_quant.KVQuantConfig.affine(8)) == null);

    const q8 = kv_quant.KVQuantConfig.affine(8);
    var mtp_q = try KVCache.initWithConfig(testing.allocator, 1, q8);
    defer mtp_q.deinit();
    try fillCache(&mtp_q, s, 1, 590, 64, 9.5, .bfloat16);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        &.{},
        null,
        null,
        .{ .entries = mtp_q.entries, .step = mtp_q.step, .config = mtp_q.config, .base_pos = 0 },
        s,
    );
    try testing.expectEqual(q8, tier.entries.items[0].spec_mtp.?.quant);
    var loaded = tier.loadSpecSnap(0, .mtp, 1, q8) orelse return error.TestExpectedSpecSnap;
    defer loaded.snap.deinit();
    try testing.expectEqual(@as(usize, 590), loaded.snap.step);
}

test "DiskTier: a quantized MTP sidecar is rewritten to dense on the next commit" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-mtp-rewrite-dense", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    const q8 = kv_quant.KVQuantConfig.affine(8);
    var mtp_q = try KVCache.initWithConfig(testing.allocator, 1, q8);
    defer mtp_q.deinit();
    try fillCache(&mtp_q, s, 1, 590, 64, 9.5, .bfloat16);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        &.{},
        null,
        null,
        .{ .entries = mtp_q.entries, .step = mtp_q.step, .config = mtp_q.config, .base_pos = 0 },
        s,
    );
    try testing.expectEqual(q8, tier.entries.items[0].spec_mtp.?.quant);
    try testing.expect(tier.loadSpecSnap(0, .mtp, 1, kv_quant.KVQuantConfig.dense) == null);

    var mtp_dense = try KVCache.init(testing.allocator, 1);
    defer mtp_dense.deinit();
    try fillCache(&mtp_dense, s, 1, 590, 8, 9.5, .float32);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        &.{},
        null,
        null,
        .{ .entries = mtp_dense.entries, .step = mtp_dense.step, .config = mtp_dense.config, .base_pos = 0 },
        s,
    );
    try testing.expectEqual(kv_quant.KVQuantConfig.dense, tier.entries.items[0].spec_mtp.?.quant);
    var loaded = tier.loadSpecSnap(0, .mtp, 1, kv_quant.KVQuantConfig.dense) orelse return error.TestExpectedSpecSnap;
    defer loaded.snap.deinit();
    try testing.expectEqual(@as(usize, 590), loaded.snap.step);
}

test "modelFingerprint: stable per path, rolls with config.json changes" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    try tmp.dir.createDirPath(io, "model-a");
    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/config.json", .data = "{\"model_type\":\"x\"}" });
    const dir_a = try std.fmt.allocPrint(testing.allocator, "{s}/model-a", .{base});
    defer testing.allocator.free(dir_a);

    const fp1 = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp1);
    const fp2 = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp2);
    try testing.expectEqualStrings(fp1, fp2);
    try testing.expectEqual(@as(usize, 16), fp1.len);

    // Rewriting config.json (re-download / re-quant) rolls the fingerprint.
    std.Io.sleep(io, .fromMilliseconds(20), .real) catch {};
    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/config.json", .data = "{\"model_type\":\"y\",\"pad\":1}" });
    const fp3 = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp3);
    try testing.expect(!std.mem.eql(u8, fp1, fp3));

    try testing.expectError(error.BadModelDir, modelFingerprint(testing.allocator, io, ""));
    try testing.expectError(error.BadModelDir, modelFingerprint(testing.allocator, io, "rel/path"));
}

// Bar: a checkpoint rewritten in place under the same path (an RL trainer's hot
// weight reload) rolls the SSD root, so entries the old weights computed can
// never restore into the new weights — while a re-read of untouched files keeps it.
test "modelFingerprint: rolls when a weight shard is rewritten in place" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    try tmp.dir.createDirPath(io, "model-a");
    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/config.json", .data = "{\"model_type\":\"x\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/model-00001-of-00002.safetensors", .data = "aaaa" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/model-00002-of-00002.safetensors", .data = "bbbb" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/tokenizer.json", .data = "{}" });
    const dir_a = try std.fmt.allocPrint(testing.allocator, "{s}/model-a", .{base});
    defer testing.allocator.free(dir_a);

    const fp1 = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp1);
    // An untouched set keeps its root, and a non-weight file is not the weights.
    const fp_again = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp_again);
    try testing.expectEqualStrings(fp1, fp_again);
    std.Io.sleep(io, .fromMilliseconds(20), .real) catch {};
    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/tokenizer.json", .data = "{\"x\":1}" });
    const fp_tok = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp_tok);
    try testing.expectEqualStrings(fp1, fp_tok);

    // A new checkpoint at the same path — same config, same shard names, new bytes.
    std.Io.sleep(io, .fromMilliseconds(20), .real) catch {};
    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/model-00002-of-00002.safetensors", .data = "cccc" });
    const fp2 = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp2);
    try testing.expect(!std.mem.eql(u8, fp1, fp2));

    // A GGUF set reloads the same way.
    std.Io.sleep(io, .fromMilliseconds(20), .real) catch {};
    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/pack.gguf", .data = "zz" });
    const fp3 = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp3);
    try testing.expect(!std.mem.eql(u8, fp2, fp3));
}

// Bar: a Nemotron-H SSD root written before its keys became NoPE is never
// restored, and every other arch keeps its existing root.
test "modelFingerprint: the Nemotron-H NoPE layout gets its own SSD root" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    try tmp.dir.createDirPath(io, "m");
    try tmp.dir.writeFile(io, .{ .sub_path = "m/config.json", .data = "{}" });
    const dir = try std.fmt.allocPrint(testing.allocator, "{s}/m", .{base});
    defer testing.allocator.free(dir);

    const nemo = try model.parseConfigFromJson(testing.allocator,
        \\{"model_type": "nemotron_h", "hidden_size": 64, "num_hidden_layers": 2,
        \\ "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
        \\ "vocab_size": 16, "layers_block_type": ["mamba", "attention"]}
    );
    const qwen = try model.parseConfigFromJson(testing.allocator,
        \\{"model_type": "qwen3", "hidden_size": 64, "num_hidden_layers": 2,
        \\ "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "vocab_size": 16}
    );
    const old = try modelFingerprint(testing.allocator, io, dir);
    defer testing.allocator.free(old);
    const fp_nemo = try modelFingerprintWithLayout(testing.allocator, io, dir, nemo.cacheLayoutNamespace(), null);
    defer testing.allocator.free(fp_nemo);
    const fp_qwen = try modelFingerprintWithLayout(testing.allocator, io, dir, qwen.cacheLayoutNamespace(), null);
    defer testing.allocator.free(fp_qwen);
    try testing.expect(!std.mem.eql(u8, old, fp_nemo));
    try testing.expectEqualStrings(old, fp_qwen);
}

// Bar: a load whose prompts went through the int8 prefill never shares a root with the fp prefill's, with or
// without another layout marker, and int8 off keeps the root it had.
test "modelFingerprint: an int8 prefill gets its own SSD root" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    try tmp.dir.createDirPath(io, "m");
    try tmp.dir.writeFile(io, .{ .sub_path = "m/config.json", .data = "{}" });
    const dir = try std.fmt.allocPrint(testing.allocator, "{s}/m", .{base});
    defer testing.allocator.free(dir);

    var fps: [8][]u8 = undefined;
    var n: usize = 0;
    defer for (fps[0..n]) |f| testing.allocator.free(f);
    for ([_]?[]const u8{ null, "scaled-rope-v1" }) |layout| for (std.enums.values(PrefillMode)) |int8| {
        var nb: [64]u8 = undefined;
        fps[n] = try modelFingerprintWithLayout(testing.allocator, io, dir, try int8PrefillNamespace(&nb, layout, int8), null);
        n += 1;
    };
    const old = try modelFingerprint(testing.allocator, io, dir);
    defer testing.allocator.free(old);
    try testing.expectEqualStrings(old, fps[0]);
    for (fps, 0..) |a, i| for (fps[i + 1 ..]) |b| try testing.expect(!std.mem.eql(u8, a, b));
}

/// A qwen4_exp pack with three GatedDeltaNet layers (Hv 2 over Dk = Dv = 4, conv 3 x 16) and one attention layer.
const QWEN4_TINY_GDN =
    \\{"model_type": "qwen4_exp", "text_config": {"hidden_size": 64, "num_hidden_layers": 4,
    \\ "full_attention_interval": 4, "ple_layer_ids": [1], "linear_num_key_heads": 1,
    \\ "linear_num_value_heads": 2, "linear_key_head_dim": 4, "linear_value_head_dim": 4,
    \\ "mamba_ssm_dtype": "float32"}}
;

// Bar: a qwen4_exp root written while its GatedDeltaNet state was bf16 never restores into the f32
// one, and MLX_SERVE_GDN_STATE_F32=0 keeps the historical root.
test "modelFingerprint: a qwen4_exp f32 GatedDeltaNet state gets its own SSD root" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    try tmp.dir.createDirPath(io, "m");
    try tmp.dir.writeFile(io, .{ .sub_path = "m/config.json", .data = "{}" });
    const dir = try std.fmt.allocPrint(testing.allocator, "{s}/m", .{base});
    defer testing.allocator.free(dir);

    const q4 = try model.parseConfigFromJson(testing.allocator, QWEN4_TINY_GDN);
    const old = try modelFingerprint(testing.allocator, io, dir);
    defer testing.allocator.free(old);
    const fp = try modelFingerprintWithLayout(testing.allocator, io, dir, q4.cacheLayoutNamespace(), null);
    defer testing.allocator.free(fp);
    try testing.expect(!std.mem.eql(u8, old, fp));
    model.gdn_state_f32_override = false;
    defer model.gdn_state_f32_override = null;
    const q4_bf16 = try model.parseConfigFromJson(testing.allocator, QWEN4_TINY_GDN);
    const fp_bf16 = try modelFingerprintWithLayout(testing.allocator, io, dir, q4_bf16.cacheLayoutNamespace(), null);
    defer testing.allocator.free(fp_bf16);
    try testing.expectEqualStrings(old, fp_bf16);
}

test "modelFingerprint: rolls with --config-overrides" {
    defer model.setConfigOverrides(null);
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    try tmp.dir.createDirPath(io, "model-a");
    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/config.json", .data = "{\"model_type\":\"x\"}" });
    const dir_a = try std.fmt.allocPrint(testing.allocator, "{s}/model-a", .{base});
    defer testing.allocator.free(dir_a);

    model.setConfigOverrides(null);
    const fp_none = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp_none);

    const yarn = "{\"text_config\":{\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4.0}}}";
    model.setConfigOverrides(yarn);
    const fp_over = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp_over);
    try testing.expectEqual(@as(usize, 16), fp_over.len);
    try testing.expect(!std.mem.eql(u8, fp_none, fp_over));

    model.setConfigOverrides(yarn);
    const fp_again = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp_again);
    try testing.expectEqualStrings(fp_over, fp_again);

    // Raw-bytes pin: a whitespace-different spelling of the same JSON is a
    // different fingerprint (canonicalizing would hide a YaRN boot restoring
    // an unscaled SSD prefix if the override was re-spelled).
    const yarn_ws = "{\"text_config\": {\"rope_parameters\": {\"rope_type\": \"yarn\", \"factor\": 4.0}}}";
    model.setConfigOverrides(yarn_ws);
    const fp_ws = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(fp_ws);
    try testing.expect(!std.mem.eql(u8, fp_over, fp_ws));
}

// Bar: the YaRN a load got from `model-settings.json` rolls the root just like the flag's. The document is the
// one the load parsed (`ModelConfig.config_overrides_applied`), never re-read here: an edit landing mid-load must
// not file this cache under the rope the parse did not use.
test "modelFingerprint: rolls with the model's own config_overrides" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    try tmp.dir.createDirPath(io, "model-a");
    try tmp.dir.writeFile(io, .{ .sub_path = "model-a/config.json", .data = "{\"model_type\":\"x\"}" });
    const dir_a = try std.fmt.allocPrint(testing.allocator, "{s}/model-a", .{base});
    defer testing.allocator.free(dir_a);

    const yarn = "{\"text_config\":{\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4.0}}}";
    const none = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(none);
    const four = try modelFingerprintWithLayout(testing.allocator, io, dir_a, null, yarn);
    defer testing.allocator.free(four);
    const four_again = try modelFingerprintWithLayout(testing.allocator, io, dir_a, null, yarn);
    defer testing.allocator.free(four_again);
    try testing.expect(!std.mem.eql(u8, none, four));
    try testing.expectEqualStrings(four, four_again);

    // Another factor is another cache; the flag alone still moves the root on its own.
    const two = try modelFingerprintWithLayout(testing.allocator, io, dir_a, null, "{\"text_config\":{\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":2.0}}}");
    defer testing.allocator.free(two);
    try testing.expect(!std.mem.eql(u8, four, two));
    defer model.setConfigOverrides(null);
    model.setConfigOverrides(yarn);
    const by_flag = try modelFingerprint(testing.allocator, io, dir_a);
    defer testing.allocator.free(by_flag);
    try testing.expect(!std.mem.eql(u8, none, by_flag));
}

test "spec meta json: the v5 head half round-trips and a v4 record parses without one" {
    var w = std.ArrayList(u8).empty;
    defer w.deinit(testing.allocator);
    const sm: SpecMeta = .{
        .base = 62_000,
        .step = 700,
        .layers = 1,
        .quant = kv_quant.KVQuantConfig.dense,
        .head = .{ .pos_base = 1, .ratio = 4, .pooled = true },
    };
    try writeSpecMetaJson(testing.allocator, &w, "mtp", sm);
    const rec = try std.fmt.allocPrint(testing.allocator, "{{\"bytes\":1{s}}}", .{w.items});
    defer testing.allocator.free(rec);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, rec, .{});
    defer parsed.deinit();
    const back = parseSpecMeta(parsed.value.object, "mtp") orelse return error.TestUnexpectedResult;
    try testing.expectEqual(sm.base, back.base);
    try testing.expectEqual(sm.step, back.step);
    const h = back.head orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(i32, 1), h.pos_base);
    try testing.expectEqual(@as(i32, 4), h.ratio);
    try testing.expect(h.pooled);

    // A v4-shaped record (no "head") parses, with the head half absent.
    const v4 = "{\"mtp\":{\"base\":5,\"step\":9,\"layers\":1,\"scheme\":\"off\",\"bits\":0,\"group_size\":0}}";
    var p4 = try std.json.parseFromSlice(std.json.Value, testing.allocator, v4, .{});
    defer p4.deinit();
    const old = parseSpecMeta(p4.value.object, "mtp") orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u64, 5), old.base);
    try testing.expectEqual(@as(?SpecHeadMeta, null), old.head);
}

test "DiskTier: the qwen4 MTP head's QSA half round-trips exactly; a head-less sidecar declines the head only" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-head", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 600, 8, 9.5, .float32);

    var aux_src: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    defer {
        _ = mlx.mlx_array_free(aux_src.conv_state);
        _ = mlx.mlx_array_free(aux_src.ssm_state);
        transformer_mod.ssmFreeQsaState(&aux_src);
    }
    aux_src.aux_state = try filledArray(&[_]c_int{ 1, 600, 8 }, 4.25, s);
    aux_src.qsa_pooled = try filledArray(&[_]c_int{ 1, 150, 8 }, -1.75, s);
    aux_src.qsa_ratio = 4;
    var head_snap = transformer_mod.ssmSnapshot(&aux_src);
    defer transformer_mod.ssmSnapshotDeinit(&head_snap);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        &.{},
        null,
        null,
        .{
            .entries = mtp.entries,
            .step = mtp.step,
            .config = mtp.config,
            .base_pos = 0,
            .head_aux = &head_snap,
            .head_pos_base = 1,
        },
        s,
    );

    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-head", 0, 128);
    defer tier2.deinit();
    const m = tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, &.{}).?;
    var loaded = tier2.loadSpecSnap(m.idx, .mtp, 1, kv_quant.KVQuantConfig.dense) orelse
        return error.TestExpectedSpecSnap;
    defer loaded.snap.deinit();
    try testing.expectEqual(@as(usize, 600), loaded.snap.step);
    var back = loaded.head_aux orelse return error.TestExpectedHeadSnap;
    defer transformer_mod.ssmSnapshotDeinit(&back);
    try testing.expectEqual(@as(c_int, 1), loaded.head_pos_base);
    try testing.expectEqual(@as(c_int, 4), back.qsa_ratio);
    try testing.expectEqual(@as(c_int, 600), mlx.getShape(back.aux_state)[1]);
    try testing.expectEqual(@as(c_int, 150), mlx.getShape(back.qsa_pooled)[1]);
    try testing.expectEqual(@as(f32, 4.25), ssmArrVal(back.aux_state, 0, s));
    try testing.expectEqual(@as(f32, -1.75), ssmArrVal(back.qsa_pooled, 0, s));

    // Second entry, MTP history but no head: KV half loads, head half absent (a pre-v5 sidecar).
    var tokens_b: [600]u32 = undefined;
    for (&tokens_b, 0..) |*t, i| t.* = @intCast(i + 700_000);
    _ = try tier2.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens_b,
        false,
        &.{},
        null,
        null,
        .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 },
        s,
    );
    const mb = tier2.bestMatch(&tokens_b, false, kv_quant.KVQuantConfig.dense, &.{}).?;
    var kv_only = tier2.loadSpecSnap(mb.idx, .mtp, 1, kv_quant.KVQuantConfig.dense) orelse
        return error.TestExpectedSpecSnap;
    defer kv_only.snap.deinit();
    try testing.expectEqual(@as(usize, 600), kv_only.snap.step);
    try testing.expect(kv_only.head_aux == null);
}

test "DiskTier: a head snap with no raw-history tensor drops the head half and arms no MLX latch" {
    // Bar: a pooled-only head (qsa_rows > 0, empty `aux_state`) writes no `h.aux` and leaves the latch clear.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-noraw", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 600, 8, 9.5, .float32);

    var aux_src: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    defer {
        _ = mlx.mlx_array_free(aux_src.conv_state);
        _ = mlx.mlx_array_free(aux_src.ssm_state);
        transformer_mod.ssmFreeQsaState(&aux_src);
    }
    aux_src.qsa_pooled = try filledArray(&[_]c_int{ 1, 150, 8 }, -1.75, s);
    aux_src.qsa_ratio = 4;
    aux_src.qsa_hist_rows = 600;
    var head_snap = transformer_mod.ssmSnapshot(&aux_src);
    defer transformer_mod.ssmSnapshotDeinit(&head_snap);
    try testing.expect(head_snap.aux_state.ctx == null);
    try testing.expectEqual(@as(c_int, 600), head_snap.qsa_rows);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 31);
    try testing.expect(!mlx.errorPending());
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        &.{},
        null,
        null,
        .{
            .entries = mtp.entries,
            .step = mtp.step,
            .config = mtp.config,
            .base_pos = 0,
            .head_aux = &head_snap,
            .head_pos_base = 1,
        },
        s,
    );
    try testing.expect(!mlx.errorPending());

    // A pooled bank without its raw history is not restorable: KV half only, head declined.
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-noraw", 0, 128);
    defer tier2.deinit();
    const m = tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, &.{}).?;
    var loaded = tier2.loadSpecSnap(m.idx, .mtp, 1, kv_quant.KVQuantConfig.dense) orelse
        return error.TestExpectedSpecSnap;
    defer loaded.snap.deinit();
    try testing.expectEqual(@as(usize, 600), loaded.snap.step);
    try testing.expect(loaded.head_aux == null);

    // A pooled-only head cannot replace an existing raw history during a carry upgrade.
    var stored = tier2.entries.items[m.idx];
    stored.spec_mtp.?.head = .{ .pos_base = 1, .ratio = 4, .pooled = true, .rows = 600 };
    const tail = try filledArray(&.{ 1, 1, 8 }, 1.0, s);
    defer _ = mlx.mlx_array_free(tail);
    try testing.expect(!DiskTier.specWorkPending(&stored, null, .{
        .entries = mtp.entries,
        .step = mtp.step,
        .config = mtp.config,
        .base_pos = 0,
        .tail_hidden = tail,
        .head_aux = &head_snap,
    }));
}

test "DiskTier: a swallowed commit failure drops the latch it raised and keeps a foreign one" {
    // Bar: the appendCommit funnel's errdefer removes only the error THIS call raised.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-funnel", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);

    var src = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src);
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 128, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 31);

    // Arm a LATCHING fault at the N-th checked op after this line; the commit
    // must reach it (fired) and its errdefer must clear the latched message.
    mlx.armLatchingFaultForTest(3);
    try testing.expectError(error.MlxError, tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s));
    const fired_own = mlx.latchingFaultFiredForTest();
    const pending_own = mlx.errorPending();
    mlx.armLatchingFaultForTest(0);
    try testing.expect(fired_own);
    try testing.expect(!pending_own);

    // A foreign latch predates the call and must survive it untouched.
    mlx.latchErrorForTest("foreign pre-existing error");
    mlx.armLatchingFaultForTest(3);
    _ = tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s) catch {};
    const fired_foreign = mlx.latchingFaultFiredForTest();
    mlx.armLatchingFaultForTest(0);
    try testing.expect(fired_foreign);
    var msg: [512]u8 = undefined;
    try testing.expectEqualStrings("foreign pre-existing error", mlx.takeError(&msg).?);
}

test "DiskTier: a raise anywhere in appendCommit frees its owned results exactly once" {
    // Bar: the fault sweep reaches the QSA history write; a double free aborts under the testing allocator.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-exits", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const aux_shape = [_]c_int{ 1, 256, 8 };
    const pooled_shape = [_]c_int{ 1, 64, 8 };
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 128, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(&cps, &src, s);

    var k: u64 = 1;
    while (true) : (k += 1) {
        mlx.fault.arm(k);
        const r = tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        mlx.fault.disarm();
        if (!mlx.fault.didFire()) {
            _ = try r;
            break;
        }
        try testing.expectError(error.MlxError, r);
        tier.invalidateAll();
    }
    try testing.expect(k > 1);
}

test "DiskTier: MTP head QSA half round-trips a ring plus logical rows" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-head-ring", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 64, 8, 9.5, .float32);

    var aux_src: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    defer {
        _ = mlx.mlx_array_free(aux_src.conv_state);
        _ = mlx.mlx_array_free(aux_src.ssm_state);
        transformer_mod.ssmFreeQsaState(&aux_src);
    }
    aux_src.aux_state = try filledArray(&[_]c_int{ 1, transformer_mod.QSA_RING_ROWS, 8 }, 4.25, s);
    aux_src.qsa_pooled = try filledArray(&[_]c_int{ 1, 16, 8 }, -1.75, s);
    aux_src.qsa_ratio = 4;
    aux_src.qsa_hist_rows = 64;
    var head_snap = transformer_mod.ssmSnapshot(&aux_src);
    defer transformer_mod.ssmSnapshotDeinit(&head_snap);
    try testing.expectEqual(@as(c_int, 64), head_snap.qsa_rows);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        &.{},
        null,
        null,
        .{
            .entries = mtp.entries,
            .step = mtp.step,
            .config = mtp.config,
            .base_pos = 0,
            .head_aux = &head_snap,
            .head_pos_base = 1,
        },
        s,
    );

    const m = tier.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, &.{}).?;
    var loaded = tier.loadSpecSnap(m.idx, .mtp, 1, kv_quant.KVQuantConfig.dense) orelse
        return error.TestExpectedSpecSnap;
    defer loaded.snap.deinit();
    var back = loaded.head_aux orelse return error.TestExpectedHeadSnap;
    defer transformer_mod.ssmSnapshotDeinit(&back);
    try testing.expectEqual(@as(c_int, 64), back.qsa_rows);
    try testing.expectEqual(transformer_mod.QSA_RING_ROWS, mlx.getShape(back.aux_state)[1]);
    try testing.expectEqual(@as(c_int, 16), mlx.getShape(back.qsa_pooled)[1]);
}

test "DiskTier: v8 persists the head's checkpoint leftovers; a sidecar without them loads blind" {
    // The ring on disk is 32 rows and a warm clamp lands a whole generated tail below it, so
    // the leftovers the trunk's checkpoints marked have to survive the round trip — including
    // the meta.json parse a restart reads them back through.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-head-marks", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 64, 8, 9.5, .float32);

    var aux_src: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    defer {
        _ = mlx.mlx_array_free(aux_src.conv_state);
        _ = mlx.mlx_array_free(aux_src.ssm_state);
        transformer_mod.ssmFreeQsaState(&aux_src);
    }
    aux_src.aux_state = try filledArray(&[_]c_int{ 1, transformer_mod.QSA_RING_ROWS, 8 }, 4.25, s);
    aux_src.qsa_pooled = try filledArray(&[_]c_int{ 1, 16, 8 }, -1.75, s);
    aux_src.qsa_ratio = 4;
    aux_src.qsa_hist_rows = 64;
    var head_snap = transformer_mod.ssmSnapshot(&aux_src);
    defer transformer_mod.ssmSnapshotDeinit(&head_snap);

    // Two trunk checkpoint positions, both mid-block.
    var marks: transformer_mod.QsaHeadMarkSet = .{};
    defer marks.deinit();
    marks.put(26, try filledArray(&[_]c_int{ 1, 2, 8 }, 7.5, s));
    marks.put(46, try filledArray(&[_]c_int{ 1, 2, 8 }, -3.25, s));

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        &.{},
        null,
        null,
        .{
            .entries = mtp.entries,
            .step = mtp.step,
            .config = mtp.config,
            .base_pos = 0,
            .head_aux = &head_snap,
            .head_pos_base = 1,
            .head_marks = marks.slice(),
        },
        s,
    );

    // A restart: the positions come back through meta.json, the rows through the sidecar.
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-head-marks", 0, 128);
    defer tier2.deinit();
    const m = tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, &.{}).?;
    try testing.expectEqual(@as(u8, 8), DiskTier.metaVersionFor(tier2.entries.items[m.idx]));
    var loaded = tier2.loadSpecSnap(m.idx, .mtp, 1, kv_quant.KVQuantConfig.dense) orelse
        return error.TestExpectedSpecSnap;
    defer loaded.snap.deinit();
    var back = loaded.head_aux orelse return error.TestExpectedHeadSnap;
    defer transformer_mod.ssmSnapshotDeinit(&back);
    var back_marks = loaded.head_marks;
    defer back_marks.deinit();
    try testing.expectEqual(@as(usize, 2), back_marks.len);
    const lv26 = back_marks.find(26) orelse return error.TestExpectedHeadMark;
    const lv46 = back_marks.find(46) orelse return error.TestExpectedHeadMark;
    try testing.expectEqual(@as(c_int, 2), mlx.getShape(lv26)[1]);
    try testing.expectEqual(@as(f32, 7.5), ssmArrVal(lv26, 0, s));
    try testing.expectEqual(@as(f32, -3.25), ssmArrVal(lv46, 0, s));

    // A v5..v7 sidecar carries none: the head still restores, and clamps as it does today.
    var tokens_b: [600]u32 = undefined;
    for (&tokens_b, 0..) |*t, i| t.* = @intCast(i + 700_000);
    _ = try tier2.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens_b,
        false,
        &.{},
        null,
        null,
        .{
            .entries = mtp.entries,
            .step = mtp.step,
            .config = mtp.config,
            .base_pos = 0,
            .head_aux = &head_snap,
            .head_pos_base = 1,
        },
        s,
    );
    const mb = tier2.bestMatch(&tokens_b, false, kv_quant.KVQuantConfig.dense, &.{}).?;
    try testing.expectEqual(@as(u8, 5), DiskTier.metaVersionFor(tier2.entries.items[mb.idx]));
    var no_marks = tier2.loadSpecSnap(mb.idx, .mtp, 1, kv_quant.KVQuantConfig.dense) orelse
        return error.TestExpectedSpecSnap;
    defer no_marks.snap.deinit();
    var nb = no_marks.head_aux orelse return error.TestExpectedHeadSnap;
    defer transformer_mod.ssmSnapshotDeinit(&nb);
    try testing.expectEqual(@as(usize, 0), no_marks.head_marks.len);
}

test "DiskTier: SSD-first writes a checkpoint beside the chunk that closes it" {
    // Checkpoints ride outside the per-flush byte budget, so the first flush of a long hybrid
    // entry already restores; without it (arm B) the entry carries KV with no recurrent state.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var src128 = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src128);
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src128, 128, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);

    // Arm A: SSD-first. One flush, one chunk, and its checkpoint.
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssdfirst-cp", 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        tier.max_flush_bytes = 1; // bound the flush to one chunk

        const complete = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        try testing.expectEqual(PersistOutcome.partial, complete); // KV is still partial
        const e = &tier.entries.items[0];
        try testing.expectEqual(@as(u32, 128), e.kv_len);
        try testing.expectEqual(@as(usize, 1), e.ssm_positions.len);
        try testing.expectEqual(@as(u32, 128), e.ssm_positions[0]);

        var cache2 = try KVCache.init(testing.allocator, 3);
        defer cache2.deinit();
        var dst: [3]SSMCacheEntry = .{
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        };
        defer freeHybridEntries(&dst);
        try testing.expectEqual(@as(u32, 128), try tier.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
        try testing.expectEqual(@as(f32, 100.0), ssmArrVal(dst[0].conv_state, 0, s));
    }

    // Arm B: the chunk eats the budget, no checkpoint.
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-legacy-cp", 0, 128);
        defer tier.deinit();
        tier.max_flush_bytes = 1;

        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        const e = &tier.entries.items[0];
        try testing.expectEqual(@as(u32, 128), e.kv_len);
        try testing.expectEqual(@as(usize, 0), e.ssm_positions.len);
    }
}

test "DiskTier: an SSM checkpoint STAGES through the writer — no filesystem write on the inference thread" {
    // The checkpoint file is staged through the writer, before the meta.json that indexes it,
    // and the staged bytes are a real safetensors image (a fresh tier reads them back with
    // their `__metadata__`).
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32); // >= MIN_PERSIST_TOKENS
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // A checkpoint with every optional part qwen4_exp carries.
    var src128 = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src128);
    const aux_shape = [_]c_int{ 1, 128, 4 };
    const pooled_shape = [_]c_int{ 1, 32, 4 };
    src128[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src128[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src128[2].qsa_ratio = 4;
    src128[1].ple_prev = .{ 42, 43, 0, 0, 0, 0, 0, 0 };
    src128[1].ple_prev_valid = true;
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src128, 128, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(&cps, &src128, s);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssd-cpstage", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    tier.enableBackgroundWriter();
    try testing.expect(tier.writer != null);
    tier.writer.?.setPaused(true);
    defer tier.writer.?.setPaused(false);

    try testing.expectEqual(
        PersistOutcome.persisted,
        try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s),
    );
    try testing.expectEqual(@as(usize, 1), tier.entries.items[0].ssm_positions.len);
    try testing.expectEqual(@as(u32, 128), tier.entries.items[0].ssm_positions[0]);

    // Bar 1: the checkpoint file is not on disk; the commit returned without writing it.
    try testing.expectError(
        error.FileNotFound,
        tmp.dir.statFile(io, "fp-ssd-cpstage/e1/s0000128.safetensors", .{}),
    );
    try testing.expectEqual(@as(u64, 0), tier.writer.?.filesWritten());
    try testing.expect(tier.entries.items[0].ssm_bytes[0] > 0);

    // Bar 2: staged before meta.json.
    var paths = std.ArrayList([]const u8).empty;
    defer {
        for (paths.items) |pp| testing.allocator.free(pp);
        paths.deinit(testing.allocator);
    }
    try tier.writer.?.stagedPaths(&paths, testing.allocator);
    const cp_at = for (paths.items, 0..) |pp, i| {
        if (std.mem.endsWith(u8, pp, "/s0000128.safetensors")) break i;
    } else return error.CheckpointNotStaged;
    const meta_at = for (paths.items, 0..) |pp, i| {
        if (std.mem.endsWith(u8, pp, "/meta.json")) break i;
    } else return error.MetaNotStaged;
    try testing.expect(cp_at < meta_at);

    tier.writer.?.setPaused(false);
    tier.drainWriter();
    const st = try tmp.dir.statFile(io, "fp-ssd-cpstage/e1/s0000128.safetensors", .{});
    try testing.expectEqual(tier.entries.items[0].ssm_bytes[0], st.size);

    // Bar 3: a fresh tier reads the hand-rolled image back, `__metadata__` included.
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-ssd-cpstage", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectEqual(@as(u32, 128), try tier2.restoreIntoHybrid(&cache2, &dst, 0, 128, s));
    try testing.expectEqual(@as(f32, 100.0), ssmArrVal(dst[0].conv_state, 0, s));
    try testing.expectEqual(@as(f32, 500.0), ssmArrVal(dst[0].ssm_state, 0, s));
    try testing.expect(dst[2].aux_state.ctx == null);
    try testing.expectEqual(@as(c_int, 128), dst[2].qsa_hist_rows);
    try testing.expectEqual(@as(f32, 800.0 + 11.0), ssmArrVal(dst[2].qsa_pooled, 11, s));
    try testing.expectEqual(@as(c_int, 4), dst[2].qsa_ratio);
    try testing.expect(dst[1].ple_prev_valid and dst[1].ple_prev[0] == 42 and dst[1].ple_prev[1] == 43);
    try testing.expectEqual(
        try cacheValueAt(&cache, 0, 127, 3, s),
        try cacheValueAt(&cache2, 0, 127, 3, s),
    );
}

test "DiskTier: the staged encoder carries __metadata__, and refuses a value it cannot escape" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-meta", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 128, 8, 0.0, .float32);

    var list = std.ArrayList(DiskTier.NamedTensor).empty;
    defer tier.freeNamed(&list);
    try tier.appendSlice(&list, 0, "k", try DiskTier.sliceRows(cache.entries[0].keys, 0, 128, s));

    const meta = [_]DiskTier.MetaPair{
        .{ .key = "layers", .value = "3" },
        .{ .key = "init", .value = "0,1,2" },
        .{ .key = "qsa_ratio", .value = "4" },
    };
    const bytes = try tier.serializeSafetensors(list.items, &meta, s);
    defer testing.allocator.free(bytes);

    try tmp.dir.writeFile(io, .{ .sub_path = "meta-probe.safetensors", .data = bytes });
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/meta-probe.safetensors\x00", .{base});
    defer testing.allocator.free(path);

    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    var tensor_map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(tensor_map);
    var meta_map = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta_map);
    try mlx.check(mlx.mlx_load_safetensors(&tensor_map, &meta_map, @ptrCast(path.ptr), cpu));
    inline for (.{ .{ "layers", "3" }, .{ "init", "0,1,2" }, .{ "qsa_ratio", "4" } }) |kv| {
        var got: [*:0]const u8 = undefined;
        try testing.expectEqual(@as(c_int, 0), mlx.mlx_map_string_to_string_get(&got, meta_map, kv[0]));
        try testing.expectEqualStrings(kv[1], std.mem.span(got));
    }
    var back = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(back);
    try testing.expectEqual(@as(c_int, 0), mlx.mlx_map_string_to_array_get(&back, tensor_map, "l0.k"));

    // A value with a quote would produce a header mlx cannot parse.
    const bad = [_]DiskTier.MetaPair{.{ .key = "init", .value = "0\",\"x" }};
    try testing.expectError(error.DiskCacheBadMetadata, tier.encodeSafetensors(list.items, &bad));
}

test "DiskTier: SSD-first stages the flush off-thread and indexes LAST" {
    // The commit returns with the whole entry still staged, and meta.json is submitted after
    // every chunk so the FIFO lands it last.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssd-writer", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    tier.enableBackgroundWriter();
    try testing.expect(tier.writer != null);
    try testing.expectEqual(SSD_FIRST_READBACK_BYTES, tier.max_flush_bytes);
    tier.writer.?.setPaused(true);
    defer tier.writer.?.setPaused(false);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 640, 8, 0.0, .float32);
    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const complete = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(PersistOutcome.persisted, complete);
    try testing.expect(tier.writer.?.pendingBytes() > 0);
    try testing.expectEqual(@as(u64, 0), tier.writer.?.filesWritten());
    try testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "fp-ssd-writer/e1/meta.json", .{}));

    var paths = std.ArrayList([]const u8).empty;
    defer {
        for (paths.items) |p| testing.allocator.free(p);
        paths.deinit(testing.allocator);
    }
    try tier.writer.?.stagedPaths(&paths, testing.allocator);
    try testing.expectEqual(@as(usize, 6), paths.items.len); // 5 chunks + meta
    for (paths.items[0 .. paths.items.len - 1]) |p| {
        try testing.expect(std.mem.indexOf(u8, p, "/c0000") != null);
    }
    try testing.expect(std.mem.endsWith(u8, paths.items[paths.items.len - 1], "/meta.json"));

    tier.writer.?.setPaused(false);
    tier.drainWriter();
    try testing.expectEqual(@as(u64, 6), tier.writer.?.filesWritten());

    // The staged bytes are a real safetensors image: a fresh tier restores it.
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-ssd-writer", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    try testing.expectEqual(@as(u32, 640), try tier2.restoreInto(&cache2, 0, s));
    for ([_]u32{ 0, 1, 2 }) |li| {
        for ([_]u32{ 0, 127, 128, 511, 639 }) |pos| {
            try testing.expectEqual(
                try cacheValueAt(&cache, li, pos, 3, s),
                try cacheValueAt(&cache2, li, pos, 3, s),
            );
        }
    }
}

test "DiskTier: SSD-first write-through extends without rewriting a persisted chunk" {
    // Write-through: a killed prefill leaves a restorable chunk-aligned prefix, and a persisted
    // chunk is never rewritten.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssd-wt", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    tier.enableBackgroundWriter();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    var tokens: [768]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Chunk boundary 1: positions [0, 640) forwarded (5 chunks of 128).
    try fillCache(&cache, s, 2, 640, 8, 0.0, .float32);
    var src640 = buildHybridEntries(s, 11.0, 22.0);
    defer freeHybridEntries(&src640);
    var cps640 = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src640, 640, s),
    };
    defer for (&cps640) |*cp| cp.deinit(testing.allocator);
    _ = try tier.appendCommit(cache.entries, 640, cache.config, tokens[0..640], false, &cps640, s);
    tier.drainWriter();
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(@as(u32, 640), tier.entries.items[0].kv_len);
    {
        var c2 = try KVCache.init(testing.allocator, 2);
        defer c2.deinit();
        var dst: [3]SSMCacheEntry = .{
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
            .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        };
        defer freeHybridEntries(&dst);
        try testing.expectEqual(@as(u32, 640), try tier.restoreIntoHybrid(&c2, &dst, 0, 640, s));
    }
    tier.drainWriter(); // the restore re-indexes for LRU
    const written_after_first = tier.writer.?.filesWritten();

    // Chunk boundary 2: the prefill continues to 768. Only chunk 5 is new.
    try fillCache(&cache, s, 2, 128, 8, 640.0, .float32);
    tier.writer.?.setPaused(true);
    defer tier.writer.?.setPaused(false);
    _ = try tier.appendCommit(cache.entries, 768, cache.config, tokens[0..768], false, &cps640, s);
    var staged = std.ArrayList([]const u8).empty;
    defer {
        for (staged.items) |p| testing.allocator.free(p);
        staged.deinit(testing.allocator);
    }
    try tier.writer.?.stagedPaths(&staged, testing.allocator);
    for (staged.items) |p| {
        try testing.expect(std.mem.indexOf(u8, p, "/c000000.") == null);
        try testing.expect(std.mem.indexOf(u8, p, "/c000004.") == null);
    }
    try testing.expect(staged.items.len <= 2); // the new chunk + meta.json
    tier.writer.?.setPaused(false);
    tier.drainWriter();
    try testing.expect(tier.writer.?.filesWritten() - written_after_first <= 2);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(@as(u32, 768), tier.entries.items[0].kv_len);
}

test "diskBudgetFromFreeSpace: reserve is min(64 GiB, 10% of volume); below the floor stores nothing" {
    const GB: u64 = 1 << 30;
    // 4 TB volume, 1 TB free: reserve is the 64 GiB cap.
    try testing.expectEqual(@as(?u64, 1024 * GB - 64 * GB), diskBudgetFromFreeSpace(0, 1024 * GB, 4096 * GB));
    try testing.expectEqual(@as(?u64, 100 * GB), diskBudgetFromFreeSpace(100 * GB, 1024 * GB, 4096 * GB));
    // Small volume: 10% is the binding reserve.
    try testing.expectEqual(@as(?u64, 60 * GB), diskBudgetFromFreeSpace(0, 80 * GB, 200 * GB));
    // Under the store floor: refuse, never a silent 0.
    try testing.expectEqual(@as(?u64, null), diskBudgetFromFreeSpace(0, 20 * GB, 200 * GB));
    try testing.expectEqual(@as(?u64, null), diskBudgetFromFreeSpace(500 * GB, 20 * GB, 200 * GB));
}

test "volumeSpace: the live probe is plausible or null (statfs ABI guard)" {
    // On this machine the probe must succeed: a null means the struct layout broke.
    const vs = volumeSpace("/") orelse return error.VolumeSpaceProbeFailed;
    try testing.expect(vs.total > 0);
    try testing.expect(vs.free <= vs.total);
    try testing.expect(vs.total > 1024 * 1024 * 1024); // a macOS root volume
}

test "volumeSpace: free is what the OS grants, never less than statfs' f_bavail" {
    // Purgeable space is not in f_bavail; the tier used to refuse a volume with 117 GB usable.
    // Three separate live probes: other writers move free space between them, hence the slack.
    const slack: u64 = 1 << 30;
    var st: StatfsBuf = undefined;
    try testing.expect(statfs("/", &st) == 0);
    const vs = volumeSpace("/") orelse return error.VolumeSpaceProbeFailed;
    try testing.expect(vs.free + slack >= @as(u64, @intCast(@max(st.f_bsize, 0))) * st.f_bavail);
    // The OS probe answers 0 when it fails, which it does now and then on a busy machine; volumeSpace then reads
    // statfs (checked above). Only an answer can be compared.
    const granted = msv_volume_free_for_use("/");
    if (granted > 0 and granted <= vs.total) try testing.expect(@max(granted, vs.free) - @min(granted, vs.free) < slack);
}

test "DiskTier: SSD-first declines to store when the VOLUME is short, and says so" {
    // 10 GiB free against a 512 GiB volume leaves nothing after the reserve: the tier stores nothing.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-short", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(10 * 1024 * 1024 * 1024, 512 * 1024 * 1024 * 1024);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 640, 8, 0.0, .float32);
    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    _ = try tier.appendCommit(cache.entries, 640, cache.config, &tokens, false, null, s);
    tier.drainWriter();
    try testing.expect(tier.store_declined);
    try testing.expectEqual(@as(usize, 0), tier.entryCount());
    try testing.expectEqual(@as(u64, 0), tier.total_bytes);

    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    _ = try tier.appendCommit(cache.entries, 640, cache.config, &tokens, false, null, s);
    tier.drainWriter();
    try testing.expect(!tier.store_declined);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(@as(u32, 640), tier.entries.items[0].kv_len);
}

/// Commits A and B (in the order `a_first` asks), then shrinks the volume so the next SSD-first
/// refresh evicts the LRU one: A itself, or B, whose swap-remove moves A.
fn commitPairThenShrink(tier: *DiskTier, cache_a: *KVCache, tokens_a: []const u32, cache_b: *KVCache, tokens_b: []const u32, a_first: bool, s: mlx.mlx_stream) !void {
    if (a_first) _ = try tier.appendCommit(cache_a.entries, cache_a.step, cache_a.config, tokens_a, false, null, s);
    _ = try tier.appendCommit(cache_b.entries, cache_b.step, cache_b.config, tokens_b, false, null, s);
    if (!a_first) _ = try tier.appendCommit(cache_a.entries, cache_a.step, cache_a.config, tokens_a, false, null, s);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    const gib: u64 = 1024 * 1024 * 1024;
    tier.total_bytes += 4 * gib;
    tier.armTestSpace(63 * gib, 2048 * gib);
}

test "DiskTier: an extend commit across an SSD-first refresh that evicts lands on its own entry or a fresh one" {
    // Bar: every entry restores the rows of its own tokens.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    for ([_]bool{ true, false }) |a_first| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssd-evict-ext", 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);

        var cache_a = try KVCache.init(testing.allocator, 1);
        defer cache_a.deinit();
        try fillCache(&cache_a, s, 1, 520, 8, 0.0, .float32);
        var cache_b = try KVCache.init(testing.allocator, 1);
        defer cache_b.deinit();
        try fillCache(&cache_b, s, 1, 520, 8, 9000.0, .float32);
        var tokens_a: [900]u32 = undefined;
        for (&tokens_a, 0..) |*t, i| t.* = @intCast(i + 7);
        var tokens_b: [520]u32 = undefined;
        for (&tokens_b, 0..) |*t, i| t.* = @intCast(i + 900_000);

        try commitPairThenShrink(&tier, &cache_a, tokens_a[0..520], &cache_b, &tokens_b, a_first, s);
        try fillCache(&cache_a, s, 1, 380, 8, 4800.0, .float32);
        _ = try tier.appendCommit(cache_a.entries, cache_a.step, cache_a.config, &tokens_a, false, null, s);

        var found_a = false;
        for (tier.entries.items, 0..) |e, idx| {
            const is_a = std.mem.eql(u32, e.tokens, &tokens_a);
            try testing.expect(is_a or std.mem.eql(u32, e.tokens, &tokens_b));
            const src = if (is_a) &cache_a else &cache_b;
            var got = try KVCache.init(testing.allocator, 1);
            defer got.deinit();
            try testing.expectEqual(e.kv_len, try tier.restoreInto(&got, idx, s));
            for ([_]u32{ 5, e.kv_len - 1 }) |pos| {
                try testing.expectEqual(try cacheValueAt(src, 0, pos, 5, s), try cacheValueAt(&got, 0, pos, 5, s));
            }
            if (is_a) {
                found_a = true;
                try testing.expectEqual(@as(u32, 900), e.kv_len);
            }
        }
        try testing.expect(found_a);
    }
}

test "DiskTier: a checkpoint-only append across an SSD-first refresh that evicts lands on its own entry or a fresh one" {
    // Bar: A's checkpoint is filed under A, never under B.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    for ([_]bool{ true, false }) |a_first| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssd-evict-ssm", 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);

        var cache = try KVCache.init(testing.allocator, 2);
        defer cache.deinit();
        try fillCache(&cache, s, 2, 520, 8, 0.0, .float32);
        var tokens_a: [520]u32 = undefined;
        for (&tokens_a, 0..) |*t, i| t.* = @intCast(i + 7);
        var tokens_b: [520]u32 = undefined;
        for (&tokens_b, 0..) |*t, i| t.* = @intCast(i + 900_000);

        var src = buildHybridEntries(s, 11.0, 22.0);
        defer freeHybridEntries(&src);
        var cps = [_]transformer_mod.SSMCheckpoint{
            try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 512, s),
        };
        defer for (&cps) |*cp| cp.deinit(testing.allocator);
        try commitPairThenShrink(&tier, &cache, &tokens_a, &cache, &tokens_b, a_first, s);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens_a, false, &cps, s);

        var found_a = false;
        for (tier.entries.items) |e| {
            if (std.mem.eql(u32, e.tokens, &tokens_b)) {
                try testing.expectEqual(@as(usize, 0), e.ssm_positions.len);
            } else {
                try testing.expectEqualSlices(u32, &tokens_a, e.tokens);
                try testing.expectEqualSlices(u32, &[_]u32{512}, e.ssm_positions);
                found_a = true;
            }
        }
        try testing.expect(found_a);
    }
}

test "DiskTier: the shutdown drain fences what is still queued at its deadline, and deinit writes none of it" {
    // Exit never waits on staged bytes past the deadline; the entry keeps its last landed manifest
    // (here none), so a restart scans nothing half-written.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 640, 8, 0.0, .float32);
    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    const PastClock = struct {
        pub fn nowMs(_: @This()) i64 {
            return 1_000;
        }
    };
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-deadline", 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        tier.enableBackgroundWriter();
        try testing.expect(tier.writer != null);
        tier.writer.?.setPaused(true);
        _ = try tier.appendCommit(cache.entries, 640, cache.config, &tokens, false, null, s);
        try testing.expect(tier.drainWriterUntil(PastClock{}, .{ .limit_ms = 1_000 }) > 0);
    }
    var rescanned = try DiskTier.init(testing.allocator, io, base, "fp-deadline", 0, 128);
    defer rescanned.deinit();
    try testing.expectEqual(@as(usize, 0), rescanned.entryCount());
}

test "DiskTier: entries cross the SSD-first boundary in BOTH directions (SSD-first itself bumps no manifest)" {
    // SSD-first changes when chunks are written and which checkpoints are present, never the
    // on-disk format: entries restore across both arms.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Written by the legacy path, read by SSD-first.
    {
        var legacy = try DiskTier.init(testing.allocator, io, base, "fp-x-legacy", 0, 128);
        _ = try legacy.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
        legacy.deinit();

        var ssd = try DiskTier.init(testing.allocator, io, base, "fp-x-legacy", 0, 128);
        defer ssd.deinit();
        ssd.ssd_first = true;
        ssd.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        ssd.enableBackgroundWriter();
        try testing.expectEqual(@as(usize, 1), ssd.entryCount());
        var out = try KVCache.init(testing.allocator, 3);
        defer out.deinit();
        try testing.expectEqual(@as(u32, 600), try ssd.restoreInto(&out, 0, s));
        for ([_]u32{ 0, 1, 2 }) |li| for ([_]u32{ 0, 127, 128, 599 }) |pos| {
            try testing.expectEqual(try cacheValueAt(&cache, li, pos, 3, s), try cacheValueAt(&out, li, pos, 3, s));
        };
    }

    // Written by SSD-first (background writer, hand-serialized), read by the legacy path.
    {
        var ssd = try DiskTier.init(testing.allocator, io, base, "fp-x-ssd", 0, 128);
        ssd.ssd_first = true;
        ssd.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        ssd.enableBackgroundWriter();
        _ = try ssd.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
        ssd.drainWriter();
        ssd.deinit();

        var legacy = try DiskTier.init(testing.allocator, io, base, "fp-x-ssd", 0, 128);
        defer legacy.deinit();
        try testing.expect(legacy.writer == null);
        try testing.expectEqual(@as(usize, 1), legacy.entryCount());
        var out = try KVCache.init(testing.allocator, 3);
        defer out.deinit();
        try testing.expectEqual(@as(u32, 600), try legacy.restoreInto(&out, 0, s));
        for ([_]u32{ 0, 1, 2 }) |li| for ([_]u32{ 0, 127, 128, 599 }) |pos| {
            try testing.expectEqual(try cacheValueAt(&cache, li, pos, 3, s), try cacheValueAt(&out, li, pos, 3, s));
        };
        // No inherited chunks and no MTP head: stamps v4, the version an older reader accepts.
        const meta = try tmp.dir.readFileAlloc(io, "fp-x-ssd/e1/meta.json", testing.allocator, .limited(1 << 20));
        defer testing.allocator.free(meta);
        try testing.expect(std.mem.indexOf(u8, meta, "\"v\":4") != null);
        try testing.expect(std.mem.indexOf(u8, meta, "\"v\":6") == null);
    }
}

test "DiskTier: the root-wide sweep drops strays and never touches the live tier's own root" {
    // A sibling's index-less entry is a crash leftover only once it is older than
    // `STRAY_MIN_AGE_NS` (another server's flush writes meta.json last); the live tier's own
    // root is skipped entirely.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    {
        var sib = try DiskTier.init(testing.allocator, io, base, "fp-sibling", 0, 128);
        defer sib.deinit();
        var cache = try KVCache.init(testing.allocator, 1);
        defer cache.deinit();
        try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
        var tokens: [600]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
        _ = try sib.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    }
    try tmp.dir.createDirPath(io, "fp-stray/e9");
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-stray/e9/c000000.safetensors", .data = "orphan" });
    const aged: std.Io.Timestamp = .{
        .nanoseconds = std.Io.Timestamp.now(io, .real).nanoseconds - 2 * @as(i96, @intCast(STRAY_MIN_AGE_NS)),
    };
    try tmp.dir.setTimestamps(io, "fp-stray/e9/c000000.safetensors", .{ .modify_timestamp = .{ .new = aged } });
    // Its young twin: index-less but written just now, so it must survive.
    try tmp.dir.createDirPath(io, "fp-inflight/e3");
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-inflight/e3/c000000.safetensors", .data = "another server" });
    var live = try DiskTier.init(testing.allocator, io, base, "fp-live", 0, 128);
    defer live.deinit();
    live.ssd_first = true;
    live.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    // The live tier's own root, mid-write-through: chunks, no index yet. Staged after init
    // (init's own `scan` rightly drops an index-less entry).
    try tmp.dir.createDirPath(io, "fp-live/e1");
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-live/e1/c000000.safetensors", .data = "inflight" });
    live.max_bytes = 1 << 40;
    sweepBase(testing.allocator, io, base, live.root, live.max_bytes);

    try testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "fp-stray/e9/c000000.safetensors", .{}));
    try testing.expect(tmp.dir.statFile(io, "fp-inflight/e3/c000000.safetensors", .{}) catch null != null);
    try testing.expect(tmp.dir.statFile(io, "fp-sibling/e1/meta.json", .{}) catch null != null);
    try testing.expect(tmp.dir.statFile(io, "fp-live/e1/c000000.safetensors", .{}) catch null != null);

    // With a budget of zero the siblings' real entries go too, and the live root is still untouched.
    sweepBase(testing.allocator, io, base, live.root, 0);
    try testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "fp-sibling/e1/meta.json", .{}));
    try testing.expect(tmp.dir.statFile(io, "fp-live/e1/c000000.safetensors", .{}) catch null != null);
    try testing.expect(tmp.dir.statFile(io, "fp-inflight/e3/c000000.safetensors", .{}) catch null != null);
}

test "DiskTier: the root-wide sweep bills a hard-linked chunk once" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    for ([_][]const u8{ "fp-other/e1", "fp-other/e2" }) |dir| try tmp.dir.createDirPath(io, dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-other/e1/meta.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-other/e2/meta.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-other/e1/c000000.safetensors", .data = &@as([4096]u8, @splat(1)) });
    try tmp.dir.hardLink("fp-other/e1/c000000.safetensors", tmp.dir, "fp-other/e2/c000000.safetensors", io, .{});
    const keep = try std.fmt.allocPrint(testing.allocator, "{s}/fp-live", .{base});
    defer testing.allocator.free(keep);

    // 4 KB on disk under a 6 KB budget.
    sweepBase(testing.allocator, io, base, keep, 6000);
    _ = try tmp.dir.statFile(io, "fp-other/e1/meta.json", .{});
    _ = try tmp.dir.statFile(io, "fp-other/e2/meta.json", .{});

    sweepBase(testing.allocator, io, base, keep, 100);
    try testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "fp-other/e1/meta.json", .{}));
    try testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "fp-other/e2/meta.json", .{}));
}

test "DiskTier: SSM retention spacing is priced against the tier, not just capped" {
    // Span-preserving survivors sit ~L/K apart; K=16 halves the old K=8 gap at the 383k shape.
    // The bar is derived from the constant.
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-spacing", 0, 128);
    defer tier.deinit();
    try testing.expectEqual(transformer_mod.ThinPolicy.oldest, tier.cp_thin);
    try testing.expectEqual(SSM_DISK_MAX_PER_ENTRY_LEGACY, tier.ssm_max_per_entry);
    tier.cp_thin = .min_span_recency;
    tier.ssm_max_per_entry = SSM_DISK_MAX_PER_ENTRY;

    const L: u32 = 383_069;
    var positions: [94]u32 = undefined;
    for (positions[0..93], 0..) |*p, i| p.* = @intCast((i + 1) * 4096);
    positions[93] = 383_039;

    const kept = try tier.ssmTargetPositions(&positions, &[_]transformer_mod.SSMCheckpoint{}, L);
    defer testing.allocator.free(kept);

    try testing.expectEqual(SSM_DISK_MAX_PER_ENTRY, kept.len);
    // Both ends survive.
    try testing.expectEqual(@as(u32, 4096), kept[0]);
    try testing.expectEqual(@as(u32, 383_039), kept[kept.len - 1]);

    var max_gap: u32 = 0;
    var i: usize = 1;
    while (i < kept.len) : (i += 1) {
        const gap = kept[i] - kept[i - 1];
        if (gap > max_gap) max_gap = gap;
    }

    // The ungated arm: every other arch keeps the previous retention (the highest N).
    {
        var legacy = try DiskTier.init(testing.allocator, io, base, "fp-spacing-legacy", 0, 128);
        defer legacy.deinit();
        try testing.expectEqual(transformer_mod.ThinPolicy.oldest, legacy.cp_thin);
        try testing.expectEqual(SSM_DISK_MAX_PER_ENTRY_LEGACY, legacy.ssm_max_per_entry);
        const old_kept = try legacy.ssmTargetPositions(&positions, &[_]transformer_mod.SSMCheckpoint{}, L);
        defer testing.allocator.free(old_kept);
        try testing.expectEqual(SSM_DISK_MAX_PER_ENTRY_LEGACY, old_kept.len);
        // End-anchored: the survivors are the last N of the input.
        try testing.expectEqualSlices(u32, positions[positions.len - SSM_DISK_MAX_PER_ENTRY_LEGACY ..], old_kept);
        try testing.expect(old_kept[0] > kept[0]);
    }
    // The newest quarter stays at capture density; the rest is spread.
    try testing.expectEqual(@as(u32, 383_039 - 380_928), kept[kept.len - 1] - kept[kept.len - 2]);
    try testing.expectEqual(@as(u32, 4096), kept[kept.len - 2] - kept[kept.len - 3]);
    try testing.expectEqual(@as(u32, 4096), kept[kept.len - 3] - kept[kept.len - 4]);
    try testing.expect(max_gap <= 40_000);
    try testing.expect(max_gap < 54_000);
    try testing.expect(kept[1] - kept[0] > 4 * 4096);
}

/// The pre-fix materializer (one `mlx_array_eval` per tensor), kept only as the byte-identity golden below.
fn materializeLegacyPerTensorForTest(tensors: []DiskTier.NamedTensor, s: mlx.mlx_stream) !void {
    for (tensors) |*t| {
        var cont = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cont);
        try mlx.check(mlx.mlx_contiguous(&cont, t.arr, false, s));
        _ = mlx.mlx_array_free(t.arr);
        t.arr = cont;
        try mlx.check(mlx.mlx_array_eval(t.arr));
    }
}

test "DiskTier: the staged serializer evals ONCE per chunk, byte-identically to the per-tensor path" {
    // One eval per chunk file (the per-tensor eval cost ~2,300 GPU syncs on a 32k warm turn), and the bytes are unchanged.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-eval", 0, 128);
    defer tier.deinit();

    const qcfg = kv_quant.KVQuantConfig.affine(4);
    var cache = try KVCache.initWithConfig(testing.allocator, 3, qcfg);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 256, 64, 0.0, .bfloat16);

    var a = std.ArrayList(DiskTier.NamedTensor).empty;
    defer tier.freeNamed(&a);
    var b = std.ArrayList(DiskTier.NamedTensor).empty;
    defer tier.freeNamed(&b);
    for ([_]*std.ArrayList(DiskTier.NamedTensor){ &a, &b }) |list| {
        for (cache.entries, 0..) |*e, li| {
            try testing.expect(e.initialized);
            try tier.appendSlice(list, li, "k", try DiskTier.sliceRows(e.keys, 0, 128, s));
            try tier.appendSlice(list, li, "v", try DiskTier.sliceRows(e.values, 0, 128, s));
            try tier.appendSlice(list, li, "ks", try DiskTier.sliceRows(e.keys_scales, 0, 128, s));
            try tier.appendSlice(list, li, "kb", try DiskTier.sliceRows(e.keys_biases, 0, 128, s));
            try tier.appendSlice(list, li, "vs", try DiskTier.sliceRows(e.values_scales, 0, 128, s));
            try tier.appendSlice(list, li, "vb", try DiskTier.sliceRows(e.values_biases, 0, 128, s));
        }
    }
    try testing.expectEqual(@as(usize, 18), a.items.len);

    const before = serialize_eval_count.load(.monotonic);
    const got = try tier.serializeSafetensors(a.items, DiskTier.no_meta, s);
    defer testing.allocator.free(got);
    try testing.expectEqual(@as(u64, 1), serialize_eval_count.load(.monotonic) - before);

    try materializeLegacyPerTensorForTest(b.items, s);
    const mid = serialize_eval_count.load(.monotonic);
    const want = try tier.encodeSafetensors(b.items, DiskTier.no_meta);
    defer testing.allocator.free(want);
    try testing.expectEqual(mid, serialize_eval_count.load(.monotonic));
    try testing.expect(got.len > 4096);
    try testing.expectEqualSlices(u8, want, got);
}

test "DiskTier: a failing synchronous writeMeta frees the final path exactly once" {
    // `writeMeta` allocates `final_path` and forks; a function-scope `errdefer` plus the
    // synchronous branch's `defer` freed it twice on any disk write failure. The missing
    // `e<id>/` directory makes `createFileAbsolute` fail, the first fallible step past the defer.
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-writemeta-err", 0, 128);
    defer tier.deinit();
    try testing.expect(tier.writer == null);

    var toks = [_]u32{ 1, 2, 3 };
    var cb = [_]u64{64};
    var no_pos = [_]u32{};
    var no_sz = [_]u64{};
    const e = IndexEntry{
        .id = 777, // no e777/ directory was ever created
        .tokens = &toks,
        .kv_len = 3,
        .has_tools = false,
        .quant = kv_quant.KVQuantConfig.dense,
        .bytes = 64,
        .chunk_bytes = &cb,
        .ssm_positions = &no_pos,
        .ssm_bytes = &no_sz,
        .last_used = 0,
    };
    // The write must fail and leave exactly one free behind.
    if (tier.writeMeta(e)) |_| {
        return error.WriteMetaUnexpectedlySucceeded;
    } else |_| {}
}

test "DiskTier: an SSM-only append whose meta write fails keeps the entry's arrays owned" {
    // `appendSsmOnly` moves ssm_res's arrays into the entry BEFORE writeMeta; the
    // errdefer must not outlive that transfer, or a failed meta write leaves the
    // entry owning freed arrays and the next removal double-frees them.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssmonly-metaerr", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var src_a = buildHybridEntries(s, 1000.0, 2000.0);
    defer freeHybridEntries(&src_a);
    var cps_a = [_]transformer_mod.SSMCheckpoint{try transformer_mod.captureSsmCheckpoint(testing.allocator, &src_a, 256, s)};
    defer cps_a[0].deinit(testing.allocator);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps_a, s);
    try testing.expectEqual(@as(usize, 1), tier.entries.items[0].ssm_positions.len);

    // meta.json becomes a DIRECTORY: the append's checkpoint file lands, the arrays
    // transfer, and only the final meta rename fails.
    const meta = try std.fmt.allocPrint(testing.allocator, "{s}/fp-ssmonly-metaerr/e1/meta.json", .{base});
    defer testing.allocator.free(meta);
    std.Io.Dir.deleteFileAbsolute(io, meta) catch {};
    try std.Io.Dir.cwd().createDirPath(io, meta);

    var src_b = buildHybridEntries(s, 3000.0, 4000.0);
    defer freeHybridEntries(&src_b);
    var cps_b = [_]transformer_mod.SSMCheckpoint{try transformer_mod.captureSsmCheckpoint(testing.allocator, &src_b, 384, s)};
    defer cps_b[0].deinit(testing.allocator);
    if (tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &tokens, false, &.{}, &cps_b, null, null, s)) |_| {
        return error.AppendCommitUnexpectedlySucceeded;
    } else |_| {}

    // The entry still owns both arrays whole — removing it must not double-free.
    const e = &tier.entries.items[0];
    try testing.expectEqual(@as(usize, 2), e.ssm_positions.len);
    try testing.expectEqual(@as(usize, 2), e.ssm_bytes.len);
    try testing.expectEqual(@as(u32, 256), e.ssm_positions[0]);
    try testing.expectEqual(@as(u32, 384), e.ssm_positions[1]);
    tier.invalidateNewest();
    try testing.expectEqual(@as(usize, 0), tier.entryCount());
}

test "DiskTier: a new entry whose meta write fails frees the media spans it duped" {
    // The new_entry errdefer must free every array the commit owns, the media dupe included.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-media-metaerr", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // meta.json is a DIRECTORY before the first commit: the entry's chunks land
    // and only the final meta rename fails.
    const meta = try std.fmt.allocPrint(testing.allocator, "{s}/fp-media-metaerr/e1/meta.json", .{base});
    defer testing.allocator.free(meta);
    try std.Io.Dir.cwd().createDirPath(io, meta);

    const spans = [_]MediaSpan{ .{ .start = 100, .key = 0xA0 }, .{ .start = 300, .key = 0xB0 } };
    if (tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &tokens, false, &spans, null, null, null, s)) |_| {
        return error.AppendCommitUnexpectedlySucceeded;
    } else |_| {}
    try testing.expectEqual(@as(usize, 0), tier.entryCount());
}

test "DiskTier: an extend commit whose meta write fails frees the media spans it duped" {
    // The extend path shares the new_entry errdefer: the failed write frees the
    // dupe and leaves the entry it was extending untouched.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ext-media-metaerr", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [900]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const spans = [_]MediaSpan{ .{ .start = 100, .key = 0xA0 }, .{ .start = 300, .key = 0xB0 } };
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, tokens[0..600], false, &spans, null, null, null, s);
    try testing.expectEqual(@as(u32, 600), tier.entries.items[0].kv_len);

    // meta.json becomes a DIRECTORY: the extension's chunks land in the entry's
    // dir and only the final meta rename fails.
    const meta = try std.fmt.allocPrint(testing.allocator, "{s}/fp-ext-media-metaerr/e1/meta.json", .{base});
    defer testing.allocator.free(meta);
    std.Io.Dir.deleteFileAbsolute(io, meta) catch {};
    try std.Io.Dir.cwd().createDirPath(io, meta);

    try fillCache(&cache, s, 3, 300, 8, 4800.0, .float32);
    if (tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &tokens, false, &spans, null, null, null, s)) |_| {
        return error.AppendCommitUnexpectedlySucceeded;
    } else |_| {}

    // The old entry stands as it was: same record, same spans, nothing committed.
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(@as(u32, 600), tier.entries.items[0].kv_len);
    try testing.expectEqual(@as(usize, 2), tier.entries.items[0].media.len);
}

test "materializeContiguous: the fresh-handle errdefer never outlives the transfer" {
    // The fresh handle's errdefer must not stay armed across `t.arr = cont`, or a later failure
    // frees the same array twice. Transliterated onto a heap allocation so the testing
    // allocator catches both a leak and a double free.
    const t = testing;

    const Item = struct { arr: *u32 };
    const S = struct {
        fn run(a: std.mem.Allocator, items: []Item, fail_at: usize) !void {
            for (items, 0..) |*it, i| {
                const cont = try a.create(u32);
                {
                    errdefer a.destroy(cont);
                    cont.* = it.arr.* + 1;
                }
                a.destroy(it.arr);
                it.arr = cont;
                if (i == fail_at) return error.Injected;
            }
        }
    };

    var items: [4]Item = undefined;
    for (&items, 0..) |*it, i| {
        it.* = .{ .arr = try testing.allocator.create(u32) };
        it.arr.* = @intCast(i);
    }
    // The caller's `defer freeNamed(&list)`: it owns every `arr`, on every outcome.
    defer for (&items) |*it| testing.allocator.destroy(it.arr);
    try t.expectError(error.Injected, S.run(testing.allocator, &items, 2));
    try t.expectEqual(@as(u32, 1), items[0].arr.*);
    try t.expectEqual(@as(u32, 3), items[2].arr.*);
    try t.expectEqual(@as(u32, 3), items[3].arr.*);
}

// ── SSD-first chunk sharing ──

/// Two 600-token sequences that agree for the first `shared` tokens and diverge after.
const ShareToks = struct { a: [600]u32, b: [600]u32 };
fn chunkShareTokens(shared: usize) ShareToks {
    var out: ShareToks = undefined;
    for (&out.a, 0..) |*t, i| t.* = @intCast(i + 7);
    for (&out.b, 0..) |*t, i| t.* = if (i < shared) @intCast(i + 7) else @intCast(9000 + i);
    return out;
}

fn chunkStat(io: std.Io, base: []const u8, fp: []const u8, id: u64, chunk: u32) ?std.Io.File.Stat {
    var buf: [1024]u8 = undefined;
    const p = std.fmt.bufPrint(&buf, "{s}/{s}/e{d}/c{d:0>6}.safetensors", .{ base, fp, id, chunk }) catch return null;
    return statFile(io, p);
}

test "commonPrefixLen: the longest shared prefix, never past the shorter slice" {
    const a = [_]u32{ 1, 2, 3, 4 };
    const b = [_]u32{ 1, 2, 9, 4, 5 };
    try testing.expectEqual(@as(usize, 2), commonPrefixLen(&a, &b));
    try testing.expectEqual(@as(usize, 4), commonPrefixLen(&a, &a));
    try testing.expectEqual(@as(usize, 0), commonPrefixLen(&a, &[_]u32{}));
    try testing.expectEqual(@as(usize, 3), commonPrefixLen(&a, a[0..3]));
}

test "DiskTier chunk share: a prefix-diverging entry hard-links the donor's whole chunks, writes only its tail, bills once, restores whole" {
    // Turn N+1's prompt diverges inside turn N's generated span: the heir links the whole
    // chunks below the common prefix and writes the rest.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    chunk_share_override = true;
    defer chunk_share_override = null;
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-share", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);

    // 600 tokens => chunks 0..3 whole (512 tokens), chunk 4 partial (88).
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520); // diverges at 520: 4 whole chunks shared
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, null, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    const donor_bytes = tier.total_bytes;
    const donor_id = tier.entries.items[0].id;

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, null, s);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    const heir = &tier.entries.items[1];
    try testing.expectEqual(@as(u32, 4), heir.inherited_chunks);
    try testing.expectEqual(@as(usize, 5), heir.chunk_bytes.len);
    try testing.expectEqual(@as(u32, 600), heir.kv_len);
    // The leading files are one inode with two links; the tail is its own.
    const d0 = chunkStat(io, base, "fp-share", donor_id, 0).?;
    const h0 = chunkStat(io, base, "fp-share", heir.id, 0).?;
    try testing.expectEqual(d0.inode, h0.inode);
    try testing.expectEqual(@as(u64, 2), @as(u64, @intCast(h0.nlink)));
    const h4 = chunkStat(io, base, "fp-share", heir.id, 4).?;
    try testing.expectEqual(@as(u64, 1), @as(u64, @intCast(h4.nlink)));
    try testing.expectEqual(donor_bytes + heir.chunk_bytes[4] + 600 * 4, tier.total_bytes);
    try testing.expectEqual(heir.chunk_bytes[4] + 600 * 4, heir.bytes);

    // The heir restores through a fresh tier, and its bill survives the scan.
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-share", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 2), tier2.entryCount());
    try testing.expectEqual(tier.total_bytes, tier2.total_bytes);
    const m = tier2.bestMatch(&toks.b, false, kv_quant.KVQuantConfig.dense, &.{}).?;
    try testing.expectEqual(@as(u32, 600), m.usable);
    var out = try KVCache.init(testing.allocator, 3);
    defer out.deinit();
    try tier2.restorePrefixInto(&out, m.idx, 600, s);
    try testing.expectEqual(@as(usize, 600), out.step);
    inline for (.{ 0, 300, 599 }) |pos| {
        try testing.expectEqual(try cacheValueAt(&cache, 1, pos, 3, s), try cacheValueAt(&out, 1, pos, 3, s));
    }
}

test "DiskTier chunk share: total_bytes is bytes on disk whichever holder dies first" {
    // The filesystem is the refcount: donor-then-heir and heir-then-donor both land back on the pre-commit number.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    chunk_share_override = true;
    defer chunk_share_override = null;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520);

    for ([_]bool{ true, false }) |donor_first| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-order", 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        try testing.expectEqual(@as(u64, 0), tier.total_bytes);

        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, null, s);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, null, s);
        try testing.expectEqual(@as(usize, 2), tier.entryCount());
        const donor_idx: usize = 0;
        const heir_idx: usize = 1;
        const donor_id = tier.entries.items[donor_idx].id;
        const heir_id = tier.entries.items[heir_idx].id;
        var shared_bytes: u64 = 0;
        for (tier.entries.items[heir_idx].chunk_bytes[0..4]) |b| shared_bytes += b;
        const donor_own = tier.entries.items[donor_idx].bytes - shared_bytes; // its tail + tokens
        const heir_own = tier.entries.items[heir_idx].bytes; // its tail + tokens (links billed 0)
        try testing.expectEqual(shared_bytes + donor_own + heir_own, tier.total_bytes);

        if (donor_first) {
            tier.removeAt(donor_idx);
            try testing.expectEqual(shared_bytes + heir_own, tier.total_bytes);
            try testing.expect(chunkStat(io, base, "fp-order", heir_id, 0) != null);
            try testing.expect(chunkStat(io, base, "fp-order", donor_id, 0) == null);
            try testing.expectEqual(@as(u64, 1), @as(u64, @intCast(chunkStat(io, base, "fp-order", heir_id, 0).?.nlink)));
            tier.removeAt(0);
        } else {
            tier.removeAt(heir_idx);
            try testing.expectEqual(shared_bytes + donor_own, tier.total_bytes);
            try testing.expect(chunkStat(io, base, "fp-order", donor_id, 0) != null);
            try testing.expectEqual(@as(u64, 1), @as(u64, @intCast(chunkStat(io, base, "fp-order", donor_id, 0).?.nlink)));
            tier.removeAt(0);
        }
        try testing.expectEqual(@as(usize, 0), tier.entryCount());
        try testing.expectEqual(@as(u64, 0), tier.total_bytes);
    }
}

test "DiskTier chunk share: the legacy arm and the kill switch never link" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520);
    // Arm 1: legacy tier, switch on. Arm 2: SSD-first, switch off.
    for ([_]struct { ssd: bool, share: bool }{ .{ .ssd = false, .share = true }, .{ .ssd = true, .share = false } }) |arm| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = try tmpRoot(&tmp, io, &buf);
        chunk_share_override = arm.share;
        defer chunk_share_override = null;
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-nolink", 0, 128);
        defer tier.deinit();
        tier.ssd_first = arm.ssd;
        tier.armTestSpace(1024 * 1024 * 1024 * 1024, 4096 * 1024 * 1024 * 1024);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, null, s);
        const before = tier.total_bytes;
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, null, s);
        const heir = &tier.entries.items[1];
        try testing.expectEqual(@as(u32, 0), heir.inherited_chunks);
        try testing.expectEqual(@as(u64, 1), @as(u64, @intCast(chunkStat(io, base, "fp-nolink", heir.id, 0).?.nlink)));
        var all: u64 = 600 * 4;
        for (heir.chunk_bytes) |b| all += b;
        try testing.expectEqual(before + all, tier.total_bytes);
    }
}

test "DiskTier chunk share: meta v6 carries inherited_chunks; a v5 manifest loads with none" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    chunk_share_override = true;
    defer chunk_share_override = null;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520);
    var heir_id: u64 = 0;
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-v6", 0, 128);
        defer tier.deinit();
        tier.ssd_first = true;
        tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, null, s);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, null, s);
        heir_id = tier.entries.items[1].id;
    }
    var mp: [128]u8 = undefined;
    const meta_rel = try std.fmt.bufPrint(&mp, "fp-v6/e{d}/meta.json", .{heir_id});
    const meta = try tmp.dir.readFileAlloc(io, meta_rel, testing.allocator, .limited(1 << 20));
    defer testing.allocator.free(meta);
    try testing.expect(std.mem.indexOf(u8, meta, "\"v\":6") != null);
    try testing.expect(std.mem.indexOf(u8, meta, "\"inherited_chunks\":4") != null);
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-v6", 0, 128);
        defer tier.deinit();
        var found = false;
        for (tier.entries.items) |*e| {
            if (e.id == heir_id) {
                found = true;
                try testing.expectEqual(@as(u32, 4), e.inherited_chunks);
            }
        }
        try testing.expect(found);
    }
    // An older binary's manifest (v5, no field) still loads: nothing inherited.
    var rewritten = std.ArrayList(u8).empty;
    defer rewritten.deinit(testing.allocator);
    try rewritten.appendSlice(testing.allocator, meta);
    _ = std.mem.replace(u8, rewritten.items, "\"v\":6", "\"v\":5", rewritten.items);
    const stripped = try std.mem.replaceOwned(u8, testing.allocator, rewritten.items, "\"inherited_chunks\":4,", "");
    defer testing.allocator.free(stripped);
    try tmp.dir.writeFile(io, .{ .sub_path = meta_rel, .data = stripped });
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-v6", 0, 128);
        defer tier.deinit();
        for (tier.entries.items) |*e| {
            if (e.id == heir_id) try testing.expectEqual(@as(u32, 0), e.inherited_chunks);
        }
    }
}

test "DiskTier chunk share: an heir links ONLY the donor's landed chunks; the donor's queued chunks and meta drain intact" {
    // A donor mid-persist is the common case: the heir links what is on disk, writes the rest,
    // and never touches the donor's queue.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    chunk_share_override = true;
    defer chunk_share_override = null;

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-landed", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    tier.enableBackgroundWriter();
    try testing.expect(tier.writer != null);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520);

    // The bound goes on the donor's commits (the write-through hook's form), not on the tier;
    // the heir commits unbounded, the way `flushPendingDisk` completes an entry.
    const donor_bound: u64 = 1;

    // Donor: chunks 0 and 1 landed, chunk 2 queued (writer paused).
    _ = try tier.appendCommitBounded(cache.entries, cache.step, cache.config, &toks.a, false, &.{}, null, s, donor_bound);
    tier.drainWriter();
    _ = try tier.appendCommitBounded(cache.entries, cache.step, cache.config, &toks.a, false, &.{}, null, s, donor_bound);
    tier.drainWriter();
    try testing.expectEqual(@as(u32, 256), tier.entries.items[0].kv_len);
    tier.writer.?.setPaused(true);
    defer tier.writer.?.setPaused(false);
    _ = try tier.appendCommitBounded(cache.entries, cache.step, cache.config, &toks.a, false, &.{}, null, s, donor_bound);
    try testing.expectEqual(@as(u32, 384), tier.entries.items[0].kv_len);
    const donor_id = tier.entries.items[0].id;
    try testing.expect(chunkStat(io, base, "fp-landed", donor_id, 2) == null); // still queued
    const dropped_before = tier.writer.?.files_dropped;

    // Heir: the overlap allows 4 whole chunks; only 2 have landed, so it links 2 and writes 2..4.
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, null, s);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    const heir = &tier.entries.items[1];
    try testing.expectEqual(@as(u32, 2), heir.inherited_chunks);
    try testing.expectEqual(@as(usize, 5), heir.chunk_bytes.len);
    try testing.expectEqual(@as(u32, 600), heir.kv_len);

    // The donor's queue was never touched.
    try testing.expectEqual(dropped_before, tier.writer.?.files_dropped);
    tier.writer.?.setPaused(false);
    tier.drainWriter();
    try testing.expectEqual(@as(u64, 0), tier.writeErrors());
    const d2 = chunkStat(io, base, "fp-landed", donor_id, 2).?;
    try testing.expectEqual(tier.entries.items[0].chunk_bytes[2], d2.size);
    try testing.expectEqual(@as(u64, 1), @as(u64, @intCast(d2.nlink))); // the heir wrote its own chunk 2
    inline for (.{ 0, 1 }) |i| try testing.expectEqual(@as(u64, 2), @as(u64, @intCast(chunkStat(io, base, "fp-landed", heir.id, i).?.nlink)));
    inline for (.{ 2, 3, 4 }) |i| try testing.expectEqual(@as(u64, 1), @as(u64, @intCast(chunkStat(io, base, "fp-landed", heir.id, i).?.nlink)));

    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-landed", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 2), tier2.entryCount());
    for (tier2.entries.items) |*e| {
        if (e.id == donor_id) try testing.expectEqual(@as(u32, 384), e.kv_len);
        if (e.id == heir.id) {
            try testing.expectEqual(@as(u32, 600), e.kv_len);
            try testing.expectEqual(@as(u32, 2), e.inherited_chunks);
        }
    }
}

test "DiskTier: deinit RETURNS with the writer paused, and lands what was queued" {
    // `DiskTier.deinit` drains before it deinits the writer; teardown must lift a pause itself.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 640, 8, 0.0, .float32); // > MIN_PERSIST_TOKENS
    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-paused-deinit", 0, 128);
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    tier.enableBackgroundWriter();
    try testing.expect(tier.writer != null);
    tier.writer.?.setPaused(true);
    // No deferred unpause on purpose: teardown is the release under test.
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expect(tier.writer.?.pendingBytes() > 0);

    // Not deferred: the bar is that the call returns.
    tier.deinit();

    // It lifted the pause rather than skipping the drain: the entry is really on disk.
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-paused-deinit", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    try testing.expectEqual(@as(u32, 640), tier2.entries.items[0].kv_len);
}

test "DiskTier: an ssm/spec-only append bills the SPEC sidecar's byte delta" {
    // `appendSsmOnly` overwrote `e.spec_bytes` before taking its delta, so every commit landing
    // a spec sidecar onto a complete entry left `total_bytes` short by the sidecar (every arch).
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-specbill", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Turn 1: the entry lands complete, with no spec sidecar.
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(@as(usize, 1), tier.entries.items.len);
    try testing.expectEqual(@as(u64, 0), tier.entries.items[0].spec_bytes);
    const bytes_before = tier.entries.items[0].bytes;
    const total_before = tier.total_bytes;

    // Turn 2: same tokens, same KV, now carrying an MTP history snap (`appendSsmOnly`).
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 590, 8, 9.5, .float32);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        &.{},
        null,
        null,
        .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 },
        s,
    );

    const e = &tier.entries.items[0];
    try testing.expect(e.spec_bytes > 0); // the sidecar really was written
    try testing.expectEqual(bytes_before + e.spec_bytes, e.bytes);
    try testing.expectEqual(total_before + e.spec_bytes, tier.total_bytes);
    var own_chunks: u64 = 0;
    for (e.chunk_bytes[@min(e.inherited_chunks, e.chunk_bytes.len)..]) |b| own_chunks += b;
    try testing.expectEqual(nonChunkBytes(e) + own_chunks, e.bytes);

    // A rescan of the same root reaches the same total.
    var rescanned = try DiskTier.init(testing.allocator, io, base, "fp-specbill", 0, 128);
    defer rescanned.deinit();
    try testing.expectEqual(@as(usize, 1), rescanned.entryCount());
    try testing.expectEqual(tier.total_bytes, rescanned.total_bytes);
}

test "DiskTier: the manifest stamps the LOWEST version that describes the entry" {
    // The version is a compatibility claim: an older reader accepts 2..4 only, so a v6 stamp on
    // every entry made a downgrade discard the whole tier.
    const t = std.testing;

    // Plain entry: v4.
    var toks = [_]u32{ 1, 2, 3 };
    var cbytes = [_]u64{4096};
    var spos = [_]u32{};
    var sbytes = [_]u64{};
    const kv_only = SpecMeta{ .base = 0, .step = 600, .layers = 2, .quant = kv_quant.KVQuantConfig.dense };
    const with_head = SpecMeta{
        .base = 0,
        .step = 600,
        .layers = 1,
        .quant = kv_quant.KVQuantConfig.dense,
        .head = .{ .pos_base = 1, .ratio = 4, .pooled = true },
    };

    var e = IndexEntry{
        .id = 1,
        .tokens = &toks,
        .kv_len = 600,
        .has_tools = false,
        .quant = kv_quant.KVQuantConfig.dense,
        .bytes = 4096,
        .chunk_bytes = &cbytes,
        .ssm_positions = &spos,
        .ssm_bytes = &sbytes,
        .last_used = 1,
    };
    try t.expectEqual(@as(u8, 4), DiskTier.metaVersionFor(e));

    // A dflash sidecar is v4 shape too.
    e.spec_bytes = 4096;
    e.spec_dflash = kv_only;
    try t.expectEqual(@as(u8, 4), DiskTier.metaVersionFor(e));

    // A KV-only MTP snap is still v4; the qwen4_exp head's QSA half lifts it to v5.
    e.spec_mtp = kv_only;
    try t.expectEqual(@as(u8, 4), DiskTier.metaVersionFor(e));
    e.spec_mtp = with_head;
    try t.expectEqual(@as(u8, 5), DiskTier.metaVersionFor(e));

    // Inherited (hard-linked) chunks are v6: an older reader would bill and delete a donor's files.
    e.inherited_chunks = 4;
    try t.expectEqual(@as(u8, 6), DiskTier.metaVersionFor(e));
    e.spec_mtp = null;
    try t.expectEqual(@as(u8, 6), DiskTier.metaVersionFor(e));

    e.qsa_history_rows = 256;
    e.qsa_history_bytes = 4096;
    try t.expectEqual(@as(u8, 8), DiskTier.metaVersionFor(e));

    // v9: media always lifts the claim to 9 — an older reader must NOT run
    // token-only matching over media rows.
    var media9 = [_]MediaSpan{.{ .start = 100, .key = 0xA0 }};
    e.media = &media9;
    try t.expectEqual(@as(u8, 9), DiskTier.metaVersionFor(e));
}

// ── v9: media-keyed disk identity ──

test "DiskTier v9: media spans round-trip through meta and clamp matching per entry" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-media", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // The second key carries the high bit, like half of all pixel hashes: the
    // meta round-trip has to prove it survives the JSON trip.
    const spans = [_]MediaSpan{ .{ .start = 100, .key = 0xA0 }, .{ .start = 300, .key = 0x8000_0000_0000_00B0 } };
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &tokens, false, &spans, null, null, null, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    const dense = kv_quant.KVQuantConfig.dense;

    // Restart: the v9 meta carries the spans back, and claims v9 so a pre-v9
    // binary drops the entry instead of token-only matching past a placeholder.
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-media", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    try testing.expectEqualSlices(MediaSpan, &spans, tier2.entries.items[0].media);
    {
        const meta_path = try std.fmt.allocPrint(testing.allocator, "{s}/fp-media/e{d}/meta.json", .{ base, tier2.entries.items[0].id });
        defer testing.allocator.free(meta_path);
        const meta = readFileAlloc(testing.allocator, io, meta_path, 64 * 1024).?;
        defer testing.allocator.free(meta);
        try testing.expect(std.mem.indexOf(u8, meta, "\"v\":9") != null);
        // The u64 key is written as its signed decimal (the reader's integer is
        // signed), so the needle has to be built the same way.
        const key_needle = try std.fmt.allocPrint(testing.allocator, "\"media\":[[100,160],[300,{d}]]", .{@as(i64, @bitCast(spans[1].key))});
        defer testing.allocator.free(key_needle);
        try testing.expect(std.mem.indexOf(u8, meta, key_needle) != null);
    }

    // Identical span list: full depth.
    const deep = tier2.bestMatch(&tokens, false, dense, &spans).?;
    try testing.expectEqual(@as(u32, 600), deep.usable);
    // A re-sent later item with different pixels: clamps at its start.
    try testing.expectEqual(@as(u32, 300), tier2.bestMatch(&tokens, false, dense, &.{ spans[0], .{ .start = 300, .key = 0xB1 } }).?.usable);
    // The same image at a different placeholder row: clamps at the earlier start.
    try testing.expectEqual(@as(u32, 96), tier2.bestMatch(&tokens, false, dense, &.{ .{ .start = 96, .key = 0xA0 }, spans[1] }).?.usable);
    // A re-sent list missing the second item: clamps at that item's start.
    try testing.expectEqual(@as(u32, 300), tier2.bestMatch(&tokens, false, dense, &.{spans[0]}).?.usable);
    // A new item appended below the stored ones: clamps at the new start.
    try testing.expectEqual(@as(u32, 450), tier2.bestMatch(&tokens, false, dense, &.{ spans[0], spans[1], .{ .start = 450, .key = 0xC0 } }).?.usable);
    // A text-only request: clamps at the FIRST item — the old tier-wide cap.
    try testing.expectEqual(@as(u32, 100), tier2.bestMatch(&tokens, false, dense, &.{}).?.usable);
    // The legacy wrapper keeps its meaning for older call sites.
    try testing.expectEqual(@as(u32, 100), tier2.bestMatch(&tokens, false, dense, &.{}).?.usable);

    // The deep match serves the media rows themselves: spot-check KV values
    // across both boundaries against the original cache.
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    try tier2.restorePrefixInto(&cache2, deep.idx, deep.usable, s);
    for ([_]u32{ 0, 99, 100, 299, 300, 450, 599 }) |pos| {
        const want = try cacheValueAt(&cache, 1, pos, 5, s);
        const got = try cacheValueAt(&cache2, 1, pos, 5, s);
        try testing.expectEqual(want, got);
    }
}

test "DiskTier v9: a bounded write-through commit keeps its spans, so a restore past the image needs its pixels" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-wt-media", 0, 128);
    defer tier.deinit();
    // The write-through hook runs only on an SSD-first tier with its background writer.
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    tier.enableBackgroundWriter();
    try testing.expect(tier.writer != null);
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 700, 8, 0.0, .float32);
    var tokens: [700]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    const spans = [_]MediaSpan{.{ .start = 200, .key = 0xA0 }};

    // The write-through hook's form: one chunk per call, the spans below the chunk boundary.
    for ([_]usize{ 512, 640 }) |boundary| {
        _ = try tier.appendCommitBounded(cache.entries, boundary, cache.config, tokens[0..boundary], false, &spans, null, s, 1);
        tier.drainWriter();
    }
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-wt-media", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    try testing.expectEqualSlices(MediaSpan, &spans, tier2.entries.items[0].media);
    const kv = tier2.entries.items[0].kv_len;
    try testing.expect(kv > 200);
    const dense = kv_quant.KVQuantConfig.dense;
    try testing.expectEqual(kv, tier2.bestMatch(&tokens, false, dense, &spans).?.usable);
    try testing.expectEqual(@as(u32, 200), tier2.bestMatch(&tokens, false, dense, &.{.{ .start = 200, .key = 0xB1 }}).?.usable);
}

test "DiskTier v9: supersede and extend are media-gated; chunk share clamps at divergence" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-media-sg", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    // 768 rows: the 768-token records below need their KV actually present,
    // or every entry truncates to the 640 rows the live cache holds.
    try fillCache(&cache, s, 3, 768, 8, 0.0, .float32);
    var tokens: [640]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const span_a = MediaSpan{ .start = 512, .key = 0xAA };
    const span_b = MediaSpan{ .start = 512, .key = 0xBB };
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &tokens, false, &.{span_a}, null, null, null, s);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());

    // The identical token record under different pixels is a DIFFERENT entry:
    // supersede must not no-op the commit (its rows describe another image).
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &tokens, false, &.{span_b}, null, null, null, s);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    // Under the same span list it is superseded again: still 2 entries.
    const sup = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &tokens, false, &.{span_a}, null, null, null, s);
    try testing.expectEqual(PersistOutcome.persisted, sup);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());

    // A continuation under A grows the A record in place (extend, media gate
    // open) — never a second entry.
    var cont_a: [768]u32 = undefined;
    for (&cont_a, 0..) |*t, i| t.* = if (i < 640) tokens[i] else @intCast(50_000 + i);
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &cont_a, false, &.{span_a}, null, null, null, s);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    // Chunk share, same span list: a twin commit diverging INSIDE the tail at
    // 740 hard-links all 5 whole chunks below the token divergence.
    var twin_a: [768]u32 = cont_a;
    twin_a[740] = 555_001;
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &twin_a, false, &.{span_a}, null, null, null, s);
    // The same tokens under B's pixels: rows 512.. up describe a different
    // image, so the share clamps to the 4 whole chunks below the span start.
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &twin_a, false, &.{span_b}, null, null, null, s);
    var inherited_a: ?u32 = null;
    var inherited_b: ?u32 = null;
    for (tier.entries.items) |*e| {
        if (e.tokens.len != 768) continue;
        if (e.media.len != 1) continue;
        if (e.tokens[740] == 555_001 and e.media[0].key == 0xAA) inherited_a = e.inherited_chunks;
        if (e.tokens[740] == 555_001 and e.media[0].key == 0xBB) inherited_b = e.inherited_chunks;
    }
    try testing.expectEqual(@as(?u32, 5), inherited_a);
    try testing.expectEqual(@as(?u32, 4), inherited_b);

    // Extend gate (fresh root): a commit that grows a B record must extend
    // the B entry, never the token-prefix-matching A entry…
    var tier3 = try DiskTier.init(testing.allocator, io, base, "fp-media-ex", 0, 128);
    defer tier3.deinit();
    _ = try tier3.appendCommitWithSpec(cache.entries, cache.step, cache.config, &tokens, false, &.{span_b}, null, null, null, s);
    var ext: [700]u32 = undefined;
    for (&ext, 0..) |*t, i| t.* = if (i < 640) tokens[i] else @intCast(70_000 + i);
    // …the A entry shares the 640-token prefix but its span list diverges at
    // 512, so this media-B commit under span A must NOT extend it either:
    // it lands as a second entry.
    _ = try tier3.appendCommitWithSpec(cache.entries, cache.step, cache.config, &ext, false, &.{span_a}, null, null, null, s);
    try testing.expectEqual(@as(usize, 2), tier3.entryCount());
    // The same growth under span B now extends the B entry (media gate open).
    var ext_b: [760]u32 = undefined;
    for (&ext_b, 0..) |*t, i| t.* = if (i < 640) tokens[i] else @intCast(71_000 + i);
    _ = try tier3.appendCommitWithSpec(cache.entries, cache.step, cache.config, &ext_b, false, &.{span_b}, null, null, null, s);
    try testing.expectEqual(@as(usize, 2), tier3.entryCount());
    var grew = false;
    for (tier3.entries.items) |*e| {
        if (e.tokens.len == 760 and e.media.len == 1 and e.media[0].key == 0xBB) grew = true;
    }
    try testing.expect(grew);
}

test "DiskTier v9 scan: a media list on a pre-v9 stamp, or a v9 stamp without one, drops the entry" {
    // The wrong-restore class, guarded at load: a media record whose spans
    // cannot be read must never be matched by tokens alone.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-media-meta", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    const spans = [_]MediaSpan{.{ .start = 100, .key = 0xA0 }};
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &tokens, false, &spans, null, null, null, s);
    const id = tier.entries.items[0].id;
    const meta_path = try std.fmt.allocPrint(testing.allocator, "{s}/fp-media-meta/e{d}/meta.json", .{ base, id });
    defer testing.allocator.free(meta_path);
    const orig = readFileAlloc(testing.allocator, io, meta_path, 64 * 1024).?;
    defer testing.allocator.free(orig);
    // Sanity: the entry as written loads.
    if (tier.loadEntry(id)) |l| {
        var e = l.e;
        tier.freeIndexEntryOwned(&e);
        try testing.expectEqual(@as(usize, 1), e.media.len);
    } else return error.TestUnexpectedResult;
    const cases = [_]struct { find: []const u8, replace: []const u8 }{
        // A media list under a pre-v9 stamp is a lie: a v8 reader would
        // token-only match the media rows. Reject the whole entry.
        .{ .find = "\"v\":9", .replace = "\"v\":8" },
        // v9 without the spans it claims: same failure mode, same verdict.
        .{ .find = ",\"media\":[[100,160]]", .replace = "" },
        // Malformed span shapes never load as text-only either.
        .{ .find = "[[100,160]", .replace = "[[100]]" },
        .{ .find = "[[100,160]", .replace = "[[600,160]]" }, // span at/after the token record
    };
    for (cases) |c| {
        const patched = try std.mem.replaceOwned(u8, testing.allocator, orig, c.find, c.replace);
        defer testing.allocator.free(patched);
        try testing.expect(!std.mem.eql(u8, patched, orig));
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = meta_path, .data = patched });
        try testing.expect(tier.loadEntry(id) == null);
    }
}

test "DiskTier: a v7 full-aux QSA file serves a mid-block leftover inside a RING_ROWS ring; v>8 is refused" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-v8", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const hd: c_int = 8;
    const aux_shape = [_]c_int{ 1, 256, hd };
    const pooled_shape = [_]c_int{ 1, 64, hd };
    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 46, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    // A v7 entry: its snaps carry recurrent state and `qsa_rows` only, and the whole raw
    // indexer history — every checkpoint's leftover included — is the entry-level file.
    for (&cps) |*cp| for (cp.layers) |*l| {
        if (l.aux_state.ctx == null) continue;
        _ = mlx.mlx_array_free(l.aux_state);
        l.aux_state = .{ .ctx = null };
    };
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
    const id = tier.entries.items[0].id;
    const dir_rel = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ tier.root, id });
    defer testing.allocator.free(dir_rel);
    const full_layers = try testing.allocator.alloc(transformer_mod.SSMCacheEntrySnapshot, 3);
    for (full_layers) |*l| l.* = .{
        .conv_state = mlx.mlx_array_new(),
        .ssm_state = mlx.mlx_array_new(),
        .initialized = false,
    };
    full_layers[2].aux_state = makeArange(s, &aux_shape, 700.0);
    full_layers[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    full_layers[2].qsa_ratio = 4;
    full_layers[2].qsa_rows = 256;
    var full_cp: transformer_mod.SSMCheckpoint = .{ .pos = 256, .layers = full_layers };
    defer full_cp.deinit(testing.allocator);
    _ = try tier.writeQsaHistoryFile(dir_rel, &full_cp, s);

    // The file keeps every row it was written with; the ring truncation is the live entry's.
    var loaded = try tier.loadQsaHistoryFile(id, 3);
    defer loaded.deinit(testing.allocator);
    try testing.expectEqual(@as(c_int, 256), loaded.layers[2].qsa_rows);
    try testing.expectEqual(@as(c_int, 256), mlx.getShape(loaded.layers[2].aux_state)[1]);

    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-qsa-v8", 0, 128);
    defer tier2.deinit();
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var dst: [3]SSMCacheEntry = .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer freeHybridEntries(&dst);
    try testing.expectEqual(@as(u32, 46), try tier2.restoreIntoHybrid(&cache2, &dst, 0, 46, s));
    try testing.expectEqual(@as(c_int, 46), dst[2].qsa_hist_rows);
    try testing.expectEqual(@as(c_int, 11), mlx.getShape(dst[2].qsa_pooled)[1]);
    try testing.expectEqual(@as(f32, 800.0), ssmArrVal(dst[2].qsa_pooled, 0, s));
    // A restore at 46 (ratio 4) seeds exactly the 2 leftover rows 44 and 45, which are the checkpoint's
    // own leftover — source rows 44 and 45.
    const leftover = mlx.getShape(dst[2].aux_state)[1];
    try testing.expectEqual(@as(c_int, 2), leftover);
    try testing.expectEqual(@as(f32, 1052.0), ssmArrVal(dst[2].aux_state, 0, s));
    try testing.expectEqual(@as(f32, 1060.0), ssmArrVal(dst[2].aux_state, hd, s));

    try tmp.dir.createDirPath(io, "fp-qsa-v8/e9");
    try tmp.dir.writeFile(io, .{
        .sub_path = "fp-qsa-v8/e9/meta.json",
        .data = "{\"v\":9,\"kv_len\":1,\"tokens\":0,\"has_tools\":false,\"scheme\":\"off\",\"bits\":0,\"group_size\":0,\"chunk_tokens\":128,\"inherited_chunks\":0,\"bytes\":0,\"chunk_bytes\":[],\"ssm\":[]}",
    });
    try testing.expect(tier.loadEntry(9) == null);
}

test "DiskTier: the per-entry checkpoint cap is gated; a legacy tier keeps 8" {
    // The cap of 16 was sized against qwen4_exp alone; every other arch keeps 8.
    const t = std.testing;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var legacy = try DiskTier.init(testing.allocator, io, base, "fp-cap-legacy", 0, 128);
    defer legacy.deinit();
    try t.expectEqual(@as(usize, 8), SSM_DISK_MAX_PER_ENTRY_LEGACY);
    try t.expectEqual(SSM_DISK_MAX_PER_ENTRY_LEGACY, legacy.ssm_max_per_entry);

    var positions: [40]u32 = undefined;
    for (&positions, 0..) |*p, i| p.* = @intCast((i + 1) * 4096);
    const L: u32 = 40 * 4096;

    const old_kept = try legacy.ssmTargetPositions(&positions, &[_]transformer_mod.SSMCheckpoint{}, L);
    defer testing.allocator.free(old_kept);
    try t.expectEqual(SSM_DISK_MAX_PER_ENTRY_LEGACY, old_kept.len);

    var gated = try DiskTier.init(testing.allocator, io, base, "fp-cap-gated", 0, 128);
    defer gated.deinit();
    gated.cp_thin = .min_span_recency;
    gated.ssm_max_per_entry = SSM_DISK_MAX_PER_ENTRY;
    const new_kept = try gated.ssmTargetPositions(&positions, &[_]transformer_mod.SSMCheckpoint{}, L);
    defer testing.allocator.free(new_kept);
    try t.expectEqual(SSM_DISK_MAX_PER_ENTRY, new_kept.len);
    try t.expectEqual(@as(usize, 2 * SSM_DISK_MAX_PER_ENTRY_LEGACY), new_kept.len);
}

test "DiskTier: a failed background write INVALIDATES the entry it belonged to (no completion claim, restore misses)" {
    // The writer drops a failed blob, and `writeMeta` appends the index before a byte reaches
    // disk, so the RAM copy was evicted against a hole. The failed path names the entry.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-poison", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    tier.enableBackgroundWriter();
    try testing.expect(tier.writer != null);

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Hold the writer so the failure lands strictly after the commit.
    tier.writer.?.setPaused(true);
    defer tier.writer.?.setPaused(false);
    tier.writer.?.injectFailure("c000003", .write);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    const dead_id = tier.entries.items[0].id;
    tier.writer.?.setPaused(false);
    tier.drainWriter();
    try testing.expect(tier.writeErrors() > 0);
    // meta.json rode the same FIFO and did land: the index still describes five whole chunks.
    try testing.expectEqual(@as(usize, 5), tier.entries.items[0].chunk_bytes.len);

    try testing.expectEqual(@as(usize, 1), tier.harvestWriteFailures());
    try testing.expect(tier.entries.items[0].poisoned);
    for (tier.entries.items[0].chunk_bytes) |b| try testing.expectEqual(@as(u64, 0), b);
    try testing.expect(!tier.holdsFullPrefix(cache.entries, cache.step, &tokens, false, cache.config, &.{}));
    try testing.expect(tier.fullPrefixEntryId(cache.entries, cache.step, &tokens, false, cache.config, &.{}) == null);
    try testing.expect(tier.bestMatch(&tokens, false, cache.config, &.{}) == null);
    try testing.expect(!tier.entryWholeOnDisk(dead_id));
    // Attribution happens once.
    try testing.expectEqual(@as(usize, 0), tier.harvestWriteFailures());

    // The next commit reclaims the dead directory and rebuilds from scratch.
    tier.writer.?.injectFailure(null, .write);
    const out = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    try testing.expectEqual(PersistOutcome.persisted, out);
    tier.drainWriter();
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    const live = &tier.entries.items[0];
    try testing.expect(live.id != dead_id);
    try testing.expect(!live.poisoned);
    try testing.expect(tier.entryWholeOnDisk(live.id));
    try testing.expect(tier.holdsFullPrefix(cache.entries, cache.step, &tokens, false, cache.config, &.{}));

    var back = try KVCache.init(testing.allocator, 2);
    defer back.deinit();
    try testing.expectEqual(@as(u32, 600), try tier.restoreInto(&back, 0, s));
}

test "DiskTier: a poisoned entry is invisible to the hybrid lookup too" {
    // Poisoning is the tier's "this entry is dead" mark; the hybrid arm is the lookup qwen4_exp
    // actually takes, so a gap there makes the mark meaningless.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-poison-hyb", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var src = buildHybridEntries(s, 100.0, 500.0);
    defer freeHybridEntries(&src);
    var cps: [1]transformer_mod.SSMCheckpoint = .{try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 512, s)};
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);

    try testing.expect(tier.bestHybridMatch(&tokens, false, cache.config, 600, &.{}) != null);
    tier.entries.items[0].poisoned = true;
    try testing.expect(tier.bestMatch(&tokens, false, cache.config, &.{}) == null);
    try testing.expect(tier.bestHybridMatch(&tokens, false, cache.config, 600, &.{}) == null);
}

test "DiskTier: a manifest scalar that does not fit its field drops the record, never casts" {
    // meta.json is on disk and hand-editable; an unchecked @intCast of a corrupt scalar is
    // ReleaseFast UB.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-badmeta", 0, 128);
    defer tier.deinit();

    const qcfg = kv_quant.KVQuantConfig.affine(4);
    var cache = try KVCache.initWithConfig(testing.allocator, 2, qcfg);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 520, 64, 0.0, .bfloat16);
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 520, 8, 9.5, .float32);
    var tokens: [520]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommitWithSpec(
        cache.entries,
        cache.step,
        cache.config,
        &tokens,
        false,
        &.{},
        null,
        null,
        .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 },
        s,
    );
    const id = tier.entries.items[0].id;
    const meta_path = try std.fmt.allocPrint(testing.allocator, "{s}/fp-badmeta/e{d}/meta.json", .{ base, id });
    defer testing.allocator.free(meta_path);
    const orig = readFileAlloc(testing.allocator, io, meta_path, 64 * 1024).?;
    defer testing.allocator.free(orig);
    if (tier.loadEntry(id)) |l| {
        var e = l.e;
        defer tier.freeIndexEntryOwned(&e);
        try testing.expect(e.spec_mtp != null);
    } else return error.TestUnexpectedResult;

    const cases = [_]struct { find: []const u8, replace: []const u8, entry_survives: bool }{
        .{ .find = "\"bits\":4", .replace = "\"bits\":4000", .entry_survives = false },
        .{ .find = "\"group_size\":64", .replace = "\"group_size\":68719476736", .entry_survives = false },
        .{ .find = "\"layers\":1", .replace = "\"layers\":68719476736", .entry_survives = true },
    };
    for (cases) |c| {
        const patched = try std.mem.replaceOwned(u8, testing.allocator, orig, c.find, c.replace);
        defer testing.allocator.free(patched);
        try testing.expect(!std.mem.eql(u8, patched, orig));
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = meta_path, .data = patched });
        if (tier.loadEntry(id)) |l| {
            var e = l.e;
            defer tier.freeIndexEntryOwned(&e);
            try testing.expect(c.entry_survives);
            // The spec half is the only part an out-of-range spec scalar costs.
            try testing.expect(e.spec_mtp == null);
        } else {
            try testing.expect(!c.entry_survives);
        }
    }
}

test "DiskTier: entryWholeOnDisk stats what the index NAMES (a truncated chunk fails it with a clean writer)" {
    // A byte can go missing with no write error at all; one stat per chunk catches it.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-stat", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    const id = tier.entries.items[0].id;
    try testing.expect(tier.entryWholeOnDisk(id));

    // Truncate one chunk behind the tier's back.
    try tmp.dir.writeFile(io, .{ .sub_path = "fp-stat/e1/c000002.safetensors", .data = "short" });
    try testing.expect(!tier.entryWholeOnDisk(id));
    try tmp.dir.deleteFile(io, "fp-stat/e1/c000002.safetensors");
    try testing.expect(!tier.entryWholeOnDisk(id));
    try testing.expect(!tier.entryWholeOnDisk(id + 999));
}

test "DiskTier: a fresh tier over the same root ranks by the HIGHEST restorable checkpoint" {
    // A restart must restore the highest checkpoint at or below the match, not
    // the first one the manifest lists.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    const N = 8;
    var tokens: [N * 128]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    {
        var tier = try DiskTier.init(testing.allocator, io, base, "fp-coldrank", 0, 128);
        defer tier.deinit();
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try fillCache(&cache, s, 3, N * 128, 8, 0.0, .float32);
        var srcs: [N][3]SSMCacheEntry = undefined;
        for (&srcs, 0..) |*src, i| src.* = buildHybridEntries(s, @floatFromInt((i + 1) * 1000), @floatFromInt((i + 1) * 2000));
        defer for (&srcs) |*src| freeHybridEntries(src);
        var cps: [N]transformer_mod.SSMCheckpoint = undefined;
        for (&cps, 0..) |*cp, i| cp.* = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[i], (i + 1) * 128, s);
        defer for (&cps) |*cp| cp.deinit(testing.allocator);
        _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, &cps, s);
        try testing.expectEqual(@as(usize, N), tier.entries.items[0].ssm_positions.len);
        const warm = tier.bestHybridMatch(&tokens, false, cache.config, tokens.len, &.{}).?;
        try testing.expectEqual(@as(u32, N * 128), warm.cp);
    }

    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-coldrank", 0, 128);
    defer tier2.deinit();
    try testing.expectEqual(@as(usize, 1), tier2.entryCount());
    try testing.expectEqual(@as(usize, N), tier2.entries.items[0].ssm_positions.len);
    const cold = tier2.bestHybridMatch(&tokens, false, kv_quant.KVQuantConfig.dense, tokens.len, &.{}).?;
    try testing.expectEqual(@as(u32, N * 128), cold.cp);
    try testing.expectEqual(@as(u32, N * 128), cold.usable);
}

test "DiskTier: a restore wider than the fd limit closes each chunk as it goes" {
    // Bar: restoring more chunk files than the soft RLIMIT_NOFILE allows open at once succeeds.
    mlx.installErrorHandler();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    // 600 tokens at 8 per chunk = 75 chunk files.
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-fdlimit", 0, 8);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    const m = tier.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, &.{}).?;
    tier.drainEntry(tier.entries.items[m.idx].id);

    const saved = try std.posix.getrlimit(.NOFILE);
    defer std.posix.setrlimit(.NOFILE, saved) catch {};
    var top: usize = 0;
    for (0..@min(saved.cur, 4096)) |fd| {
        if (std.c.fcntl(@intCast(fd), std.c.F.GETFD) != -1) top = fd;
    }
    try std.posix.setrlimit(.NOFILE, .{ .cur = top + 1 + 16, .max = saved.max });

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    const restored = tier.restoreInto(&cache2, m.idx, s);
    std.posix.setrlimit(.NOFILE, saved) catch {};
    try testing.expectEqual(@as(u32, 600), try restored);
    for ([_]u32{ 0, 7, 8, 333, 599 }) |pos| {
        try testing.expectEqual(try cacheValueAt(&cache, 2, pos, 5, s), try cacheValueAt(&cache2, 2, pos, 5, s));
    }
}

test "DiskTier: a failed restore drops the latch it raised and keeps a foreign one" {
    // Bar: the caller's cold-prefill fallback must not inherit this restore's MLX error.
    mlx.installErrorHandler();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-restore-latch", 0, 128);
    defer tier.deinit();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try fillCache(&cache, s, 2, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 13);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    const m = tier.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, &.{}).?;
    const id = tier.entries.items[m.idx].id;
    tier.drainEntry(id);
    var path_buf: [1024]u8 = undefined;
    const chunk = try std.fmt.bufPrint(&path_buf, "{s}/e{d}/c000002.safetensors", .{ tier.root, id });
    try std.Io.Dir.deleteFileAbsolute(io, chunk);

    var target = try KVCache.init(testing.allocator, 2);
    defer target.deinit();
    try testing.expectError(error.MlxError, tier.restoreInto(&target, m.idx, s));
    try testing.expect(!mlx.errorPending());

    mlx.latchErrorForTest("foreign pre-existing error");
    _ = tier.restoreInto(&target, m.idx, s) catch {};
    var msg: [512]u8 = undefined;
    try testing.expectEqualStrings("foreign pre-existing error", mlx.takeError(&msg).?);
}

test "DiskTier: in-place commits keep an entry's bytes equal to the files it owns" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-qsa-bill", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 900, 8, 0.0, .float32);
    var tokens: [900]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    const aux_shape = [_]c_int{ 1, 600, 8 };
    const pooled_shape = [_]c_int{ 1, 150, 8 };
    src[2].aux_state = makeArange(s, &aux_shape, 700.0);
    src[2].qsa_pooled = makeArange(s, &pooled_shape, 800.0);
    src[2].qsa_ratio = 4;
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 128, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 384, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 600, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(&cps, &src, s);
    // A fifth checkpoint with no QSA history: the append adds a file and leaves qsa.safetensors alone.
    var more = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 64, s),
    };
    defer for (&more) |*cp| cp.deinit(testing.allocator);

    const Owned = struct {
        // Every file in a non-sharing entry's dir is its own; meta.json is the manifest, never billed.
        fn bytes(t: *DiskTier, e: *const IndexEntry) !u64 {
            const dir = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}", .{ t.root, e.id });
            defer testing.allocator.free(dir);
            var d = try std.Io.Dir.openDirAbsolute(t.io, dir, .{});
            defer d.close(t.io);
            const meta = try d.statFile(t.io, "meta.json", .{});
            return dirBytes(t.io, dir, null) - meta.size;
        }
    };

    // Turn 1: 600 tokens land with four checkpoints and a QSA history file.
    _ = try tier.appendCommit(cache.entries, 600, cache.config, tokens[0..600], false, &cps, s);
    try testing.expect(tier.entries.items[0].qsa_history_bytes > 0);
    try testing.expectEqual(try Owned.bytes(&tier, &tier.entries.items[0]), tier.entries.items[0].bytes);

    // Turn 2: same tokens, an MTP snap and one more checkpoint -> the ssm/spec-only append.
    var mtp = try KVCache.init(testing.allocator, 1);
    defer mtp.deinit();
    try fillCache(&mtp, s, 1, 590, 8, 9.5, .float32);
    _ = try tier.appendCommitWithSpec(cache.entries, 600, cache.config, tokens[0..600], false, &.{}, &more, null, .{ .entries = mtp.entries, .step = mtp.step, .config = mtp.config, .base_pos = 0 }, s);
    try testing.expect(tier.entries.items[0].spec_bytes > 0);
    try testing.expectEqual(@as(usize, 5), tier.entries.items[0].ssm_positions.len);
    try testing.expectEqual(try Owned.bytes(&tier, &tier.entries.items[0]), tier.entries.items[0].bytes);
    try testing.expectEqual(tier.entries.items[0].bytes, tier.total_bytes);

    // Turn 3: the conversation grows to 900 tokens, again with no checkpoints -> extend in place.
    _ = try tier.appendCommit(cache.entries, 900, cache.config, &tokens, false, null, s);
    const e = &tier.entries.items[0];
    try testing.expectEqual(@as(u32, 900), e.kv_len);
    try testing.expect(e.qsa_history_bytes > 0);
    try testing.expectEqual(try Owned.bytes(&tier, e), e.bytes);
    try testing.expectEqual(e.bytes, tier.total_bytes);
}

test "hybrid lookup: a long match with no checkpoint below the fork is skipped, and says why" {
    // A deep entry that shares a long token prefix but has no checkpoint at or
    // below the shared prefix must lose the race to a shallower entry with a
    // restorable checkpoint, and the skip must be reportable: a 222k-token entry
    // matches 31944 tokens with its grid starting at 32768, so nothing it
    // persisted is restorable; the 122k entry (fork at 31794, 8192 grid) wins
    // with cp@24576.
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-skipdiag", 0, 1024);
    defer tier.deinit();

    const fork: usize = 31_944; // deep entry: first differing token
    const v8_fork: usize = 31_794; // shallow entry: an older injection offset
    const req_len: usize = 40_000;

    const req = try testing.allocator.alloc(u32, req_len);
    defer testing.allocator.free(req);
    for (req, 0..) |*t, i| t.* = @intCast(i + 1);

    // The deep donor: identical up to `fork`, checkpoints from 32768 upward.
    const deep_tokens = try testing.allocator.alloc(u32, 222_972);
    for (deep_tokens[0..fork], req[0..fork]) |*d, r| d.* = r;
    for (deep_tokens[fork..], fork..) |*d, i| d.* = @intCast(i + 500_000);
    const deep_cp = try testing.allocator.alloc(u32, 3);
    deep_cp[0] = 32_768;
    deep_cp[1] = 49_152;
    deep_cp[2] = 65_536;

    // The shallow donor: v8-style 8192 grid, forked 150 tokens earlier.
    const v8_tokens = try testing.allocator.alloc(u32, 122_880);
    for (v8_tokens[0..v8_fork], req[0..v8_fork]) |*d, r| d.* = r;
    for (v8_tokens[v8_fork..], v8_fork..) |*d, i| d.* = @intCast(i + 900_000);
    const v8_cp = try testing.allocator.alloc(u32, 4);
    v8_cp[0] = 8_192;
    v8_cp[1] = 16_384;
    v8_cp[2] = 24_576;
    v8_cp[3] = 32_768;

    try tier.entries.append(testing.allocator, try syntheticEntry(1_372, deep_tokens, deep_cp));
    try tier.entries.append(testing.allocator, try syntheticEntry(1_369, v8_tokens, v8_cp));

    const hm = tier.bestHybridMatch(req[0..req_len], false, kv_quant.KVQuantConfig.dense, @intCast(req_len - 1), &.{}).?;
    try testing.expectEqual(@as(usize, 1), hm.idx); // the v8 entry, not the deep one
    try testing.expectEqual(@as(u32, 24_576), hm.cp);
    try testing.expectEqual(@as(u32, @intCast(v8_fork)), hm.usable);
    // The skipped entry still reports the grid floor the request fell below.
    const deep_e = &tier.entries.items[0];
    const diag = hybridSkipDiagnosis(deep_e, fork, @intCast(fork), HYBRID_SKIP_DIAG_MIN_TOKENS).?;
    try testing.expectEqual(@as(u64, 1_372), diag.entry_id);
    try testing.expectEqual(@as(u32, @intCast(fork)), diag.shared);
    try testing.expectEqual(@as(u32, @intCast(fork)), diag.usable);
    try testing.expectEqual(@as(?u32, 32_768), diag.lowest_cp);
    // A checkpoint-less entry reports a null floor rather than a bogus one (the
    // log line says "no checkpoints on disk", not "the grid starts at 0")...
    const cpless_tokens = try testing.allocator.alloc(u32, fork);
    var cpless = try syntheticEntry(1_444, cpless_tokens, &[_]u32{});
    defer freeSyntheticEntry(&cpless);
    try testing.expectEqual(@as(?u32, null), hybridSkipDiagnosis(&cpless, fork, @intCast(fork), HYBRID_SKIP_DIAG_MIN_TOKENS).?.lowest_cp);
    // ...and a match below the reporting threshold stays silent (a short probe
    // grazing a deep entry is normal traffic, not a lost deep restore).
    try testing.expect(hybridSkipDiagnosis(deep_e, 4_096, 4_096, HYBRID_SKIP_DIAG_MIN_TOKENS) == null);
}

test "a persisted 75k entry keeps the dense low grid points 24576 and 32768" {
    // Gated generation delivers the first 65536 at 8192 spacing; turn appends
    // add end-of-prompt snapshots on top. Retention still caps one entry at
    // SSM_DISK_MAX_PER_ENTRY=16 — the dense low points must SURVIVE the
    // thinning next to the anchor pair (replace-and-retain, not net-new), so a
    // prompt that forked below the coarse grid still finds a deep cp on disk.
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-densegrid", 0, 1024);
    defer tier.deinit();
    tier.cp_thin = .min_span_recency;
    tier.ssm_max_per_entry = SSM_DISK_MAX_PER_ENTRY;
    tier.ssm_low_anchors = SSM_DISK_LOW_ANCHORS;

    // 8 dense grid points through 65536 + 10 per-turn end snapshots to 75302 = 18.
    const L: u32 = 75_332;
    const generated = [_]u32{
        8_192,  16_384, 24_576, 32_768, 40_960, 49_152, 57_344, 65_536,
        66_560, 67_584, 68_608, 69_632, 70_656, 71_680, 72_704, 73_728,
        74_752, 75_302,
    };
    const kept = try tier.ssmTargetPositions(&generated, &[_]transformer_mod.SSMCheckpoint{}, L);
    defer testing.allocator.free(kept);
    // Disk red line: never more than the per-entry cap.
    try testing.expectEqual(@as(usize, SSM_DISK_MAX_PER_ENTRY), kept.len);
    // The dense low grid survives: 24576 and 32768 are both on disk, the anchor
    // pair holds the floor, and the newest snapshot is always kept.
    try testing.expect(std.mem.indexOfScalar(u32, kept, 24_576) != null);
    try testing.expect(std.mem.indexOfScalar(u32, kept, 32_768) != null);
    try testing.expectEqual(@as(u32, 8_192), kept[0]);
    try testing.expectEqual(@as(u32, 16_384), kept[1]);
    try testing.expectEqual(@as(u32, 75_302), kept[kept.len - 1]);
}

test "a fork below a coarse grid's first multiple restores at 24576 once the dense low grid is persisted" {
    // The skip case with the fix in place: a request forking at 30060 against
    // a deep entry that persists the 8192-spaced low grid. `highestSsmPosAtOrBelow`
    // answers 24576 instead of null, the entry is no longer skipped, and the
    // restore depth is the dense anchor rather than nothing.
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-fork24576", 0, 1024);
    defer tier.deinit();

    const fork: usize = 30_060;
    const req_len: usize = 90_573;

    const req = try testing.allocator.alloc(u32, req_len);
    defer testing.allocator.free(req);
    for (req, 0..) |*t, i| t.* = @intCast(i + 1);

    // The same session, one turn later, persisted on the dense low grid.
    const deep_tokens = try testing.allocator.alloc(u32, 74_880);
    for (deep_tokens[0..fork], req[0..fork]) |*d, r| d.* = r;
    for (deep_tokens[fork..], fork..) |*d, i| d.* = @intCast(i + 500_000);
    const deep_cp = try testing.allocator.alloc(u32, 6);
    deep_cp[0] = 8_192;
    deep_cp[1] = 16_384;
    deep_cp[2] = 24_576;
    deep_cp[3] = 32_768;
    deep_cp[4] = 40_960;
    deep_cp[5] = 65_536;

    try tier.entries.append(testing.allocator, try syntheticEntry(1_459, deep_tokens, deep_cp));

    // The predicate the skip hinged on: 24576 at or below 30060, not null.
    try testing.expectEqual(@as(?u32, 24_576), tier.highestSsmPosAtOrBelow(0, @intCast(fork)));

    const hm = tier.bestHybridMatch(req[0..req_len], false, kv_quant.KVQuantConfig.dense, @intCast(req_len - 1), &.{}).?;
    try testing.expectEqual(@as(usize, 0), hm.idx);
    try testing.expectEqual(@as(u32, 24_576), hm.cp);
    try testing.expectEqual(@as(u32, @intCast(fork)), hm.usable);
}

/// Release what a `syntheticEntry` owns when it never made it into the tier (an
/// appended entry is released by `DiskTier.deinit` instead).
fn freeSyntheticEntry(e: *IndexEntry) void {
    testing.allocator.free(e.tokens);
    testing.allocator.free(e.chunk_bytes);
    testing.allocator.free(e.ssm_positions);
    testing.allocator.free(e.ssm_bytes);
    testing.allocator.free(e.media);
}

/// An in-memory `IndexEntry` for lookup-only tests: every owned slice comes from
/// `testing.allocator` so `DiskTier.deinit` frees exactly what it owns.
fn syntheticEntry(id: u64, tokens: []u32, ssm_positions: []u32) !IndexEntry {
    const chunk_bytes = try testing.allocator.alloc(u64, 1);
    chunk_bytes[0] = 0;
    const ssm_bytes = try testing.allocator.alloc(u64, ssm_positions.len);
    @memset(ssm_bytes, 0);
    return .{
        .id = id,
        .tokens = tokens,
        .kv_len = @intCast(tokens.len),
        .has_tools = false,
        .quant = kv_quant.KVQuantConfig.dense,
        .bytes = 0,
        .chunk_bytes = chunk_bytes,
        .ssm_positions = ssm_positions,
        .ssm_bytes = ssm_bytes,
        .media = try testing.allocator.alloc(MediaSpan, 0),
        .last_used = id,
    };
}

test "DiskTier: checkpoint thinning never removes the low grid anchors" {
    // When the cap forces drops, an unanchored thin migrates the grid floor
    // upward and leaves a request that diverged early with no anchor at all.
    // The two lowest grid points survive every thin (#794); the legacy
    // `.oldest` retention is untouched.
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-lowanchor", 0, 128);
    defer tier.deinit();
    tier.cp_thin = .min_span_recency;
    tier.ssm_max_per_entry = SSM_DISK_MAX_PER_ENTRY;
    tier.ssm_low_anchors = SSM_DISK_LOW_ANCHORS; // the gated wiring's setting

    // An 8192-token grid, deep enough to force 30 removals.
    const GRID: u32 = 8_192;
    const N: usize = 46;
    var positions: [N]u32 = undefined;
    for (&positions, 0..) |*p, i| p.* = @as(u32, @intCast((i + 1) * GRID));
    const L: u32 = @intCast(N * @as(usize, GRID));

    const kept = try tier.ssmTargetPositions(&positions, &[_]transformer_mod.SSMCheckpoint{}, L);
    defer testing.allocator.free(kept);
    try testing.expectEqual(SSM_DISK_MAX_PER_ENTRY, kept.len);
    // The anchor pair: 8192 and 16384, the only restore points for a shallow fork.
    try testing.expectEqual(@as(u32, GRID), kept[0]);
    try testing.expectEqual(@as(u32, 2 * GRID), kept[1]);
    // The newest checkpoint still anchors the warm-turn end.
    try testing.expectEqual(@as(u32, @intCast(N * @as(usize, GRID))), kept[kept.len - 1]);
    // Every other survivor is interior — the anchors did not simply push the
    // whole set down one notch.
    for (kept[2..]) |p| try testing.expect(p > 2 * GRID);

    // Repeated thins keep the anchors: the grid floor cannot creep upward turn
    // after turn, which is what emptied e1372's low grid.
    const round2 = try tier.ssmTargetPositions(kept, &[_]transformer_mod.SSMCheckpoint{}, L);
    defer testing.allocator.free(round2);
    try testing.expectEqual(@as(u32, GRID), round2[0]);
    try testing.expectEqual(@as(u32, 2 * GRID), round2[1]);

    // Anchors at 0 reproduce the plain selection for every short list: the scan
    // must not start at index 0, where the span's `k-1` underflows (the bug that
    // crashed the hot-cache thinning tests when the parameter first landed).
    var n: usize = 3;
    while (n <= 8) : (n += 1) {
        for ([_]transformer_mod.ThinPolicy{ .min_span, .min_span_recency, .oldest }) |policy| {
            try testing.expectEqual(
                transformer_mod.positionDropIndex(positions[0..n], policy),
                transformer_mod.positionDropIndexLowAnchored(positions[0..n], policy, 0),
            );
        }
        if (n >= 4) {
            const anchored = transformer_mod.positionDropIndexLowAnchored(positions[0..n], .min_span, 2);
            try testing.expect(anchored >= 2); // nothing below the anchors goes
            try testing.expect(anchored < n - 1); // and never the newest
        }
    }

    // The legacy arm keeps the highest N, exactly as before (opt-in change).
    var legacy = try DiskTier.init(testing.allocator, io, base, "fp-lowanchor-legacy", 0, 128);
    defer legacy.deinit();
    try testing.expectEqual(transformer_mod.ThinPolicy.oldest, legacy.cp_thin);
    const old_kept = try legacy.ssmTargetPositions(&positions, &[_]transformer_mod.SSMCheckpoint{}, L);
    defer testing.allocator.free(old_kept);
    try testing.expectEqual(SSM_DISK_MAX_PER_ENTRY_LEGACY, old_kept.len);
    try testing.expectEqualSlices(u32, positions[positions.len - SSM_DISK_MAX_PER_ENTRY_LEGACY ..], old_kept);

    // The knob is what moved the survivors: at 0 the same policy thins the
    // interior exactly as the spacing tests price it, and 16384 does NOT survive.
    var unanchored = try DiskTier.init(testing.allocator, io, base, "fp-lowanchor-off", 0, 128);
    defer unanchored.deinit();
    unanchored.cp_thin = .min_span_recency;
    unanchored.ssm_max_per_entry = SSM_DISK_MAX_PER_ENTRY;
    const spread = try unanchored.ssmTargetPositions(&positions, &[_]transformer_mod.SSMCheckpoint{}, L);
    defer testing.allocator.free(spread);
    try testing.expectEqual(@as(usize, SSM_DISK_MAX_PER_ENTRY), spread.len);
    try testing.expectEqual(@as(u32, GRID), spread[0]); // index 0 always survived
    try testing.expect(std.mem.indexOfScalar(u32, spread, 2 * GRID) == null);
}

// ── Module records (CPU tensors and real Writer/filesystem) ──

const ModuleSource = struct {
    const header = "test-codec-v1";
    const context: module_record.Context = .{ .identity = "weights:16:42;token-map:builtin", .validate = &validate };
    const tensors: []const module_record.Tensor = &.{.{ .name = "ring", .dtype = "F32", .shape = &.{4}, .bytes = 16 }};

    fn validate(_: ?*anyopaque, h: []const u8, _: *const module_record.Envelope) bool {
        return std.mem.eql(u8, h, header);
    }

    fn init(base: []const u8, fp: []const u8) !DiskTier {
        var tier = try DiskTier.initWithModule(testing.allocator, testing.io, base, fp, 2 * DISK_STORE_FLOOR, 512, context);
        tier.armTestSpace(1024 * DISK_STORE_FLOOR, 2048 * DISK_STORE_FLOOR);
        tier.enableBackgroundWriter();
        return tier;
    }

    fn register(tier: *DiskTier, n: u32) !u64 {
        const ids = try testing.allocator.alloc(u32, n);
        defer testing.allocator.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast(i + 7);
        return (try tier.registerModule(.{
            .tokens = ids, .prefix_key = 17, .has_tools = false, .quant = kv_quant.KVQuantConfig.dense,
            .header = header, .tensors = tensors,
        })) orelse error.ModuleRegistrationDeclined;
    }

    fn submit(tier: *DiskTier, id: u64) !void {
        const cpu = mlx.weightLoadStream();
        defer _ = mlx.mlx_stream_free(cpu);
        try testing.expectEqual(.progress, try tier.stageModulePart(id, &.{}, cpu));
        try testing.expectEqual(.progress, try tier.stageModulePart(id, &.{}, cpu));
        const data = [_]f32{ 1.25, -2.5, 3.75, 9 };
        const shape = [_]c_int{4};
        var list = std.ArrayList(DiskTier.NamedTensor).empty;
        defer tier.freeNamed(&list);
        const key = try testing.allocator.dupe(u8, "ring");
        const arr = mlx.mlx_array_new_data(@ptrCast(&data), &shape, 1, .float32);
        list.append(testing.allocator, .{ .key = key, .arr = arr }) catch |err| {
            testing.allocator.free(key);
            _ = mlx.mlx_array_free(arr);
            return err;
        };
        try testing.expectEqual(.progress, try tier.stageModulePart(id, list.items, cpu));
    }

    fn publish(tier: *DiskTier, id: u64) !void {
        try submit(tier, id);
        try testing.expectEqual(.done, try tier.submitModuleMeta(id));
    }

    fn path(tier: *DiskTier, id: u64, file: []const u8) ![]u8 {
        return std.fmt.allocPrint(testing.allocator, "{s}/e{d}/{s}", .{ tier.root, id, file });
    }
};

test "a module part failure retires only its immutable identity" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var tier = try ModuleSource.init(try tmpRoot(&tmp, testing.io, &buf), "r12");
    defer tier.deinit();
    const bad = try ModuleSource.register(&tier, 512);
    const good = try ModuleSource.register(&tier, 513);
    const fail = try std.fmt.allocPrint(testing.allocator, "/e{d}/m000.", .{bad});
    defer testing.allocator.free(fail);
    tier.writer.?.setPaused(true);
    tier.writer.?.injectFailure(fail, .write);
    try ModuleSource.publish(&tier, bad);
    try ModuleSource.publish(&tier, good);
    tier.writer.?.setPaused(false);
    tier.drainWriter();
    try testing.expectEqual(@as(usize, 1), tier.harvestWriteFailures());
    try testing.expectEqual(.failed, tier.moduleState(bad).?);
    try testing.expect(!tier.entryWholeOnDisk(bad));
    try testing.expect(tier.entryWholeOnDisk(good));
    try testing.expectEqual(@as(u64, 1), tier.module_export_losses_total);
    try testing.expectEqual(@as(usize, 0), tier.harvestWriteFailures());
}

test "metadata after a failed part never publishes and restart rejects it" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, testing.io, &buf);
    var tier = try ModuleSource.init(base, "r13");
    defer tier.deinit();
    const id = try ModuleSource.register(&tier, 512);
    tier.writer.?.setPaused(true);
    tier.writer.?.injectFailure("m000.", .write);
    try ModuleSource.publish(&tier, id);
    tier.writer.?.setPaused(false);
    tier.drainWriter();
    const meta = try ModuleSource.path(&tier, id, "meta.json");
    defer testing.allocator.free(meta);
    try testing.expect(fileSize(testing.io, meta) != null);
    try testing.expect(!tier.entryWholeOnDisk(id));
    try testing.expectEqual(@as(u64, 1), tier.module_export_losses_total);
    var reopened = try ModuleSource.init(base, "r13");
    defer reopened.deinit();
    try testing.expectEqual(@as(usize, 0), reopened.entryCount());
    try testing.expectEqual(@as(u64, 0), reopened.module_export_losses_total);
}

test "metadata submission and write failures leave a module unusable" {
    for ([_]disk_writer.FailAt{ .submit, .write }) |at| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        var tier = try ModuleSource.init(try tmpRoot(&tmp, testing.io, &buf), "r14");
        defer tier.deinit();
        const id = try ModuleSource.register(&tier, 512);
        try ModuleSource.submit(&tier, id);
        tier.writer.?.injectFailure("meta.json", at);
        if (at == .submit) {
            try testing.expectError(error.InjectedSubmitFailure, tier.submitModuleMeta(id));
        } else {
            try testing.expectEqual(.done, try tier.submitModuleMeta(id));
        }
        tier.drainWriter();
        try testing.expect(!tier.entryWholeOnDisk(id));
        try testing.expectEqual(.failed, tier.moduleState(id).?);
        try testing.expectEqual(@as(u64, 1), tier.module_export_losses_total);
    }
}

test "an empty writer between slices never completes a module export" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var tier = try ModuleSource.init(try tmpRoot(&tmp, testing.io, &buf), "r15");
    defer tier.deinit();
    const id = try ModuleSource.register(&tier, 512);
    try testing.expect(!tier.entryWholeOnDisk(id));
    try ModuleSource.submit(&tier, id);
    tier.drainWriter();
    try testing.expect(!tier.entryWritesPending(id));
    try testing.expect(!tier.entryWholeOnDisk(id));
    try testing.expectEqual(.exporting, tier.moduleState(id).?);
    tier.writer.?.setPaused(true);
    try testing.expectEqual(.done, try tier.submitModuleMeta(id));
    try testing.expect(!tier.entryWholeOnDisk(id));
    try testing.expectEqual(.submitted, tier.moduleState(id).?);
    tier.writer.?.setPaused(false);
    tier.drainWriter();
    try testing.expect(tier.entryWholeOnDisk(id));
    try testing.expectEqual(.committed, tier.moduleState(id).?);
}

test "scanning a module crash leftover removes the whole directory" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, testing.io, &buf);
    var tier = try ModuleSource.init(base, "r16");
    defer tier.deinit();
    const id = try ModuleSource.register(&tier, 512);
    try ModuleSource.submit(&tier, id);
    tier.drainWriter();
    var reopened = try ModuleSource.init(base, "r16");
    defer reopened.deinit();
    try testing.expectEqual(@as(usize, 0), reopened.entryCount());
    const part = try ModuleSource.path(&tier, id, "m000.safetensors");
    defer testing.allocator.free(part);
    try testing.expect(fileSize(testing.io, part) == null);
}

test "missing or truncated required module files reject the entire record" {
    for ([_][]const u8{ "tokens.bin", "module.header", "m000.safetensors", "meta.json" }) |file| {
        for ([_]bool{ false, true }) |truncate| {
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();
            var buf: [512]u8 = undefined;
            const base = try tmpRoot(&tmp, testing.io, &buf);
            var tier = try ModuleSource.init(base, "r17");
            defer tier.deinit();
            const id = try ModuleSource.register(&tier, 512);
            try ModuleSource.publish(&tier, id);
            tier.drainWriter();
            const path = try ModuleSource.path(&tier, id, file);
            defer testing.allocator.free(path);
            if (truncate) {
                const f = try std.Io.Dir.createFileAbsolute(testing.io, path, .{});
                f.close(testing.io);
            } else try std.Io.Dir.cwd().deleteFile(testing.io, path);
            var reopened = try ModuleSource.init(base, "r17");
            defer reopened.deinit();
            try testing.expectEqual(@as(usize, 0), reopened.entryCount());
        }
    }
}

test "a v10 module reopens and loads its complete CPU tensor inventory" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, testing.io, &buf);
    var tier = try ModuleSource.init(base, "r18");
    defer tier.deinit();
    const id = try ModuleSource.register(&tier, 512);
    try ModuleSource.publish(&tier, id);
    tier.drainWriter();
    var reopened = try ModuleSource.init(base, "r18");
    defer reopened.deinit();
    var prompt: [513]u32 = undefined;
    for (&prompt, 0..) |*token, i| token.* = @intCast(i + 7);
    var candidates = std.ArrayList(DiskTier.ModuleCandidate).empty;
    defer candidates.deinit(testing.allocator);
    try reopened.moduleCandidates(&prompt, false, kv_quant.KVQuantConfig.dense, &.{}, &candidates);
    try testing.expectEqual(@as(usize, 1), candidates.items.len);
    try testing.expectEqual(id, candidates.items[0].id);
    try testing.expectEqual(@as(u64, 17), candidates.items[0].prefix_key);
    const header = try reopened.readModuleHeader(id);
    defer testing.allocator.free(header);
    try testing.expectEqualStrings(ModuleSource.header, header);
    var parts = try reopened.loadModuleParts(id);
    defer reopened.freeNamed(&parts);
    try testing.expectEqual(@as(usize, 1), parts.items.len);
    try testing.expectEqualStrings("ring", parts.items[0].key);
    const data = mlx.mlx_array_data_float32(parts.items[0].arr) orelse return error.NoData;
    try testing.expectEqualSlices(f32, &.{ 1.25, -2.5, 3.75, 9 }, data[0..4]);
    try testing.expectEqual(reopened.total_bytes, reopened.physicalDiskBytes());
}

test "stable module IDs miss after retirement without touching a replacement" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var tier = try ModuleSource.init(try tmpRoot(&tmp, testing.io, &buf), "r26");
    defer tier.deinit();
    const old = try ModuleSource.register(&tier, 512);
    try ModuleSource.publish(&tier, old);
    tier.drainWriter();
    var prompt: [513]u32 = undefined;
    for (&prompt, 0..) |*token, i| token.* = @intCast(i + 7);
    var candidates = std.ArrayList(DiskTier.ModuleCandidate).empty;
    defer candidates.deinit(testing.allocator);
    try tier.moduleCandidates(&prompt, false, kv_quant.KVQuantConfig.dense, &.{}, &candidates);
    try testing.expectEqual(@as(usize, 1), candidates.items.len);
    const selected = candidates.items[0].id;
    try testing.expectEqual(old, selected);
    tier.retireModule(selected);
    tier.cleanupModules();
    const replacement = try ModuleSource.register(&tier, 513);
    try testing.expect(old != replacement);
    try testing.expectError(error.DiskCacheModuleMissing, tier.readModuleHeader(selected));
    try testing.expectError(error.DiskCacheModuleMissing, tier.loadModuleParts(selected));
    try testing.expectEqual(.registered, tier.moduleState(replacement).?);
    try testing.expectEqual(@as(u64, 0), tier.module_export_losses_total);
}

test "a newer module checkpoint preserves the older unfinished identity" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var tier = try ModuleSource.init(try tmpRoot(&tmp, testing.io, &buf), "r31");
    defer tier.deinit();
    const old = try ModuleSource.register(&tier, 512);
    const newer = try ModuleSource.register(&tier, 513);
    try testing.expect(old != newer);
    try testing.expectEqual(.registered, tier.moduleState(old).?);
    try ModuleSource.publish(&tier, old);
    try ModuleSource.publish(&tier, newer);
    tier.drainWriter();
    try testing.expect(tier.entryWholeOnDisk(old));
    try testing.expect(tier.entryWholeOnDisk(newer));
}

test "reservations never credit free space and active exports survive a lower cap" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var tier = try ModuleSource.init(try tmpRoot(&tmp, testing.io, &buf), "r32");
    defer tier.deinit();
    const id = try ModuleSource.register(&tier, 512);
    const reserved = tier.total_bytes;
    try testing.expect(reserved > 0);
    try testing.expectEqual(@as(u64, 0), tier.physicalDiskBytes());
    tier.armTestSpace(11 * DISK_STORE_FLOOR - 1, 100 * DISK_STORE_FLOOR);
    const ids = @as([512]u32, @splat(7));
    try testing.expect((try tier.registerModule(.{
        .tokens = &ids, .prefix_key = 18, .has_tools = false, .quant = kv_quant.KVQuantConfig.dense,
        .header = ModuleSource.header, .tensors = ModuleSource.tensors,
    })) == null);
    try testing.expect(tier.store_declined);
    tier.max_bytes = reserved - 1;
    tier.gcToBudget();
    try testing.expectEqual(.registered, tier.moduleState(id).?);
    try testing.expectEqual(reserved, tier.total_bytes);
    tier.armTestSpace(1024 * DISK_STORE_FLOOR, 2048 * DISK_STORE_FLOOR);
    const committed = try ModuleSource.register(&tier, 513);
    try ModuleSource.publish(&tier, committed);
    tier.drainWriter();
    try testing.expect(tier.entryWholeOnDisk(committed));
    tier.max_bytes = reserved;
    tier.gcToBudget();
    try testing.expectEqual(.registered, tier.moduleState(id).?);
    try testing.expect(tier.moduleState(committed) == null);
    try testing.expectEqual(reserved, tier.total_bytes);
}

test "a module larger than the entire budget declines before registration" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var tier = try ModuleSource.init(try tmpRoot(&tmp, testing.io, &buf), "r33");
    defer tier.deinit();
    tier.operator_cap = DISK_STORE_FLOOR;
    const ids = @as([512]u32, @splat(7));
    try testing.expect((try tier.registerModule(.{
        .tokens = &ids, .prefix_key = 18, .has_tools = false, .quant = kv_quant.KVQuantConfig.dense,
        .header = ModuleSource.header,
        .tensors = &.{.{ .name = "ring", .dtype = "F32", .shape = &.{DISK_STORE_FLOOR / 4}, .bytes = DISK_STORE_FLOOR }},
    })) == null);
    try testing.expectEqual(@as(usize, 0), tier.entryCount());
    try testing.expectEqual(@as(u64, 0), tier.total_bytes);
    try testing.expectEqual(@as(u64, 0), tier.module_export_losses_total);
}

test "a full disk after reservation fails once and cleanup releases remnants" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var tier = try ModuleSource.init(try tmpRoot(&tmp, testing.io, &buf), "r34");
    defer tier.deinit();
    const id = try ModuleSource.register(&tier, 512);
    tier.writer.?.setPaused(true);
    tier.writer.?.injectFailure("m000.", .write);
    try ModuleSource.publish(&tier, id);
    tier.writer.?.setPaused(false);
    tier.drainWriter();
    try testing.expect(!tier.entryWholeOnDisk(id));
    tier.cleanupModules();
    tier.cleanupModules();
    try testing.expectEqual(@as(u64, 0), tier.total_bytes);
    try testing.expectEqual(@as(u64, 1), tier.module_export_losses_total);
}

test "failed physical deletion retains liability and retries without recounting loss" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, testing.io, &buf);
    var tier = try ModuleSource.init(base, "r36");
    defer tier.deinit();
    const id = try ModuleSource.register(&tier, 512);
    try ModuleSource.submit(&tier, id);
    tier.drainWriter();
    const held = try std.fmt.allocPrint(testing.allocator, "{s}/held", .{base});
    defer testing.allocator.free(held);
    try std.Io.Dir.renameAbsolute(tier.root, held, testing.io);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "r36", .data = "blocked" });
    tier.cancelModule(id, .memory_pressure);
    const liability = tier.total_bytes;
    tier.cleanupModules();
    try testing.expect(liability > 0);
    try testing.expectEqual(liability, tier.total_bytes);
    try testing.expectEqual(.cancelled, tier.moduleState(id).?);
    try testing.expectEqual(@as(u64, 1), tier.module_export_losses_total);
    try tmp.dir.deleteFile(testing.io, "r36");
    try std.Io.Dir.renameAbsolute(held, tier.root, testing.io);
    tier.cleanupModules();
    try testing.expectEqual(@as(u64, 0), tier.total_bytes);
    try testing.expectEqual(@as(u64, 1), tier.module_export_losses_total);
}

test "v10 module records are isolated from every KV entry point" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var tier = try ModuleSource.init(try tmpRoot(&tmp, testing.io, &buf), "r41");
    defer tier.deinit();
    const id = try ModuleSource.register(&tier, 512);
    try ModuleSource.publish(&tier, id);
    tier.drainWriter();
    const idx = tier.indexOfId(id).?;
    const ids = tier.entries.items[idx].tokens;
    const q = kv_quant.KVQuantConfig.dense;
    try testing.expectEqual(@as(u8, 10), DiskTier.metaVersionFor(tier.entries.items[idx]));
    try testing.expect(tier.bestMatch(ids, false, q, &.{}) == null);
    try testing.expect(tier.bestHybridMatch(ids, false, q, 512, &.{}) == null);
    try testing.expect(tier.chunkShareDonor(ids, 512, false, q, &.{}) == null);
    try testing.expect(tier.fullPrefixEntryId(&.{}, 512, ids, false, q, &.{}) == null);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    try testing.expectError(error.DiskCacheWrongKind, tier.restoreInto(&cache, idx, cpu));
    try testing.expectError(error.DiskCacheWrongKind, tier.restorePrefixInto(&cache, idx, 512, cpu));
    try testing.expectError(error.DiskCacheWrongKind, tier.restoreIntoHybrid(&cache, &.{}, idx, 512, cpu));
    try testing.expectError(error.DiskCacheWrongKind, tier.restoreIntoHybridCovered(&cache, &.{}, idx, 512, 1, cpu));
    try testing.expectError(error.DiskCacheWrongKind, tier.restoreKvInto(&cache, &tier.entries.items[idx], 512, cpu));
    try testing.expect(tier.entryWholeOnDisk(id));
    _ = try tier.appendCommit(cache.entries, 512, q, ids, false, null, cpu);
    tier.drainWriter();
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    try testing.expect(tier.entryWholeOnDisk(id));
}

test "v2 through v9 KV scans retain contiguous chunk salvage" {
    for (2..10) |v| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try tmp.dir.createDirPath(testing.io, "kv/e1");
        const raw = @as([2400]u8, @splat(0));
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "kv/e1/tokens.bin", .data = &raw });
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "kv/e1/c000000.safetensors", .data = "good" });
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "kv/e1/c000001.safetensors", .data = "x" });
        const meta = try std.fmt.allocPrint(testing.allocator,
            "{{\"v\":{d},\"kv_len\":600,\"tokens\":600,\"has_tools\":false,\"scheme\":\"off\",\"bits\":0,\"group_size\":64,\"chunk_tokens\":512,\"chunk_bytes\":[4,4]{s}}}",
            .{ v, if (v == 9) ",\"media\":[[100,2]]" else "" });
        defer testing.allocator.free(meta);
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "kv/e1/meta.json", .data = meta });
        var buf: [512]u8 = undefined;
        var tier = try ModuleSource.init(try tmpRoot(&tmp, testing.io, &buf), "kv");
        defer tier.deinit();
        try testing.expectEqual(@as(usize, 1), tier.entryCount());
        try testing.expectEqual(@as(u32, 512), tier.entries.items[0].kv_len);
        try testing.expectEqual(.kv, tier.entries.items[0].kind);
    }
}

test "failure attribution overflow retires all unfinished module exports once" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var tier = try ModuleSource.init(try tmpRoot(&tmp, testing.io, &buf), "r44");
    defer tier.deinit();
    const a = try ModuleSource.register(&tier, 512);
    const b = try ModuleSource.register(&tier, 513);
    tier.writer.?.injectFailure("failure", .write);
    for (0..disk_writer.MAX_RECORDED_FAILURES + 1) |i| {
        const path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/failure{d}", .{ tier.root, a, i });
        tier.writer.?.submit(path, try testing.allocator.dupe(u8, "x"));
    }
    tier.drainWriter();
    _ = tier.harvestWriteFailures();
    try testing.expectEqual(.failed, tier.moduleState(a).?);
    try testing.expectEqual(.failed, tier.moduleState(b).?);
    try testing.expectEqual(@as(u64, 2), tier.module_export_losses_total);
    _ = tier.harvestWriteFailures();
    try testing.expectEqual(@as(u64, 2), tier.module_export_losses_total);
}

test "DiskTier chunk share: an heir hard-links the donor's checkpoints below the shared prefix and keeps them after the donor dies" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    chunk_share_override = true;
    defer chunk_share_override = null;
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssm-share", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520); // 4 whole chunks shared; the fork is at 520

    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 128, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 512, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 590, s), // above the fork: never linked
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, &cps, s);
    const donor_id = tier.entries.items[0].id;
    try testing.expectEqualSlices(u32, &[_]u32{ 128, 512, 590 }, tier.entries.items[0].ssm_positions);

    // The heir's own prefill captured nothing (cps = null): every checkpoint it holds is linked.
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, null, s);
    try testing.expectEqual(@as(usize, 2), tier.entryCount());
    const heir = &tier.entries.items[1];
    const heir_id = heir.id;
    try testing.expectEqualSlices(u32, &[_]u32{ 128, 512 }, heir.ssm_positions);
    // One inode, two links; the links bill 0, like inherited chunks.
    var pbuf: [1024]u8 = undefined;
    var hbuf: [1024]u8 = undefined;
    const dp = try std.fmt.bufPrint(&pbuf, "{s}/fp-ssm-share/e{d}/s{d:0>7}.safetensors", .{ base, donor_id, 512 });
    const hp = try std.fmt.bufPrint(&hbuf, "{s}/fp-ssm-share/e{d}/s{d:0>7}.safetensors", .{ base, heir_id, 512 });
    try testing.expectEqual(statFile(io, dp).?.inode, statFile(io, hp).?.inode);
    try testing.expectEqual(@as(u64, 2), @as(u64, @intCast(statFile(io, hp).?.nlink)));
    try testing.expectEqual(heir.chunk_bytes[4] + 600 * 4, heir.bytes);

    // A fresh scan re-validates the linked sizes and bills each inode once.
    {
        var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-ssm-share", 0, 128);
        defer tier2.deinit();
        try testing.expectEqual(tier.total_bytes, tier2.total_bytes);
    }

    // The donor dies (byte-budget LRU): the heir still restores at 512 for a fork at 520.
    const before = tier.total_bytes;
    tier.removeAt(0);
    try testing.expectEqual(@as(usize, 1), tier.entryCount());
    try testing.expectEqual(@as(?u32, 512), tier.highestSsmPosAtOrBelow(0, 520));
    // The linked checkpoint files stayed on disk, so removing the donor did not return their bytes.
    try testing.expect(statFile(io, hp) != null);
    try testing.expect(tier.total_bytes < before);
}

test "DiskTier chunk share: thinning a checkpoint the donor still links keeps the bill (a fresh scan agrees)" {
    // Retention drops a linked file from the heir while the donor still holds the inode: the volume gets nothing back.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    chunk_share_override = true;
    defer chunk_share_override = null;
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-ssm-thin", 0, 128);
    defer tier.deinit();
    tier.ssd_first = true;
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try fillCache(&cache, s, 3, 600, 8, 0.0, .float32);
    const toks = chunkShareTokens(520);

    var src = buildHybridEntries(s, 200.0, 600.0);
    defer freeHybridEntries(&src);
    var cps = [_]transformer_mod.SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 128, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 512, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.a, false, &cps, s);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, null, s);
    try testing.expectEqualSlices(u32, &[_]u32{ 128, 512 }, tier.entries.items[1].ssm_positions);

    // The heir's next checkpoint pushes both linked ones out (cap 1).
    tier.ssm_max_per_entry = 1;
    var top = [_]transformer_mod.SSMCheckpoint{try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 560, s)};
    defer top[0].deinit(testing.allocator);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &toks.b, false, &top, s);
    try testing.expectEqual(@as(usize, 1), tier.entries.items[1].ssm_positions.len);
    {
        var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-ssm-thin", 0, 128);
        defer tier2.deinit();
        try testing.expectEqual(tier2.total_bytes, tier.total_bytes);
    }
    // The donor dies: its checkpoints are now its own last links, and the bill still matches the files.
    tier.removeAt(0);
    {
        var tier3 = try DiskTier.init(testing.allocator, io, base, "fp-ssm-thin", 0, 128);
        defer tier3.deinit();
        try testing.expectEqual(tier3.total_bytes, tier.total_bytes);
    }
}

test "DiskTier restoreKvInto: incremental chunk restore stays well below 2x KV peak" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    const n_layers: u32 = 8;
    const total_toks: usize = 1024;
    const chunk_toks: u32 = 128;
    var tier = try DiskTier.init(testing.allocator, io, base, "fp-m1-peak", 0, chunk_toks);
    defer tier.deinit();
    tier.armTestSpace(1024 * 1024 * 1024, 2048 * 1024 * 1024);

    var toks: [total_toks]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(100 + i);
    {
        var src = try KVCache.init(testing.allocator, n_layers);
        defer src.deinit();
        try fillCache(&src, s, n_layers, total_toks, 128, 1.0, .bfloat16);
        // Re-shape with 8 heads (fillCache uses 1 head): build 8-head bf16 arrays directly.
        for (src.entries, 0..) |*e, li| {
            transformer_mod.resetKVEntry(e);
            const sh = [_]c_int{ 1, 8, total_toks, 128 };
            const val = mlx.mlx_array_new_float(@as(f32, @floatFromInt(li + 1)));
            defer _ = mlx.mlx_array_free(val);
            try mlx.check(mlx.mlx_full(&e.keys, &sh, 4, val, .bfloat16, s));
            try mlx.check(mlx.mlx_full(&e.values, &sh, 4, val, .bfloat16, s));
            e.offset = total_toks;
            e.initialized = true;
            try mlx.check(mlx.mlx_array_eval(e.keys));
            try mlx.check(mlx.mlx_array_eval(e.values));
        }
        src.step = total_toks;
        _ = try tier.appendCommit(src.entries, src.step, src.config, &toks, false, null, s);
    }

    _ = mlx.mlx_clear_cache();
    var active_before: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&active_before));
    try mlx.check(mlx.mlx_reset_peak_memory());

    var dst = try KVCache.init(testing.allocator, n_layers);
    defer dst.deinit();
    const restored_n = try tier.restoreInto(&dst, 0, s);
    try testing.expectEqual(@as(u32, @intCast(total_toks)), restored_n);
    try testing.expectEqual(total_toks, dst.step);

    var peak_after: usize = 0;
    try mlx.check(mlx.mlx_get_peak_memory(&peak_after));
    const dst_bytes: usize = @intCast(dst.residentBytes());
    const peak_delta: usize = peak_after -| active_before;
    const chunk_bytes: usize = dst_bytes / 10; // 128 / 1280 = 1/10 of dst capacity (4 MiB)
    // The bar: the destination plus a few chunks, where a full concat holds every chunk at once.
    try testing.expect(dst_bytes >= 38 * 1024 * 1024);
    try testing.expect(peak_delta < dst_bytes + 3 * chunk_bytes);
}

test "SSD spec sidecar: a restored prefix and its new tail survive a restart" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);
    var trunk = try KVCache.init(testing.allocator, 1);
    defer trunk.deinit();
    try fillCache(&trunk, s, 1, 600, 8, 0, .float32);
    var hist = try KVCache.init(testing.allocator, 1);
    defer hist.deinit();
    try fillCache(&hist, s, 1, 512, 8, 1.5, .float32);
    var snap = try hist.snapshot();
    defer snap.deinit();
    try hist.restore(&snap);
    hist.split_prefix_enabled = true;
    hist.min_split_prefix = 512;
    try fillCacheSpan(&hist, s, 1, 512, 600, 8, 1.5, .float32, null);
    try testing.expectEqual(512, hist.entries[0].prefix_len);

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i);
    {
        var tier = try DiskTier.init(testing.allocator, io, base, "split", 0, 128);
        defer tier.deinit();
        _ = try tier.appendCommitWithSpec(trunk.entries, trunk.step, trunk.config, &tokens, false, &.{}, null, .{ .entries = hist.entries, .step = 500, .config = hist.config, .base_pos = 0 }, .{ .entries = hist.entries, .step = 590, .config = hist.config, .base_pos = 0 }, s);
    }
    var tier = try DiskTier.init(testing.allocator, io, base, "split", 0, 128);
    defer tier.deinit();
    const m = tier.bestMatch(&tokens, false, trunk.config, &.{}).?;
    var dst = try KVCache.init(testing.allocator, 1);
    defer dst.deinit();
    for ([_]SpecKind{ .dflash, .mtp }, [_]u32{ 500, 590 }) |kind, step| {
        var loaded = tier.loadSpecSnap(m.idx, kind, 1, hist.config) orelse return error.TestExpectedSpecSnap;
        defer loaded.snap.deinit();
        try dst.restore(&loaded.snap);
        try testing.expectEqual(step, dst.step);
        for ([_]u32{ 0, 499, 511, 512, 589 }) |pos| {
            if (pos >= step) continue;
            const want: f32 = @as(f32, @floatFromInt(pos * 8 + 3)) + 1.5;
            try testing.expectEqual(want, try cacheValueAt(&dst, 0, pos, 3, s));
            try testing.expectEqual(-want, try cacheBufValueAt(&dst, 0, pos, 3, s, true));
        }
    }
}

test "SSD spec sidecar: corrupt spec.safetensors returns null without leaking MLX error latch" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-spec-corrupt-latch", 0, 128);
    defer tier.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try fillCache(&cache, s, 1, 600, 8, 0.0, .float32);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 300);
    const mtp = SpecCommit{ .entries = cache.entries, .step = 599, .config = cache.config, .base_pos = 0 };
    _ = try tier.appendCommitWithSpec(cache.entries, cache.step, cache.config, &tokens, false, &.{}, null, null, mtp, s);

    const eid = tier.entries.items[0].id;
    const corrupt_path = try std.fmt.allocPrint(testing.allocator, "{s}/e{d}/spec.safetensors", .{ tier.root, eid });
    defer testing.allocator.free(corrupt_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = corrupt_path, .data = "NOT-VALID-SAFETENSORS" });

    mlx.installErrorHandler();
    try testing.expect(!mlx.errorPending());
    defer mlx.dropLatchedErrorUnless(false);
    const loaded = tier.loadSpecSnap(0, .mtp, 1, kv_quant.KVQuantConfig.dense);
    try testing.expect(loaded == null);
    try testing.expect(!mlx.errorPending());
}

test "DiskTier manifestQuant: accepts sym_i8 gs=16 and rejects mismatched bits/group_size" {
    const parseQ = struct {
        fn run(json: []const u8) !?kv_quant.KVQuantConfig {
            var p = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
            defer p.deinit();
            return manifestQuant(p.value.object);
        }
    }.run;
    try testing.expectEqual(@as(?kv_quant.KVQuantConfig, kv_quant.KVQuantConfig.symI8()), try parseQ(
        \\{"scheme":"sym_i8","bits":8,"group_size":16}
    ));
    try testing.expectEqual(@as(?kv_quant.KVQuantConfig, null), try parseQ(
        \\{"scheme":"sym_i8","bits":8,"group_size":64}
    ));
    try testing.expectEqual(@as(?kv_quant.KVQuantConfig, null), try parseQ(
        \\{"scheme":"sym_i8","bits":4,"group_size":16}
    ));
    try testing.expectEqual(@as(?kv_quant.KVQuantConfig, kv_quant.KVQuantConfig.affine(8)), try parseQ(
        \\{"scheme":"affine","bits":8,"group_size":64}
    ));
}

test "DiskTier sym_i8: persists and restores 4-tensor chunks (k, v, ks, vs) without biases" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = try tmpRoot(&tmp, io, &buf);

    var tier = try DiskTier.init(testing.allocator, io, base, "fp-sym8", 0, 256);
    defer tier.deinit();
    tier.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);

    const cfg = kv_quant.KVQuantConfig.symI8();
    var src_cache = try KVCache.initWithConfig(testing.allocator, 1, cfg);
    defer src_cache.deinit();
    const shape = [_]c_int{ 1, 2, 512, 64 };
    var k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k);
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    try mlx.check(mlx.mlx_ones(&k, &shape, 4, .bfloat16, s));
    try mlx.check(mlx.mlx_ones(&v, &shape, 4, .bfloat16, s));
    {
        var dv = try src_cache.update(0, k, v, s, 0);
        dv.deinit();
    }
    var tokens: [512]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 1);
    const outcome = try tier.appendCommit(src_cache.entries, src_cache.step, cfg, &tokens, false, null, s);
    try testing.expectEqual(PersistOutcome.persisted, outcome);

    // Fresh scan from disk recovers sym_i8 entry and isolates it from affine(8) / dense.
    var tier2 = try DiskTier.init(testing.allocator, io, base, "fp-sym8", 0, 256);
    defer tier2.deinit();
    try testing.expect(tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.affine(8), &.{}) == null);
    try testing.expect(tier2.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, &.{}) == null);
    const m = tier2.bestMatch(&tokens, false, cfg, &.{}).?;
    try testing.expectEqual(@as(u32, 512), m.usable);

    var dst_cache = try KVCache.initWithConfig(testing.allocator, 1, cfg);
    defer dst_cache.deinit();
    _ = try tier2.restoreInto(&dst_cache, m.idx, s);
    try testing.expectEqual(@as(usize, 512), dst_cache.step);
    try testing.expect(dst_cache.entries[0].initialized);
    try testing.expect(dst_cache.entries[0].keys_biases.ctx == null);
    try testing.expect(dst_cache.entries[0].values_biases.ctx == null);
    try testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(dst_cache.entries[0].keys));
    try testing.expectEqual(mlx.mlx_dtype.float16, mlx.mlx_array_dtype(dst_cache.entries[0].keys_scales));
    var dv = try dst_cache.denseView(0, s);
    defer dv.deinit();
    try testing.expect(dv.isSym8());
    try mlx.check(mlx.mlx_array_eval(dv.k));
    try mlx.check(mlx.mlx_array_eval(dv.v));
}
