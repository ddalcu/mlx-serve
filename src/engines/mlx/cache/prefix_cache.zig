//! Plan 03 — hot prefix cache (Phase 1).
//!
//! Replaces the legacy single-slot `cached_prompt_ids` with a small bounded
//! LRU keyed by `(prompt_ids ++ generated_ids, has_tools)`. Each entry owns a
//! `KVCacheSnapshot` of the live cache at the moment the request finished —
//! refcount-shared handles point at the GPU buffers that filled positions
//! 0..len. On a new request we longest-prefix match across entries, restore
//! the best one back into `xfm.cache`, and let the existing
//! truncate-then-prefill path handle the diverged tail.
//!
//! Hybrid SSM/conv architectures (qwen3_5/qwen3_5_moe/qwen3_next/nemotron_h/
//! lfm2) are excluded in v1: their recurrent state can't be rolled back, so
//! prefix reuse must reset on any divergence anyway. Plan 03's spec calls
//! these "hot tier only" — meaning we keep the single-slot path for them.
//! `HotPrefixCache.shouldUse(config)` returns false for those archs.

const std = @import("std");
const Qwen4Trunk = @import("../../../plugins/qwen4_exp/trunk.zig").Trunk;
const qsaTestAppendPool = @import("../../../plugins/qwen4_exp/qsa/history.zig").qsaTestAppendPool;
const env = @import("../../../env.zig");
const mlx = @import("../../../mlx/ffi.zig");
const system = @import("../../../sdk/util/system.zig");
const transformer_mod = @import("../transformer.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const kv_quant = @import("kv_quant.zig");
const kv_disk_cache = @import("ssd/disk_tier.zig");
const session_index_mod = @import("ssd/session_index.zig");
const boundary_mod = @import("boundary.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const log = @import("../../../sdk/util/log.zig");
const token_scan = @import("../../../sdk/util/token_scan.zig");
const crt = @import("../../../sdk/util/crt.zig");
const restore_dump = @import("restore_dump.zig");
const plugin_driver = @import("../plugin/driver.zig");
const tensor_prefix = @import("../cluster/tensor_prefix.zig");
const plugin_abi = @import("../../../abi/plugin.zig");
const Array = @import("../../../mlx/ops.zig").Array;

const KVCache = transformer_mod.KVCache;
const KVCacheSnapshot = transformer_mod.KVCacheSnapshot;
const SSMCacheEntry = transformer_mod.SSMCacheEntry;
const SSMCheckpoint = transformer_mod.SSMCheckpoint;
const restoreSsmCheckpoint = transformer_mod.restoreSsmCheckpoint;
const applyQsaHistoryAt = transformer_mod.applyQsaHistoryAt;
const checkpointHasQsaPooled = transformer_mod.checkpointHasQsaPooled;
const checkpointListHasQsaPooled = transformer_mod.checkpointListHasQsaPooled;
const sliceQsaHistoryOntoCheckpoint = transformer_mod.sliceQsaHistoryOntoCheckpoint;
const keepOnlyLatestQsaHistory = transformer_mod.keepOnlyLatestQsaHistory;
const entriesHaveQsaHistory = transformer_mod.entriesHaveQsaHistory;
const qsaRestoreSatisfiesForward = transformer_mod.qsaRestoreSatisfiesForward;
const ssmCheckpointBytes = transformer_mod.ssmCheckpointBytes;

/// Minimum forwarded-prefix length for committing a CANCELLED prefill
/// (client disconnect mid-prefill). Below this an entry is LRU pollution —
/// chat-template prologues (Gemma=12, Qwen=8, Llama=4 tokens) are identical
/// across every request and "reusable" only in a worthless sense. Same
/// rationale as the llama session pool's `min_prefix_to_claim`, applied at
/// commit time instead of claim time.
pub const MIN_CANCELLED_COMMIT_TOKENS: usize = 256;

/// Media span identity lives at the disk tier (its v9 records carry spans);
/// re-exported here — the RAM tier and every caller speak this name.
pub const MediaSpan = kv_disk_cache.MediaSpan;
pub const mediaSharedBound = kv_disk_cache.mediaSharedBound;
pub const spansBelow = kv_disk_cache.spansBelow;

fn firstSpanStart(spans: []const MediaSpan) ?usize {
    return if (spans.len > 0) spans[0].start else null;
}

fn dupeEntryKeys(allocator: std.mem.Allocator, tokens: []const u32, media: []const MediaSpan) !struct { []u32, []MediaSpan } {
    const t = try allocator.dupe(u32, tokens);
    errdefer allocator.free(t);
    return .{ t, try allocator.dupe(MediaSpan, media) };
}

/// Why a lookup that found a real raw token match still restored nothing.
/// `findBestRestorableMatch` `continue`s every candidate whose highest SSM
/// checkpoint sits past the shared prefix, so a hybrid lookup can return null
/// with a 393k-token raw match behind it — and the `match == null` arm used to
/// log NOTHING, leaving a 560 s cold prefill with no `[hot-cache]` line at all.
/// Pure so the policy is unit-testable without a cache.
pub const MissKind = enum {
    /// Nothing worth naming: no key-compatible entry, or a shared prefix under
    /// the commit floor. An ordinary cold start; stays quiet.
    cold,
    /// Entries shared a real prefix and not one of them could restore it.
    /// This is the expensive miss and it owes a line.
    no_checkpoint,
};

/// What `findBestRestorableMatch` saw before its restorability filter ran:
/// how many key-compatible entries it considered and the longest RAW token
/// match among them. The filter's `continue`s destroy both, which is why a
/// hybrid miss could not name itself.
pub const MatchProbe = struct { candidates: usize = 0, best_raw: usize = 0 };

pub fn missKind(candidates: usize, best_raw: usize) MissKind {
    if (candidates == 0) return .cold;
    if (best_raw < MIN_CANCELLED_COMMIT_TOKENS) return .cold;
    return .no_checkpoint;
}

/// The most tokens either side of one respelled span may take.
const RESPELL_MAX_TOKENS = 64;

/// A prompt `respell` changed, with its media items and M-RoPE positions where the new spelling puts them. Caller owns all.
pub const Respelled = struct { ids: []u32, media: []MediaSpan, mrope: ?[]i32 };

/// `prompt` spelled as `entry` spells the bytes they share, or null when nothing changes. A sampled answer need not
/// use the tokenizer's canonical tokens (" ----" "--------" where encoding the text gives " " "--------" "----"), so its
/// re-rendered turn left the cache inside that answer. `spelling.tokenSpelling(id)` is a token's text, null for a
/// special token, which never respells; a media item (`media`, the prompt's) moves with the run it sits in.
/// `mrope` is the prompt's flat `[3 x len]` position table, if it has one; its decode delta still holds.
pub fn respell(allocator: std.mem.Allocator, entry: []const u32, prompt: []const u32, media: []const MediaSpan, mrope: ?[]const i32, spelling: anytype) !?Respelled {
    var i = std.mem.indexOfDiff(u32, entry, prompt) orelse return null;
    var span = sameBytes(entry[i..], prompt[i..], spelling) orelse return null;
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(allocator);
    const moved = try allocator.alloc(MediaSpan, media.len);
    errdefer allocator.free(moved);
    for (moved, media) |*m, src| m.* = .{ .start = std.math.maxInt(u32), .key = src.key };
    // The prompt token each output token stands for: all of a respelled run stands for the run's first.
    var from: std.ArrayList(u32) = .empty;
    defer from.deinit(allocator);
    try copyRun(allocator, &out, &from, prompt, 0, i, media, moved);
    var j = i;
    while (true) {
        try out.appendSlice(allocator, entry[i..][0..span[0]]);
        try from.appendNTimes(allocator, @intCast(j), span[0]);
        i += span[0];
        j += span[1];
        const k = std.mem.indexOfDiff(u32, entry[i..], prompt[j..]) orelse break;
        try copyRun(allocator, &out, &from, prompt, j, k, media, moved);
        i += k;
        j += k;
        span = sameBytes(entry[i..], prompt[j..], spelling) orelse break;
    }
    try copyRun(allocator, &out, &from, prompt, j, prompt.len - j, media, moved);
    // An item that starts inside a respelled run has no place in the new spelling.
    for (moved) |m| if (m.start == std.math.maxInt(u32)) {
        allocator.free(moved);
        out.deinit(allocator);
        return null;
    };
    // A position moves with its token; a respelled run is plain text, so it counts on from where it started.
    const table: ?[]i32 = if (mrope) |sent| table: {
        const n = from.items.len;
        const t = try allocator.alloc(i32, 3 * n);
        for (from.items, 0..) |f, at| for (0..3) |axis| {
            t[axis * n + at] = sent[axis * prompt.len + f] + @as(i32, @intCast(at)) - @as(i32, @intCast(f));
        };
        break :table t;
    } else null;
    errdefer if (table) |t| allocator.free(t);
    return .{ .ids = try out.toOwnedSlice(allocator), .media = moved, .mrope = table };
}

/// Appends `prompt[from..][0..len]` to `out`; an item of `media` starting in it lands at its new place in `moved`.
fn copyRun(allocator: std.mem.Allocator, out: *std.ArrayList(u32), sources: *std.ArrayList(u32), prompt: []const u32, from: usize, len: usize, media: []const MediaSpan, moved: []MediaSpan) !void {
    for (media, moved) |m, *to| if (m.start >= from and m.start < from + len) {
        to.start = @intCast(m.start - from + out.items.len);
    };
    try out.appendSlice(allocator, prompt[from..][0..len]);
    for (from..from + len) |f| try sources.append(allocator, @intCast(f));
}

/// The shortest token runs at the head of `a` and `b` that spell the same bytes, as their lengths.
fn sameBytes(a: []const u32, b: []const u32, spelling: anytype) ?[2]usize {
    var n: [2]usize = .{ 0, 0 };
    var rest: [2][]const u8 = .{ "", "" };
    const sides = [2][]const u32{ a, b };
    while (true) {
        for (0..2) |s| if (rest[s].len == 0) {
            if (n[s] == @min(sides[s].len, RESPELL_MAX_TOKENS)) return null;
            rest[s] = spelling.tokenSpelling(sides[s][n[s]]) orelse return null;
            if (rest[s].len == 0) return null;
            n[s] += 1;
        };
        const k = @min(rest[0].len, rest[1].len);
        if (!std.mem.eql(u8, rest[0][0..k], rest[1][0..k])) return null;
        rest = .{ rest[0][k..], rest[1][k..] };
        if (rest[0].len == 0 and rest[1].len == 0) return n;
    }
}

/// Why an oversized commit retained nothing; three outcomes used to print one identical line.
pub const TrimDecline = enum {
    no_restorable_prefix,
    snapshot_copy_failed,
    checkpoint_list_copy_failed,
    qsa_history_slice_failed,

    pub fn reason(self: TrimDecline) []const u8 {
        return switch (self) {
            .no_restorable_prefix => "no restorable prefix fits the budget",
            .snapshot_copy_failed => "every trimmed KV copy failed",
            .checkpoint_list_copy_failed => "the trimmed checkpoint list copy failed",
            .qsa_history_slice_failed => "the QSA indexer history could not be carried onto the kept checkpoint",
        };
    }
};

/// Outcome of a cache commit, so callers can log the truth. A budget
/// decline used to exit `commitWithMediaState` via plain return and the
/// scheduler logged "committed N/M" for it (a 122k agent
/// session cold-prefilled ~95k tokens per retry while the log claimed
/// cancelled-prefill commits every time).
pub const CommitStatus = union(enum) {
    /// Entry committed (inserted or replaced) at this many tokens — the
    /// post-trim EFFECTIVE length, never the candidate's forwarded length.
    ok: usize,
    /// Full state captured for the SSD tier; no idle RAM entry retained.
    disk_only: usize,
    /// The budget decline kept a resident entry that already covers this
    /// many tokens; the longer candidate was discarded (details logged).
    kept_resident: usize,
    /// Declined: oversized with no restorable trim under the budget, or the
    /// trim copy failed. The decline site logs the reason.
    declined,
};

pub const ModuleCommit = struct {
    n: usize,
    entry_id: u64,
    /// Sequence published for a tagged prompt boundary. Zero means no tip was published.
    seq: u64 = 0,
    /// The entry's record on the SSD tier, which outlives the entry. Never reused.
    disk_id: ?u64 = null,
};

/// A committed prompt boundary: its session order, its entry and its SSD record, empty when the cache declined it.
pub const ModuleBoundary = struct { seq: u64 = 0, entry_id: u64 = 0, disk_id: ?u64 = null };

pub const ModuleCommitStatus = union(enum) {
    ok: ModuleCommit,
    declined,
};

/// Result of a cache lookup. Tells the caller how many tokens of `prompt_ids`
/// are already in the live cache after a successful restore — the caller
/// then prefills only the trailing diverged tokens (`prompt_ids[matched..]`).
pub const LookupResult = struct {
    /// Tokens already in the live cache. Caller prefills `prompt_ids[matched..]`.
    matched: usize,
    /// Did the restore land on an entry whose tokens span the FULL new prompt?
    /// Then identical-re-issue logic kicks in (truncate to len-1 and re-forward
    /// the last token), matching the existing reuseKVCache behavior.
    full_match: bool,
    /// Non-null iff a DFlash assistant context was restored into the caller's
    /// target: the absolute trunk position its index 0 represents, with
    /// `base + cache.step == matched` on return. Both tiers serve it (the
    /// SSD tier persists the snapshot in the v4 spec sidecar). Null on EVERY
    /// other path (no target, no payload, miss) and the target is untouched —
    /// the caller then starts the assistant blind at `matched`.
    dflash_base: ?usize = null,
    /// Same contract for the MTP head's committed-history cache: the head's
    /// history is built from trunk hiddens, and a restore forwards NOTHING —
    /// without this every reused prefix drafts against an empty history
    /// (measured on Qwen3.6-27B echo: ~70 → ~38 tok/s on warm repeats).
    mtp_base: ?usize = null,
    /// Did this restore check out its entry (`checkoutEligible`)? Only then does the first
    /// append donate in place; every other restore is a refcount share copied by that append.
    checked_out: bool = false,
    /// Did a disk restore hand the slot rows it owns outright? The restore copies its chunks
    /// into slot-held arrays, so those rows are the slot's own without a RAM entry moving.
    slot_owned: bool = false,
    /// `Entry.id` of the RAM entry restored from; 0 = none.
    entry_id: u64 = 0,
};

/// Borrowed from a loaded transformer. Its plugin binding must stay unchanged until cache deinit.
/// All cache operations and callbacks run on the inference thread, before the transformer unloads.
pub const ModuleBinding = struct {
    xfm: *const transformer_mod.Transformer,
    aux: plugin_driver.AuxBinding,
    peer: ?*@import("../cluster/distributed.zig").Peer = null,
    /// The live slot a commit's snapshot is of, for the other ranks to take theirs from.
    slot: u32 = 0,
    /// What the request changes about the model's state (a directional ablation's key; 0 = nothing): folded into every
    /// prefix key it stores and looks up (`variantKey`), so an entry is restored only by a request of the same variant.
    variant: u64 = 0,

    /// Null unless the auxiliary table is complete and this loaded instance permits caching.
    pub fn init(xfm: *const transformer_mod.Transformer) ?ModuleBinding {
        const aux = plugin_driver.auxBinding(xfm) orelse return null;
        if (!plugin_driver.auxEnabled(xfm)) return null;
        const peer = plugin_driver.tensorPeer(xfm);
        return .{ .xfm = xfm, .aux = aux, .peer = if (peer) |p| (if (p.mirror_prefix) p else null) else null };
    }

    pub fn forVariant(xfm: *const transformer_mod.Transformer, variant: u64) ?ModuleBinding {
        var b = init(xfm) orelse return null;
        b.variant = variant;
        return b;
    }

    /// Whether an entry may serve a prompt that leaves it. A group has no message for the cut a plugin makes; the
    /// host's KV is cut by the restore itself.
    fn cuts(b: ModuleBinding) bool {
        return b.peer == null or b.xfm.plugin.?.host_prefix != null;
    }

    fn same(a: ModuleBinding, b: ModuleBinding) bool {
        return a.xfm == b.xfm and a.aux.model == b.aux.model and a.aux.hooks == b.aux.hooks and a.variant == b.variant;
    }
};

/// A plugin's prefix key under a request variant (`ModuleBinding.variant`); variant 0 is the key itself.
pub fn variantKey(key: u64, variant: u64) u64 {
    if (variant == 0) return key;
    return key ^ std.hash.Wyhash.hash(0x7661_7269_616e_74, std.mem.asBytes(&variant));
}

/// A selection survives eviction by carrying identity, never an index into the entry array.
pub const ModuleMatch = struct {
    source: enum { ram, disk } = .ram,
    entry_id: u64 = 0,
    disk_id: u64 = 0,
    n: usize,
    prefix_key: u64,
    /// Past 0, the entry outruns the prompt or leaves it: the most of it the prompt shares, restored through a cut the
    /// plugin makes of its snapshot (`restoreModuleCut`). `n` is that many tokens until the plugin says where it cut.
    cut: usize = 0,
};

/// The start `ids` shares with another prompt; nothing where the other holds all of it, which its own boundary serves.
pub fn sharedStart(other: []const u32, ids: []const u32) usize {
    // The other prompt needs a token past the start to run.
    const n = @min(token_scan.commonPrefixLen(u32, other, ids), other.len -| 1);
    return if (n + 1 >= ids.len) 0 else n;
}

/// What restoring through a cut costs, in prompt tokens: the plugin rebuilds what the cut dropped (DeepSeek-V4.1
/// replays a window through every layer), so a whole entry within this many tokens of the cut is the better restore.
pub const MODULE_CUT_COST: usize = 512;

/// `quiet`: the only records owed are module tips still inside their quiet period.
pub const FlushResult = enum { progress, busy, quiet, done };

pub const ModulePayload = struct {
    binding: ModuleBinding,
    snapshot: plugin_abi.Handle,
    n: usize,
    prefix_key: u64,
    aux_bytes: u64,
    mirror_id: u64 = 0,
    disk_id: ?u64 = null,
    /// Past 0, a decode-end entry: the length of the prompt its generated tail follows. RAM only: the SSD keeps a
    /// conversation's prompt boundary, which every later turn extends whatever its template makes of the tail.
    tail_from: usize = 0,
    /// A decode-end entry's session: the X-Session-Key of the request that committed it, 0 when untagged. A session
    /// export sends only its own session's tail (`ramTailOfTip`).
    session: u64 = 0,
    /// The session seq returned by this request's boundary commit, or 0 when it published no tip.
    /// Only the tip with this seq exports the tail.
    boundary_seq: u64 = 0,
    /// The request that read this prompt is still answering (`holdModuleBoundary`).
    answering: bool = false,
    /// The start of several prompts (`holdSharedStart`), no rung of the ones that extend it.
    shared: bool = false,
};

const ModuleRequest = struct { binding: ModuleBinding, media_rows: ?Array, cuts: bool = true };

/// Bounded caller storage; only the selected part transfers references into the tier.
pub const ModuleExport = struct {
    tensors: [1024]plugin_abi.AuxTensor = undefined,
    names: [kv_disk_cache.module_record.MAX_ENVELOPE_BYTES]u8 = undefined,
    header: [kv_disk_cache.module_record.MAX_HEADER_BYTES]u8 = undefined,
    out: plugin_abi.AuxExport = .{},

    pub fn create(a: std.mem.Allocator, m: ModulePayload) !*ModuleExport {
        const self = try a.create(ModuleExport);
        self.* = .{};
        self.out = .{
            .tensors = &self.tensors,
            .tensor_cap = self.tensors.len,
            .names = &self.names,
            .names_cap = self.names.len,
            .header = &self.header,
            .header_cap = self.header.len,
        };
        errdefer self.destroy(a);
        if (!plugin_driver.auxExportArrays(m.binding.xfm, m.snapshot, &self.out).isOk()) return error.ModuleExportFailed;
        if (self.out.tensor_len == 0 or self.out.tensor_len > self.tensors.len or
            self.out.names_len > self.names.len or self.out.header_len > self.header.len)
            return error.BadModuleExport;
        return self;
    }

    pub fn destroy(self: *ModuleExport, a: std.mem.Allocator) void {
        for (self.tensors[0..@min(self.out.tensor_len, self.tensors.len)]) |t| {
            if (t.array.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = t.array.ctx });
        }
        a.destroy(self);
    }

    pub fn inventory(self: *const ModuleExport, a: std.mem.Allocator) ![]kv_disk_cache.module_record.Tensor {
        const tensors = try a.alloc(kv_disk_cache.module_record.Tensor, self.out.tensor_len);
        for (self.tensors[0..self.out.tensor_len], tensors) |t, *item| {
            if (t.size != @sizeOf(plugin_abi.AuxTensor) or t.array.ctx == null) return error.BadModuleExport;
            const arr: mlx.mlx_array = .{ .ctx = t.array.ctx };
            const dims = mlx.getShape(arr);
            if (dims.len > 8) return error.BadModuleExport;
            const shape = try a.alloc(u64, dims.len);
            for (dims, shape) |dim, *out| {
                if (dim <= 0) return error.BadModuleExport;
                out.* = @intCast(dim);
            }
            item.* = .{
                .name = t.name.slice(),
                .dtype = try moduleDtype(mlx.mlx_array_dtype(arr)),
                .shape = shape,
                .bytes = try std.math.mul(u64, mlx.mlx_array_size(arr), mlx.mlx_array_itemsize(arr)),
            };
        }
        return tensors;
    }

    fn takePart(self: *ModuleExport, d: *kv_disk_cache.DiskTier, id: u64) !std.ArrayList(kv_disk_cache.DiskTier.NamedTensor) {
        const part = d.modulePartIndex(id) orelse return error.BadModuleExport;
        const inventory_ = d.moduleInventory(id) orelse return error.BadModuleExport;
        var list = std.ArrayList(kv_disk_cache.DiskTier.NamedTensor).empty;
        errdefer d.freeNamed(&list);
        for (inventory_) |item| {
            if (item.part != part) continue;
            const tensor = self.tensorNamed(item.name) orelse return error.BadModuleExport;
            try list.ensureUnusedCapacity(d.allocator, 1);
            const key = try d.allocator.dupe(u8, item.name);
            list.appendAssumeCapacity(.{ .key = key, .arr = .{ .ctx = tensor.array.ctx } });
            tensor.array.ctx = null;
        }
        return list;
    }

    fn tensorNamed(self: *ModuleExport, name: []const u8) ?*plugin_abi.AuxTensor {
        for (self.tensors[0..self.out.tensor_len]) |*t| {
            if (std.mem.eql(u8, t.name.slice(), name)) return t;
        }
        return null;
    }
};

fn moduleDtype(dtype: mlx.mlx_dtype) ![]const u8 {
    return switch (dtype) {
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
        else => error.BadModuleExport,
    };
}

const Entry = struct {
    /// `prompt_ids ++ generated_ids` from the request that produced this snapshot.
    /// Owned by the entry; freed on eviction.
    tokens: []u32,
    /// Whether the request had tools enabled (different chat template, can't
    /// share cache across).
    has_tools: bool,
    /// Media items inside `tokens`, ascending, owned. Entries with media stay in
    /// RAM (never spilled to the SSD tier).
    media: []MediaSpan = &.{},
    /// Workload the request belonged to (`server.requestCacheKey`, 0 = anonymous).
    /// Eviction is fair across keys: the key holding the most entries pays first.
    cache_key: u64 = 0,
    /// `boundary.id` of a module entry's prefix key and tokens: how a session's tip names it.
    boundary: u64 = 0,
    /// A text entry's X-Session-Key (`tagSession`), 0 when untagged: a session export sends its newest (`kvSessionMatch`).
    session: u64 = 0,
    /// Stable identity for observers; `last_used` moves on every touch.
    id: u64 = 0,
    /// Snapshot of the live KVCache at end of generation. Owns refcount-shared
    /// handles to the GPU buffers backing positions 0..tokens.len.
    snapshot: KVCacheSnapshot,
    /// Exclusive with ordinary KV, SSM and speculative snapshots; billed in `kv_bytes`.
    module: ?ModulePayload = null,
    /// Monotonic counter for LRU. Higher = more recent.
    last_used: u64,
    arc_list: ArcList = .recent,
    /// `crt.monotonicMs()` of the last touch; the default never reads as idle.
    touched_ms: i64 = std.math.maxInt(i64),
    /// Order and time of the last restore that took too little of the entry to renew its age; the SSD's rules count it.
    part_used: u64 = 0,
    part_ms: i64 = std.math.minInt(i64),
    /// Wave 1.A: full KV-quant config active when this entry was committed.
    /// A new request whose `KVQuantConfig` differs in any field cannot
    /// restore from this entry — the underlying buffer layout (dense bf16 vs
    /// packed uint32 triples; 4-bit vs 8-bit packing) differs, and
    /// dequantization would have happened at commit time anyway. Filter at
    /// lookup so per-request `kv_quant` overrides never produce a hit
    /// against an entry that was committed under another config.
    ///
    /// Storing the full `KVQuantConfig` (not just `Scheme`) is what
    /// distinguishes `affine 4` from `affine 8` and a `group_size` change —
    /// without that, a 4-bit entry would alias to an
    /// 8-bit slot's findBestMatch lookup and crash SDPA with a packed-shape
    /// mismatch on restore. Repro: `tests/test_kv_quant_per_request.sh`.
    quant_config: kv_quant.KVQuantConfig,
    /// Transient, one `spillIdleEntries` pass only: did this pass leave a durable copy on the SSD tier?
    spill_durable: bool = false,
    /// The SSD tier does not hold this entry whole yet; the idle flush owes it slices.
    disk_dirty: bool = false,
    /// KV-resident bytes for this entry, computed at commit time (Wave 1.B).
    /// Used for `--prefix-cache-mem` memory-budget enforcement; sum across
    /// all entries == `current_kv_bytes`.
    kv_bytes: u64,
    /// Phase 1 (perf-plan): SSM/conv state snapshots taken at stride-aligned
    /// positions during prefill. Sorted by `pos` ascending; the highest `pos`
    /// is at most `tokens.len`. Null for plain-attention archs. The hot
    /// cache restore picks the largest `pos ≤ matched` and rewinds both KV
    /// and SSM to it.
    ssm_checkpoints: ?[]SSMCheckpoint = null,
    /// The sliding rings' rows at the committing prompt's end (`KVCache.ringTail`), kept while decode moved the
    /// entry's own rings past them; billed in `kv_bytes`.
    ring_tail: ?KVCacheSnapshot = null,
    /// Bytes resident in `ssm_checkpoints` (sum across all checkpoints and
    /// layers). Folded into `kv_bytes` for the byte-budget accounting so the
    /// memory cap covers both KV and SSM state.
    ssm_bytes: u64 = 0,
    /// DFlash assistant context for this prefix (dflash.zig). The assistant's
    /// K/V is built from trunk hiddens at `target_layer_ids`, and a restore
    /// forwards NOTHING — so without this the assistant starts every reused
    /// turn blind and drafts against an empty context. Optional in both
    /// directions: an entry committed by a non-dflash request has none, and a
    /// request that finds none simply starts blind (the state is DRAFT-side —
    /// a missing or stale context costs acceptance, never a token).
    dflash: ?DflashSnap = null,
    /// Bytes resident in `dflash`, folded into `kv_bytes` like `ssm_bytes`.
    dflash_bytes: u64 = 0,
    /// MTP committed-history cache for this prefix (the head's own dense
    /// KVCache, mtp.zig). Same lifecycle and contract as `dflash`: DRAFT-side
    /// state, best-effort in both directions — a missing or declined snap
    /// starts the history blind, which costs acceptance, never a token. The
    /// committer must snapshot ONLY committed history (no speculative draft
    /// tail — Generator.mtpCommittedHistoryLen is the boundary).
    mtp: ?DflashSnap = null,
    /// Bytes resident in `mtp`, folded into `kv_bytes` like `ssm_bytes`.
    mtp_bytes: u64 = 0,
    /// Restore by move: the slot that took ownership of this entry's KV buffers (`KVCache.adopt`).
    /// While set the snapshot holds empty handles and the entry is invisible to every other
    /// reader. Cleared by the commit that replaces it; dropped at slot end otherwise.
    checked_out_by: ?usize = null,
    /// Has the slot's append donated these buffers in place (`donateCheckout`)? Until then the
    /// entry's handles are live and a slot that ends hands the entry back; only a donated checkout is dropped.
    checkout_donated: bool = false,
    /// A module state larger than the byte budget, resident only until the SSD tier has it (`dropWrittenOverBudget`).
    over_budget: bool = false,
    /// Memoized restorable-prefix Wyhash for remote-tier digests (populated lazily only when a remote tier is armed).
    digest_hash_len: u32 = 0,
    digest_prefix_hash: u64 = 0,
    /// Place in line of the first waiting request that goes on from this entry (`awaitEntry`), 0 = none.
    awaited: u32 = 0,
    /// Set while somebody looks for room (`budget.markInUse`): a `shared` one can leave but may give nothing back.
    hold: enum { none, shared, stays } = .none,
    /// The request that saved it, or one it shares with that has left (the slot's address), until that slot is freed: both hold the same buffers.
    saved_by: ?usize = null,

    fn stays(e: *const Entry) bool {
        return e.checked_out_by != null or e.hold == .stays;
    }

    fn start(e: *const Entry) Start {
        var s: Start = .{ .ids = e.tokens, .frozen = e.module != null, .checkpoints = e.ssm_checkpoints != null };
        for (e.ssm_checkpoints orelse &.{}) |*cp| s.ids.len = @min(s.ids.len, cp.pos);
        for ([_]?KVCacheSnapshot{ e.snapshot, if (e.mtp) |x| x.snapshot else null, if (e.dflash) |x| x.snapshot else null }) |kv| if (kv) |k| for (k.entries) |*l| {
            s.frozen = s.frozen or l.prefix_len > 0;
        };
        return s;
    }
};

/// What decides whether two prompts may hold the same buffers. An array's data pointer cannot: a slice at another
/// offset has its own, an array not evaluated yet has none, and on CUDA reading it copies the buffer out of the GPU pool.
pub const Start = struct {
    ids: []const u32,
    /// Reads on frozen rows (`KVCache.updateDense`; others are copied at the first write), or is an opaque plugin state.
    frozen: bool = true,
    checkpoints: bool = true,

    /// They go on from one start, as long as the shortest a restore takes.
    fn mayShare(a: Start, b: Start) bool {
        if (!a.frozen and !b.frozen and !(a.checkpoints and b.checkpoints)) return false;
        const n = @min(MIN_CANCELLED_COMMIT_TOKENS, a.ids.len, b.ids.len);
        return std.mem.eql(u32, a.ids[0..n], b.ids[0..n]);
    }
};

/// What a spec-snap adoption may do, decided before any mlx call.
pub const SpecAdopt = union(enum) {
    /// Nothing to adopt: no payload, or the snap does not cover the reused range.
    skip,
    /// A KV-only spec cache (dflash context, sidecar MTP head).
    kv_only: usize,
    /// The qwen4_exp in-checkpoint head: KV + QSA aux together.
    head: usize,
    /// A head target met a payload with no QSA half (pre-v5 sidecar). Head-only miss.
    decline_head_no_history,
};

/// PURE: a restore one row past a history whose next row's hidden was kept (a decode-end commit).
pub fn specCarriesOneRow(base_pos: usize, snap_step: usize, matched: usize, has_tail: bool) bool {
    return has_tail and matched > base_pos and matched - base_pos == snap_step + 1;
}

fn shareArray(a: mlx.mlx_array) mlx.mlx_array {
    var out = mlx.mlx_array_new();
    _ = mlx.mlx_array_set(&out, a);
    return out;
}

pub fn specAdoptPlan(base_pos: usize, snap_step: usize, matched: usize, has_head_target: bool, has_head_aux: bool) SpecAdopt {
    if (base_pos > matched) return .skip;
    const want = matched - base_pos;
    if (want > snap_step) return .skip;
    if (!has_head_target) return .{ .kv_only = want };
    if (!has_head_aux) return .decline_head_no_history;
    return .{ .head = want };
}

/// Test/bench override for `ssdFirstEnabled()`. Null = read the environment.
pub var ssd_first_override: ?bool = null;

/// SSD-first prefix cache mode; armed only
/// where `ModelConfig.ssdFirstCapable()`.
pub fn ssdFirstEnabled() bool {
    return ssd_first_override orelse true;
}

/// Test override for `arcEnabled()`. Null = read the environment.
pub var arc_override: ?bool = null;

/// ARC picks RAM capacity victims; off, the victim is the LRU entry.
pub fn arcEnabled() bool {
    return arc_override orelse env.notOff(.MLX_SERVE_PREFIX_CACHE_ARC);
}

/// Test/bench override for `restoreMoveEnabled()`. Null = read the environment.
pub var restore_move_override: ?bool = null;

/// Restore by move (the test seam's false keeps the refcount share whose first append copies the
/// whole prefix). Armed where `HotPrefixCache.ssd_first` is, or on demand when a share
/// does not fit (`checkoutRestored`).
pub fn restoreMoveEnabled() bool {
    return restore_move_override orelse true;
}

/// What the shutdown flush did, for its one summary line.
pub const ShutdownTally = struct {
    /// Records a shutdown slice brought whole (a record already covered on disk is not counted).
    written: u32 = 0,
    /// Bytes the shutdown slices wrote (staged, on the writer arm).
    bytes: u64 = 0,
    /// Records still owed when the deadline stopped the flush.
    left_deadline: u32 = 0,
    /// Records the tier refused because the volume is under its reserve.
    left_declined: u32 = 0,
    /// Owed entries an in-flight request still held.
    checked_out: u32 = 0,
    /// Writes that failed during the flush (the entry is poisoned; the flush moved on).
    failures: u64 = 0,
    /// Staged bytes still queued at the deadline, dropped instead of written.
    dropped_bytes: u64 = 0,
};

/// One resident model's hot cache and its stream: what a disk flush runs on.
pub const FlushTarget = struct { hc: *HotPrefixCache, s: mlx.mlx_stream };

/// SIGTERM: finish what the idle flush has not landed, oldest owed first, one slice per model in
/// turn, then let the staged writes land, all before `deadline_ms` on `clock` (`nowMs() i64`).
/// A slice that the longest one so far says would overrun the deadline is not started.
/// Inference thread only.
pub fn shutdownPersist(targets: []const FlushTarget, clock: anytype, deadline_ms: i64) ShutdownTally {
    return persistTargets(targets, clock, .{ .limit_ms = deadline_ms }, .shutdown_expiry);
}

/// Model unload / eviction: flush owed entries to the SSD tier before freeing the model's RAM
/// cache, bypassing the quiet window so short idle-eviction timeouts still preserve warm reuse.
/// Inference thread only.
pub fn unloadPersist(hc: *HotPrefixCache, s: mlx.mlx_stream, clock: anytype, deadline_ms: i64, shutdown_ms: ?*const std.atomic.Value(i64)) ShutdownTally {
    if (!hc.diskOwed()) return .{};
    return persistTargets(&.{.{ .hc = hc, .s = s }}, clock, .{ .limit_ms = deadline_ms, .shutdown_ms = shutdown_ms }, .unload);
}

fn persistTargets(
    targets: []const FlushTarget,
    clock: anytype,
    deadline: kv_disk_cache.DiskTier.PersistDeadline,
    cancel_reason: kv_disk_cache.DiskTier.ModuleCancellation,
) ShutdownTally {
    var t: ShutdownTally = .{};
    var errors_before: u64 = 0;
    var modules_before: u32 = 0;
    for (targets) |x| {
        if (x.hc.disk) |*d| {
            d.pollModuleWrites();
            errors_before += d.writeErrors();
        }
        modules_before += x.hc.moduleCommittedCount();
    }
    var longest: i64 = 0;
    var cut = false;
    while (!cut) {
        var sliced = false;
        for (targets) |x| {
            if (!x.hc.diskOwed()) continue;
            const start = clock.nowMs();
            const deadline_ms = deadline.untilMs();
            if (start >= deadline_ms or start + longest > deadline_ms) {
                cut = true;
                break;
            }
            const r = x.hc.shutdownSlice(x.s, &t);
            longest = @max(longest, clock.nowMs() - start);
            if (r == .busy) shutdownWaitForWriter(x.hc, clock, deadline);
            sliced = true;
        }
        if (!sliced) break;
    }
    var errors_after: u64 = 0;
    var modules_after: u32 = 0;
    for (targets) |x| {
        const d = if (x.hc.disk) |*dd| dd else continue;
        d.pollModuleWrites();
        const unfinished = x.hc.moduleUnfinishedCount();
        const committed = x.hc.moduleCommittedCount();
        if (cut) t.left_deadline += x.hc.owedKvCount();
        t.checked_out += x.hc.checkedOutOwed();
        t.dropped_bytes += d.drainWriterUntil(clock, deadline);
        d.pollModuleWrites();
        x.hc.persistDurableTips();
        modules_after += x.hc.moduleCommittedCount();
        t.left_deadline += unfinished -| (x.hc.moduleCommittedCount() -| committed);
        x.hc.cancelModuleExports(cancel_reason);
        errors_after += d.writeErrors();
    }
    t.written += modules_after -| modules_before;
    t.failures += errors_after -| errors_before;
    return t;
}

fn shutdownWaitForWriter(hc: *HotPrefixCache, clock: anytype, deadline: kv_disk_cache.DiskTier.PersistDeadline) void {
    const now = clock.nowMs();
    const left = deadline.untilMs() - now;
    if (left <= 0) return;
    const d = if (hc.disk) |*dd| dd else return;
    const w = d.writer orelse return;
    _ = w.drainUntil(.{ .duration = .{ .raw = .fromMilliseconds(@min(left, 1)), .clock = .boot } });
}

/// The SSD-first predicate: arch, env switch, AND a disk tier. Without the tier the mode used
/// to arm with nowhere to spill and a budget floor sized for a tier that did not exist. The
/// budget resolver asks `--prefix-cache-disk > 0`, the arming asks `disk != null`.
pub fn ssdFirstActive(config: *const model_mod.ModelConfig, has_disk: bool, ram_enabled: bool) bool {
    return has_disk and ssdFirstEnabled() and (config.ssdFirstCapable() or !ram_enabled);
}

/// What the live cache held at commit time, captured before the RAM byte-budget trim: the
/// disk tier gets the full prefix even when RAM keeps a trimmed one. Refcount-shared.
const PendingDiskFlush = struct {
    snapshot: KVCacheSnapshot,
    tokens: []u32,
    has_tools: bool,
    /// v9: the media spans the token record was committed under (owned).
    media: []MediaSpan = &.{},
    ssm_cps: ?[]SSMCheckpoint = null,
    dflash: ?DflashSnap = null,
    mtp: ?DflashSnap = null,
    module: ?ModulePayload = null,
    /// When the commit captured it: a native record waits out `native_quiet_ms` from here.
    captured_ms: i64 = 0,

    fn deinit(self: *PendingDiskFlush, allocator: std.mem.Allocator) void {
        if (self.module) |m| plugin_driver.auxFree(m.binding.xfm, m.snapshot);
        self.snapshot.deinit();
        allocator.free(self.tokens);
        allocator.free(self.media);
        if (self.ssm_cps) |cps| {
            for (cps) |*cp| cp.deinit(allocator);
            allocator.free(cps);
        }
        if (self.dflash) |*d| d.deinit();
        if (self.mtp) |*m| m.deinit();
    }
};

/// A committed speculative-side cache: the snapshot plus the absolute trunk
/// position its index 0 represents (nonzero when the committing request was
/// itself a cache hit). Shared by the DFlash assistant context and the MTP
/// committed-history cache — identical semantics, two Entry fields.
pub const DflashSnap = struct {
    snapshot: KVCacheSnapshot,
    base_pos: usize,
    /// qwen4_exp MTP head only: the head's QSA aux entry and the absolute position of its key
    /// row 0. A snap with one half and not the other is declined.
    head_aux: ?transformer_mod.SSMCacheEntrySnapshot = null,
    head_pos_base: c_int = 0,
    /// qwen4_exp MTP head only: the head's QSA leftovers at the trunk's checkpoint positions.
    /// A clamp to a restored trunk position lands far below the head's raw-key ring; this is
    /// what makes it exact there.
    head_marks: transformer_mod.QsaHeadMarkSet = .{},
    /// MTP only: the trunk hidden for the history's next row (position `base_pos + step`), which
    /// pairs with a token only the next prompt knows.
    tail_hidden: ?mlx.mlx_array = null,

    pub fn deinit(self: *DflashSnap) void {
        self.snapshot.deinit();
        if (self.head_aux) |*a| transformer_mod.ssmSnapshotDeinit(a);
        self.head_aux = null;
        self.head_marks.deinit();
        if (self.tail_hidden) |h| _ = mlx.mlx_array_free(h);
        self.tail_hidden = null;
    }
};

/// What `commitWithState` reads to build a `DflashSnap`. `head` is set only by the qwen4_exp MTP head.
pub const DflashCommit = struct {
    cache: *const KVCache,
    base_pos: usize,
    head: ?*const SSMCacheEntry = null,
    head_pos_base: c_int = 0,
    head_marks: []const transformer_mod.QsaHeadMark = &.{},
    tail_hidden: ?mlx.mlx_array = null,
};

/// Where `lookupAndRestore` puts a restored assistant context. `base_pos` is
/// written on every path so the caller can build `DflashCtx` from it. `head` is the qwen4_exp
/// trunk owning the in-checkpoint MTP head; the adoption then goes through `qwen4MtpAdopt`.
pub const DflashTarget = struct {
    cache: *KVCache,
    base_pos: *usize,
    head: ?*Qwen4Trunk = null,
    /// Receives the snap's `tail_hidden` when the restore lands one row past the history;
    /// the caller appends that row and frees the handle.
    tail_hidden: ?*mlx.mlx_array = null,
};

/// What `evictLruToAdmit` gave up, and whether it was enough.
pub const EvictionReport = struct {
    entries: usize = 0,
    /// Bytes the allocator actually got back (live delta).
    bytes: u64 = 0,
    /// Bytes the cache had billed for those entries; larger whenever a snapshot is refcount-shared.
    accounted_bytes: u64 = 0,
    /// The pass stopped because an eviction returned nothing (shared with a live request).
    shared_stop: bool = false,
    /// False = the cache is empty (or down to this request's entry) and the request still does not fit.
    admitted: bool = false,
};

const ArcList = enum { recent, frequent };

/// Minimum matched prefix length to treat a hit as returning-session reuse rather than a shared chat template.
const ARC_REUSE_MIN_TOKENS: usize = 256;
/// Fraction denominator (`3/4`, i.e. `stored - stored / 4`) of a stored entry's tokens that must match to count
/// as returning-session reuse rather than an unrelated prompt sharing a short system preamble.
const ARC_REUSE_FRAC_DENOM: usize = 4;
/// Prefix-anchor quantization stride for ARC ghosts: for every length >= `ARC_REUSE_MIN_TOKENS`, flooring to a
/// multiple of 64 tokens stays >= 256 and >= 3/4 of the evicted length, letting a growing multi-turn session hit
/// its evicted ghost on the next turn without matching short shared templates.
const ARC_GHOST_ANCHOR_STRIDE: usize = 64;

fn arcReuse(matched: usize, stored: usize) bool {
    return matched == stored or (matched >= ARC_REUSE_MIN_TOKENS and matched >= stored - stored / ARC_REUSE_FRAC_DENOM);
}

fn arcGhostAnchorLen(tokens_len: usize, has_media: bool) u32 {
    if (has_media or tokens_len < ARC_REUSE_MIN_TOKENS) return 0;
    const aligned = (tokens_len / ARC_GHOST_ANCHOR_STRIDE) * ARC_GHOST_ANCHOR_STRIDE;
    return std.math.cast(u32, aligned) orelse 0;
}

const ArcKey = struct {
    boundary: u64,
    workload: u64,
    module: bool,
};

const ArcServed = struct {
    workload: u64,
    module_key: ?u64,
    has_tools: bool,
    len: usize,
    hash: u64,
};

const ArcGhost = struct {
    key: ArcKey,
    prefix_key: u64 = 0,
    anchor_len: u32 = 0,
    anchor_hash: u64 = 0,
    list: ArcList,
    bytes: u64,
};

pub const HotPrefixCache = struct {
    entries: std.ArrayList(Entry),
    arc_ghosts: std.ArrayList(ArcGhost) = .empty,
    /// Prefixes a lookup restored whose request has not committed yet. Its commit was served from the cache,
    /// so a ghost it meets is no miss even when another commit's eviction took the entry in between.
    arc_served: std.ArrayList(ArcServed) = .empty,
    arc_recent_target: u64 = 0,
    /// Until the first ghost returns after a reset (null from then on): the largest frequent list seen at a capacity
    /// eviction. The recent list keeps its entries while it holds less, so a round of new prefixes takes the room an
    /// idle reused round holds instead of evicting its own members, while a scan against a small reused set still
    /// evicts itself.
    arc_cold_floor: ?u64 = 0,
    max_entries: u32,
    /// Who saves now, for `Entry.saved_by`.
    saver: ?usize = null,
    /// The plugin refused to go on from a cut in a prompt (`prefill.readSharedStart`).
    whole_prompts: bool = false,
    /// An entry untouched this long is evicted before the workload-fair rule applies.
    stale_after_ms: i64 = 30 * 60 * 1000,
    /// The module commit that is making room: its tip is not resident yet, but the entries it extends are its
    /// rungs already. Without it a count-cap eviction took another conversation's tip on the same cache key (#1125).
    /// A module tip is written once it has gone this long without a turn, when it leaves RAM, or at shutdown: a
    /// conversation taking turns wrote its whole state after every one (~550 GB a day of SSD writes, #1124).
    module_quiet_ms: i64 = MODULE_QUIET_MS,
    /// The same quiet period for a native (KV + SSM) record; the server sets it to `MODULE_QUIET_MS`, 0 writes each
    /// turn as it finishes. A conversation taking turns wrote its checkpoints after every one (~720 GB a day, #1439).
    native_quiet_ms: i64 = 0,
    incoming_tip: ?struct { binding: ModuleBinding, ids: []const u32, media: []const MediaSpan, has_tools: bool, quant_config: kv_quant.KVQuantConfig } = null,
    /// Wave 1.B: total KV bytes the cache is allowed to keep resident across
    /// all entries. 0 disables the byte budget (count cap still applies).
    /// Enforced on `commit`: evict resident entries (in addition to the count
    /// cap) until `current_kv_bytes + new_entry_bytes <= max_kv_bytes`.
    max_kv_bytes: u64,
    /// The budget before a revise cut it by more than a quarter, while it stays below three quarters of that: an
    /// idle media model may hold the room (`budget.reclaimSqueezedCache`). 0 = not squeezed. Smaller moves are noise.
    squeezed_from: u64 = 0,
    /// Cap on SSM checkpoints kept per entry, mirroring `generate.zig`'s
    /// `ssm_checkpoint_max`. That one bounds a SINGLE prefill; this one bounds
    /// the replace path's merge, which concatenates the previous entry's
    /// checkpoints with this turn's. Without it an entry extended in place —
    /// every turn of an agent conversation — gains one checkpoint per turn for
    /// the life of the session. 0 = unlimited.
    ssm_checkpoint_max: u32 = 0,
    /// How many LOW checkpoint positions merge/shed thinning must never remove
    /// (#794): a request that forked below a coarse grid's first multiple needs
    /// the shallow anchor. 0 = plain thinning. The scheduler wires the
    /// long-context gate to the same constant as `DiskTier.ssm_low_anchors`.
    ssm_low_anchors: usize = 0,
    /// Running total of `kv_bytes` across all live entries. Updated on
    /// commit/evict/invalidate.
    current_kv_bytes: u64,
    allocator: std.mem.Allocator,
    counter: u64 = 0,
    /// Set to true once we've called `xfm.resetCache()` at least once after
    /// init. The first commit on a fresh cache must seed an empty entry so
    /// future restores have something to land on.
    initialized: bool = false,
    /// SSD tier (kv_disk_cache.zig). Attached by the scheduler at model load
    /// when `--prefix-cache-disk` is non-zero and the arch is pure-attention.
    /// Lookup falls back to it when it beats the RAM match; commits mark
    /// `disk_dirty` and the scheduler flushes AFTER the response finishes so
    /// the client never waits on the SSD write.
    disk: ?kv_disk_cache.DiskTier = null,
    /// A commit landed since the last `flushPendingDisk`.
    disk_dirty: bool = false,
    /// `last_used` of the entry the current request restored from; `evictLruToAdmit` refuses to evict it.
    last_restored_used: ?u64 = null,
    /// The raw prefix that restore matched, before a hybrid clamp (`checkoutRestored`).
    last_restored_shared: usize = 0,
    last_restored_disk_id: ?u64 = null,
    /// The arch keeps a QSA indexer history beside its SSM state (qwen4_exp).
    /// A restore that leaves the live entries without it cannot prefill —
    /// `qsaMaskFromQk` errors on every turn on that prefix — so it is a MISS.
    qsa_history_required: bool = false,
    /// Qwen4 short checkpoints must not be paired with independently computed KV rows.
    require_short_checkpoint_provenance: bool = false,
    /// The arch carries SSM state, so an entry restores only from a checkpoint. Set at load:
    /// an empty checkpoint list arrives as null, so the list cannot say.
    hybrid: bool = false,
    /// Checkpoint-retention policy, mirrored once at wiring from `ModelConfig.longCtxGated()`
    /// (this struct never sees a ModelConfig). The default is the previous behaviour.
    cp_thin: transformer_mod.ThinPolicy = .min_span,
    /// Whether completed requests retain reusable KV in RAM. The live slot still owns its
    /// working KV; false keeps reusable prefixes only on the SSD tier.
    ram_enabled: bool = true,
    /// SSD-first mode; set by the scheduler at load.
    ssd_first: bool = false,
    /// A streamed bank's capped hot cache (`streamedHotCacheCapped`), set at load: nothing evicts on live memory beside
    /// its requests, so an oversized commit makes its copy's room before it copies (`roomBeforeCopy`).
    evict_before_copy: bool = false,
    /// SSD-first: the RAM allowance for idle entries (the resolved `--prefix-cache-mem`).
    /// `spillIdleEntries` evicts only past it; 0 = nothing idle stays resident.
    ssd_idle_mem: u64 = 0,
    /// The live-cache state of the most recent commit, flushed instead of the (possibly trimmed) RAM entry.
    pending_disk: ?PendingDiskFlush = null,
    /// An earlier session's pending snapshot a newer commit displaced before it landed whole;
    /// flushes finish it first, one slice each, so no commit pays for its write.
    finishing_disk: ?PendingDiskFlush = null,
    /// What every eviction since load was billed, and what the allocator returned for it. They part ways when an
    /// evicted entry's buffers live on in another holder (a restored slot, an heir's checkpoints, a disk holder).
    evicted_billed_bytes: u64 = 0,
    evicted_live_bytes: u64 = 0,
    /// Checked-out entries the last idle check found (`noteIdle`), so it speaks once per change.
    idle_checked_out: u32 = 0,
    /// Registered exports that failed or were cancelled, including after metadata submission.
    module_export_losses_total: u64 = 0,
    /// Byte floor for `restoreWouldPinEntry`; a field so a test can reproduce the live shape.
    restore_pin_min_bytes: u64 = RESTORE_PIN_MIN_BYTES,
    /// Each tagged session's newest shared prompt boundary. Decode-end entries carry their own session and seq.
    /// `session_seq` starts above every order in the SSD index (`seedSessionTips`).
    session_tips: std.AutoHashMapUnmanaged(u64, SessionTip) = .empty,
    session_seq: u64 = 0,
    session_tips_seeded: bool = false,
    tips_unpersisted: bool = false,
    index_append_failing: bool = false,
    session_index: ?session_index_mod.Index = null,
    /// Tips held in memory, and sessions the persisted index keeps: fields so a test reaches either cheaply.
    session_tip_cap: usize = MAX_SESSION_TIPS,
    session_file_cap: usize = 65536,

    pub fn init(allocator: std.mem.Allocator, max_entries: u32) HotPrefixCache {
        return initWithMem(allocator, max_entries, 0);
    }

    pub fn initWithMem(allocator: std.mem.Allocator, max_entries: u32, max_kv_bytes: u64) HotPrefixCache {
        var hc: HotPrefixCache = .{
            .entries = std.ArrayList(Entry).empty,
            .max_entries = max_entries,
            .ram_enabled = max_entries > 0,
            .max_kv_bytes = max_kv_bytes,
            .current_kv_bytes = 0,
            .allocator = allocator,
        };
        hc.arc_recent_target = hc.arcStartTarget();
        return hc;
    }

    /// An empty RAM-only cache with this one's retention rules: what the load's warm requests run against, so this
    /// cache and its disk tier come out of the load as they went in.
    pub fn ramTwin(self: *const HotPrefixCache) HotPrefixCache {
        var twin = initWithMem(self.allocator, self.max_entries, self.max_kv_bytes);
        twin.ssm_checkpoint_max = self.ssm_checkpoint_max;
        twin.ssm_low_anchors = self.ssm_low_anchors;
        twin.qsa_history_required = self.qsa_history_required;
        twin.require_short_checkpoint_provenance = self.require_short_checkpoint_provenance;
        twin.hybrid = self.hybrid;
        twin.cp_thin = self.cp_thin;
        return twin;
    }

    pub fn deinit(self: *HotPrefixCache) void {
        if (self.disk) |*d| d.pollModuleWrites();
        self.persistDurableTips();
        self.cancelModuleExports(.unload);
        for (self.entries.items) |*e| {
            freeEntryOwnedState(self.allocator, e);
        }
        self.entries.deinit(self.allocator);
        self.arc_ghosts.deinit(self.allocator);
        self.arc_served.deinit(self.allocator);
        self.session_tips.deinit(self.allocator);
        if (self.session_index) |*index| index.deinit();
        self.dropPendingSnapshots();
        if (self.disk) |*d| d.deinit();
        self.disk = null;
    }

    fn dropPendingSnapshots(self: *HotPrefixCache) void {
        if (self.pending_disk) |*p| p.deinit(self.allocator);
        self.pending_disk = null;
        if (self.finishing_disk) |*p| p.deinit(self.allocator);
        self.finishing_disk = null;
    }

    /// Free everything an Entry owns: token buffer, KV snapshot, SSM
    /// checkpoint array. Used by `deinit`, eviction, and replace paths so
    /// they don't drift apart.
    fn freeEntryOwnedState(allocator: std.mem.Allocator, e: *Entry) void {
        if (e.module) |m| {
            if (m.binding.peer) |p| tensor_prefix.drop(p, m.mirror_id);
            plugin_driver.auxFree(m.binding.xfm, m.snapshot);
            e.module = null;
        }
        allocator.free(e.tokens);
        allocator.free(e.media);
        e.snapshot.deinit();
        if (e.ring_tail) |*t| t.deinit();
        e.ring_tail = null;
        if (e.ssm_checkpoints) |cps| {
            for (cps) |*cp| cp.deinit(allocator);
            allocator.free(cps);
            e.ssm_checkpoints = null;
        }
        if (e.dflash) |*d| {
            d.deinit();
            e.dflash = null;
        }
        if (e.mtp) |*m| {
            m.deinit();
            e.mtp = null;
        }
    }

    /// Restore a committed speculative-side cache (DFlash context or MTP
    /// history) into the caller's cache, clamped to the trunk's restored
    /// length. Returns the base position on success, null when there is
    /// nothing to restore, the snap starts PAST what the trunk actually
    /// reused, or the snap ends BEFORE it (a history with a gap right below
    /// the generation point is worse than a blind start). Best-effort by
    /// contract: a failure leaves the caller blind, never wrong.
    fn restoreSpecSnap(snap_opt: ?*const DflashSnap, target: ?DflashTarget, matched: usize, s: mlx.mlx_stream, what: []const u8) ?usize {
        const t = target orelse return null;
        const snap = snap_opt orelse return null;
        const carry = specCarriesOneRow(snap.base_pos, snap.snapshot.step, matched, snap.tail_hidden != null and t.tail_hidden != null);
        const want = switch (specAdoptPlan(snap.base_pos, snap.snapshot.step, matched - @intFromBool(carry), t.head != null, snap.head_aux != null)) {
            .skip => {
                log.info("  [hot-cache] {s} not adopted: want {d} tokens from base {d}, snap holds {d} (matched {d})\n", .{ what, matched -| snap.base_pos, snap.base_pos, snap.snapshot.step, matched });
                return null;
            },
            .decline_head_no_history => {
                log.info("  [qwen4] MTP head restore declined (snapshot carries no QSA history) — head starts blind\n", .{});
                return null;
            },
            .kv_only, .head => |w| w,
        };
        // qwen4_exp in-checkpoint head: KV + QSA aux adopt together or not at all.
        if (t.head) |xfm| {
            const aux = &snap.head_aux.?;
            xfm.qwen4MtpAdopt(&snap.snapshot, aux, snap.head_marks.slice(), snap.head_pos_base, want) catch |err| {
                log.warn("  [qwen4] MTP head restore declined ({s}) — head starts blind\n", .{@errorName(err)});
                return null;
            };
            t.base_pos.* = snap.base_pos;
            if (carry) t.tail_hidden.?.* = shareArray(snap.tail_hidden.?);
            log.info("  [qwen4] MTP head restored ({d} tokens from base {d})\n", .{ want, snap.base_pos });
            return snap.base_pos;
        }
        t.cache.restore(&snap.snapshot) catch |err| {
            log.warn("  [hot-cache] {s} restore failed: {s} — starts blind\n", .{ what, @errorName(err) });
            return null;
        };
        t.cache.truncate(want, s) catch |err| {
            log.warn("  [hot-cache] {s} clamp failed: {s} — starts blind\n", .{ what, @errorName(err) });
            return null;
        };
        t.base_pos.* = snap.base_pos;
        if (carry) t.tail_hidden.?.* = shareArray(snap.tail_hidden.?);
        log.debug("  [hot-cache] {s} restored: {d} tokens from base {d}\n", .{ what, want, snap.base_pos });
        return snap.base_pos;
    }

    fn restoreDflash(e: *const Entry, target: ?DflashTarget, matched: usize, s: mlx.mlx_stream) ?usize {
        return restoreSpecSnap(if (e.dflash) |*d| d else null, target, matched, s, "dflash context");
    }

    fn restoreMtp(e: *const Entry, target: ?DflashTarget, matched: usize, s: mlx.mlx_stream) ?usize {
        return restoreSpecSnap(if (e.mtp) |*m| m else null, target, matched, s, "mtp history");
    }

    /// Disk-tier variant: load the persisted spec snapshot (v4 sidecar) as a
    /// transient and adopt it under the EXACT same clamp rule as the RAM
    /// tier (`restoreSpecSnap`). The trunk restore already forwarded nothing,
    /// so without this a disk hit drafted blind — the 92.6% → 66.5%
    /// acceptance class the RAM tier already fixed.
    fn diskRestoreSpec(
        d: *kv_disk_cache.DiskTier,
        idx: usize,
        target: ?DflashTarget,
        matched: usize,
        s: mlx.mlx_stream,
        which: kv_disk_cache.SpecKind,
    ) ?usize {
        const t = target orelse return null;
        const loaded = d.loadSpecSnap(idx, which, t.cache.entries.len, t.cache.config) orelse return null;
        // restore() refcount-shares the arrays into the target, so the
        // transient snapshot is freed right after. A pre-v5 sidecar carries no head half, so a
        // qwen4 head target declines it.
        var snap = DflashSnap{
            .snapshot = loaded.snap,
            .base_pos = loaded.base,
            .head_aux = loaded.head_aux,
            .head_pos_base = loaded.head_pos_base,
            .head_marks = loaded.head_marks,
            .tail_hidden = loaded.tail_hidden,
        };
        defer snap.deinit();
        return restoreSpecSnap(&snap, target, matched, s, switch (which) {
            .dflash => "dflash context",
            .mtp => "mtp history",
        });
    }

    /// The largest checkpoint whose `pos ≤ limit` (checkpoints are sorted
    /// ascending). Shared by the RAM restore and the RAM-vs-disk fairness
    /// comparison — both need the effective restorable length of a hybrid
    /// entry, which is the highest snapshotted position ≤ the token match, NOT
    /// the raw match length (SSM state only exists at snapshotted positions).
    fn highestCheckpointAtOrBelow(cps: []const SSMCheckpoint, limit: usize) ?*const SSMCheckpoint {
        var picked: ?*const SSMCheckpoint = null;
        for (cps) |*cp| {
            // A deinit'd stub (`shedCheckpointsToFit`'s realloc-failure
            // leftover) has zero layers and restores nothing — skip it.
            if (cp.layers.len == 0) continue;
            if (cp.pos > limit) break;
            picked = cp;
        }
        return picked;
    }

    fn highestCoveringCheckpoint(cps: []const SSMCheckpoint, limit: usize) ?*const SSMCheckpoint {
        var cap = limit;
        while (highestCheckpointAtOrBelow(cps, cap)) |cp| {
            const src = qsaHistorySource(cps, cp) orelse cp;
            if (transformer_mod.checkpointQsaCoversPos(cp, src, cp.pos)) return cp;
            if (cp.pos == 0) break;
            cap = cp.pos - 1;
        }
        return null;
    }

    /// Index of `highestCheckpointAtOrBelow(cps, boundary)`. An entry's media boundary is a
    /// KNOWN future divergence point — a later text-only turn is capped there — so this is the
    /// one checkpoint thinning must protect.
    fn boundaryCheckpointIndex(cps: []const SSMCheckpoint, boundary: ?usize) ?usize {
        const limit = boundary orelse return null;
        var picked: ?usize = null;
        for (cps, 0..) |*cp, i| {
            if (cp.layers.len == 0) continue;
            if (cp.pos > limit) break;
            picked = i;
        }
        return picked;
    }

    /// The rows a restore will deliver, which is not the rows it matched: a hybrid restore is
    /// clamped to its highest SSM checkpoint at or below the match, so the lien test must weigh this.
    pub fn deliverableShare(cps: ?[]const SSMCheckpoint, hybrid: bool, shared: usize) usize {
        if (!hybrid) return shared;
        const list = cps orelse return 0;
        const cp = highestCheckpointAtOrBelow(list, shared) orelse return 0;
        return cp.pos;
    }

    /// Latest checkpoint that carries the pooled indexer bank, unless it IS `restored`
    /// (restoreSsmCheckpoint already installed that bank at full length). Every checkpoint
    /// carries its own leftover; only one carries the bank.
    fn qsaHistorySource(cps: []const SSMCheckpoint, restored: *const SSMCheckpoint) ?*const SSMCheckpoint {
        var i = cps.len;
        while (i > 0) {
            i -= 1;
            if (!checkpointHasQsaPooled(&cps[i])) continue;
            if (&cps[i] == restored) return null;
            return &cps[i];
        }
        return null;
    }

    /// Reset every SSM entry to the uninitialized (cold) state. Used on every
    /// miss / failed-restore path so a subsequent prefill starts from a clean
    /// recurrent state instead of stale conv/ssm buffers.
    pub fn resetSsmEntries(entries: []SSMCacheEntry) void {
        for (entries) |*ssm| {
            _ = mlx.mlx_array_free(ssm.conv_state);
            _ = mlx.mlx_array_free(ssm.ssm_state);
            ssm.conv_state = mlx.mlx_array_new();
            ssm.ssm_state = mlx.mlx_array_new();
            ssm.initialized = false;
            transformer_mod.ssmFreeQsaState(ssm);
            ssm.ple_prev_valid = false;
        }
        transformer_mod.ssmDetachFromGroup(entries);
    }

    /// Pure-attention + DSV4 are eligible by default. Hybrid recurrent-state
    /// archs are gated by `enable_ssm_checkpoints` (set by the scheduler
    /// when `--ssm-checkpoint-stride > 0`): with checkpoints we can rewind
    /// both KV and SSM state to a stride-aligned position; without them
    /// every divergence would force a full reset, so we keep the legacy
    /// single-slot path.
    ///
    /// Both `has_hybrid_layers` and `full_attention_interval > 0` signal
    /// the model has SSM/GatedDeltaNet layers somewhere — `has_hybrid_layers`
    /// is set explicitly by the parsers for lfm2 / nemotron_h; the qwen3_5
    /// family sets `full_attention_interval` to N to mark "every Nth layer
    /// is full attention, the rest are GatedDeltaNet". Either way the same
    /// SSM-checkpoint gate applies.
    pub fn shouldUse(
        config: *const model_mod.ModelConfig,
        enable_ssm_checkpoints: bool,
    ) bool {
        // Module-owned request state (a served pack's caps: DeepSeek-V4.1's) is not in the
        // KVCache: a snapshot restore would advance cache.step without rebuilding it.
        if (!config.caps().prefix_cache) return false;
        // A pipeline worker holds the later layers' state at the live position only: a restore
        // here would rewind this rank and not the worker.
        if (config.dist_span != null) return false;
        const has_ssm_layers = config.has_hybrid_layers or config.full_attention_interval > 0;
        if (has_ssm_layers and !enable_ssm_checkpoints) return false;
        return true;
    }

    /// Load-time gate after the plugin has loaded. Auxiliary-only caches use the module
    /// commit/restore functions; their disk tier, if any, is a module tier (`DiskTier.initWithModule`).
    pub fn shouldUseInstance(config: *const model_mod.ModelConfig, enable_ssm_checkpoints: bool, xfm: *const transformer_mod.Transformer) bool {
        // A lockstep worker can restore only its own module snapshot, never rank zero's KV.
        if (plugin_driver.tensorPeer(xfm)) |p| return p.mirror_prefix;
        if (plugin_driver.auxBinding(xfm) != null) {
            if (config.dist_span != null) return false;
            // The plugin's eligibility hook also excludes paired and streamed loaded instances.
            return ModuleBinding.init(xfm) != null;
        }
        return shouldUse(config, enable_ssm_checkpoints);
    }

    fn bumpCounter(self: *HotPrefixCache) u64 {
        self.counter += 1;
        return self.counter;
    }

    /// Wave 1.B: total KV bytes held by a snapshot — sum of `size * itemsize`
    /// across every initialized entry's storage arrays. mlx-c arrays carry
    /// their shape + dtype so this is exact, not a heuristic. Quant schemes
    /// account for q, scales, biases together.
    fn snapshotBytes(snap: *const KVCacheSnapshot) u64 {
        return snap.bytes();
    }

    /// Resident bytes of a speculative-side snap: the KV plus (qwen4_exp) the head's QSA aux half.
    fn specSnapBytes(snap: *const DflashSnap) u64 {
        var total = snapshotBytes(&snap.snapshot);
        if (snap.head_aux) |a| {
            // Only the two the head owns: its `conv_state`/`ssm_state` are empty handles.
            inline for (.{ a.aux_state, a.qsa_pooled }) |arr| {
                if (arr.ctx != null) total += @as(u64, mlx.mlx_array_size(arr)) * @as(u64, mlx.mlx_array_itemsize(arr));
            }
            total += snap.head_marks.bytes();
        }
        if (snap.tail_hidden) |h| if (h.ctx != null) {
            total += @as(u64, mlx.mlx_array_size(h)) * @as(u64, mlx.mlx_array_itemsize(h));
        };
        return total;
    }

    /// Issue #330: per-token bytes of a snapshot — what one retained token
    /// costs after a `trimmedCopy` materializes exactly `len` rows. Derived
    /// from each array's own shape (bytes / capacity rows), so it prices
    /// quantized triples correctly too.
    fn snapshotRows(snap: *const KVCacheSnapshot) struct { width: u64, dropped: u64 } {
        var total: u64 = 0;
        var dropped: u64 = 0;
        for (snap.entries) |e| {
            if (!e.initialized) continue;
            const k_src = if (e.prefix_len > 0) e.prefix_keys else e.keys;
            const v_src = if (e.prefix_len > 0) e.prefix_values else e.values;
            inline for (.{ k_src, v_src, e.keys_scales, e.keys_biases, e.values_scales, e.values_biases }) |arr| {
                // A dense snapshot leaves the quant handles as empty 0-dim arrays; the ndim check makes axis 2 a fact.
                if (arr.ctx != null and mlx.mlx_array_ndim(arr) > 2) {
                    const rows: u64 = @intCast(mlx.mlx_array_shape(arr)[2]);
                    if (rows > 0) {
                        const width = (@as(u64, mlx.mlx_array_size(arr)) * @as(u64, mlx.mlx_array_itemsize(arr))) / rows;
                        total += width;
                        dropped +|= width *| @as(u64, e.base);
                    }
                }
            }
        }
        return .{ .width = total, .dropped = dropped };
    }

    /// Positions printed by the trim-inputs line before it elides; the count is always exact.
    const TRIM_LOG_MAX_POS: usize = 32;

    fn appendTrimFmt(buf: []u8, n: *usize, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(buf[n.*..], fmt, args) catch return;
        n.* += s.len;
    }

    /// The trim decision's inputs as one line (the price, the positions, the chosen bill).
    fn formatTrimInputs(
        buf: []u8,
        tokens_len: usize,
        row_bytes: u64,
        budget: u64,
        positions: []const usize,
        cp_bytes: []const u64,
        total: usize,
        chosen: ?usize,
        gated: bool,
    ) []const u8 {
        var n: usize = 0;
        appendTrimFmt(buf, &n, "  [hot-cache] trim inputs: tokens={d} row_bytes={d} budget={d:.2} MB list_len={d} arm={s} survivors=[", .{
            tokens_len,
            row_bytes,
            @as(f64, @floatFromInt(budget)) / (1024.0 * 1024.0),
            total,
            trimBillArm(total, gated),
        });
        const shown = @min(positions.len, TRIM_LOG_MAX_POS);
        for (positions[0..shown], 0..) |p, i| {
            if (i > 0) appendTrimFmt(buf, &n, ",", .{});
            appendTrimFmt(buf, &n, "{d}", .{p});
        }
        if (shown < total) appendTrimFmt(buf, &n, ",...", .{});
        appendTrimFmt(buf, &n, "] ({d} of {d})", .{ shown, total });
        if (chosen) |tl| {
            appendTrimFmt(buf, &n, " chosen={d}", .{tl});
            var chosen_cp: u64 = 0;
            for (positions, 0..) |p, i| {
                if (p == tl and i < cp_bytes.len) {
                    chosen_cp = cp_bytes[i];
                    break;
                }
            }
            appendTrimFmt(buf, &n, " chosen_cp_bytes={d}", .{chosen_cp});
        } else {
            appendTrimFmt(buf, &n, " chosen=none", .{});
        }
        appendTrimFmt(buf, &n, "\n", .{});
        return buf[0..n];
    }

    /// Fires once per oversized commit.
    fn logTrimInputs(
        tokens_len: usize,
        row_bytes: u64,
        budget: u64,
        cps: ?[]const SSMCheckpoint,
        chosen: ?usize,
        gated: bool,
    ) void {
        var pos_buf: [SHED_SIM_MAX]usize = undefined;
        var byte_buf: [SHED_SIM_MAX]u64 = undefined;
        var k: usize = 0;
        if (cps) |list| {
            while (k < list.len and k < SHED_SIM_MAX) : (k += 1) {
                pos_buf[k] = list[k].pos;
                byte_buf[k] = trimmedCheckpointBytes(list, k);
            }
        }
        const total = if (cps) |list| list.len else 0;
        var line: [768]u8 = undefined;
        log.info("{s}", .{formatTrimInputs(&line, tokens_len, row_bytes, budget, pos_buf[0..k], byte_buf[0..k], total, chosen, gated)});
    }

    /// Stack bound for the shed simulation; a longer list falls back to billing every lower checkpoint.
    const SHED_SIM_MAX: usize = 128;

    /// The last retained checkpoint inherits the latest checkpoint's pooled bank.
    /// Price its sliced shape before allocating/copying any multi-GB KV prefix.
    /// Captured aux state already contains the destination's pos % ratio leftover.
    fn trimmedCheckpointBytes(list: []const SSMCheckpoint, index: usize) u64 {
        const dst = &list[index];
        const src = &list[list.len - 1];
        var bytes = ssmCheckpointBytes(dst);
        if (index == list.len - 1 or !checkpointHasQsaPooled(src)) return bytes;
        if (dst.layers.len != src.layers.len) return bytes;
        for (dst.layers, src.layers) |d, from| {
            if (d.conv_state.ctx != null and mlx.mlx_array_size(d.conv_state) > 0) continue;
            if (from.qsa_pooled.ctx == null) continue;
            if (d.qsa_pooled.ctx != null)
                bytes -= @as(u64, mlx.mlx_array_size(d.qsa_pooled)) * @as(u64, mlx.mlx_array_itemsize(d.qsa_pooled));
            const shape = mlx.getShape(from.qsa_pooled);
            const blocks: u64 = @intCast(shape[1]);
            if (blocks == 0) continue;
            const retained = @min(blocks, dst.pos / @as(usize, @intCast(@max(from.qsa_ratio, 1))));
            bytes += (@as(u64, mlx.mlx_array_size(from.qsa_pooled)) / blocks) *
                @as(u64, mlx.mlx_array_itemsize(from.qsa_pooled)) * retained;
        }
        return bytes;
    }

    /// Bytes the checkpoints at or below a candidate trim point cost after the commit path's
    /// span-preserving shed to `allowance`; null when even the last survivor is over.
    fn shedSurvivorBytes(positions: []const usize, bytes: []const u64, allowance: u64, policy: transformer_mod.ThinPolicy) ?u64 {
        var total: u64 = 0;
        for (bytes) |b| total += b;
        if (total <= allowance) return total;
        if (positions.len > SHED_SIM_MAX) return null;
        var pos_buf: [SHED_SIM_MAX]usize = undefined;
        var byte_buf: [SHED_SIM_MAX]u64 = undefined;
        @memcpy(pos_buf[0..positions.len], positions);
        @memcpy(byte_buf[0..bytes.len], bytes);
        var n = positions.len;
        while (total > allowance and n > 1) {
            const drop = transformer_mod.positionDropIndexUsize(pos_buf[0..n], policy);
            total -= byte_buf[drop];
            var k = drop;
            while (k + 1 < n) : (k += 1) {
                pos_buf[k] = pos_buf[k + 1];
                byte_buf[k] = byte_buf[k + 1];
            }
            n -= 1;
        }
        return if (total <= allowance) total else null;
    }

    /// Shared hybrid selector; checkpoints optionally supply the transferred QSA bank's bill.
    fn trimLenForBudgetPure(
        budget: u64,
        limit: usize,
        row_bytes: u64,
        positions: []const usize,
        cp_bytes: []const u64,
        policy: transformer_mod.ThinPolicy,
        cps: ?[]const SSMCheckpoint,
    ) ?usize {
        var byte_buf: [SHED_SIM_MAX]u64 = undefined;
        var k = positions.len;
        while (k > 0) {
            k -= 1;
            const p = positions[k];
            if (p > limit) continue;
            if (p < MIN_CANCELLED_COMMIT_TOKENS) return null;
            const rows = @as(u64, p) * row_bytes;
            if (rows > budget) continue;
            const candidate_bytes = if (cps) |list| blk: {
                // Only the final survivor inherits the bank; lower checkpoints
                // keep their original costs throughout the shed simulation.
                @memcpy(byte_buf[0 .. k + 1], cp_bytes[0 .. k + 1]);
                byte_buf[k] = trimmedCheckpointBytes(list, k);
                break :blk byte_buf[0 .. k + 1];
            } else cp_bytes[0 .. k + 1];
            if (shedSurvivorBytes(positions[0 .. k + 1], candidate_bytes, budget - rows, policy) != null) return p;
        }
        return null;
    }

    /// Which arm `trimLenForBudget` bills a list of this length with (for the log).
    fn trimBillArm(list_len: usize, gated: bool) []const u8 {
        if (!gated) return "all_lower";
        return if (list_len > SHED_SIM_MAX) "all_lower" else "shed";
    }

    /// The pre-shed bill (every lower checkpoint), for a list past `SHED_SIM_MAX` or the ungated arm.
    fn trimLenBillingAllLower(budget: u64, limit: usize, row_bytes: u64, list: []const SSMCheckpoint) ?usize {
        var k = list.len;
        while (k > 0) {
            k -= 1;
            const p = list[k].pos;
            if (p > limit) continue;
            if (p < MIN_CANCELLED_COMMIT_TOKENS) return null;
            var cps_cost: u64 = 0;
            for (list[0 .. k + 1]) |*cp| cps_cost += ssmCheckpointBytes(cp);
            cps_cost = cps_cost - ssmCheckpointBytes(&list[k]) + trimmedCheckpointBytes(list, k);
            if (@as(u64, p) * row_bytes + cps_cost <= budget) return p;
        }
        return null;
    }

    /// Issue #330: the longest retainable prefix length under `budget`, or
    /// null when nothing at or above the commit floor fits. With checkpoints
    /// (hybrid entry) the trim point must be a RESTORABLE position — a
    /// checkpoint's own `pos`, and its cost includes the checkpoints that survive the commit's
    /// shed. Plain attention restores at any length. `limit` caps the answer.
    fn trimLenForBudget(
        self: *const HotPrefixCache,
        budget: u64,
        limit: usize,
        row_bytes: u64,
        cps: ?[]const SSMCheckpoint,
    ) ?usize {
        if (cps) |list| {
            if (list.len > 0) {
                // Arch gate: the ungated arm prices every lower checkpoint, as before.
                if (self.cp_thin == .min_span) return trimLenBillingAllLower(budget, limit, row_bytes, list);
                if (list.len > SHED_SIM_MAX) return trimLenBillingAllLower(budget, limit, row_bytes, list);
                var pos_buf: [SHED_SIM_MAX]usize = undefined;
                var byte_buf: [SHED_SIM_MAX]u64 = undefined;
                for (list, 0..) |*cp, i| {
                    pos_buf[i] = cp.pos;
                    byte_buf[i] = ssmCheckpointBytes(cp);
                }
                return trimLenForBudgetPure(budget, limit, row_bytes, pos_buf[0..list.len], byte_buf[0..list.len], self.cp_thin, list);
            }
        }
        if (row_bytes == 0) return null;
        const fit: usize = @intCast(budget / row_bytes);
        const len = @min(fit, limit);
        if (len < MIN_CANCELLED_COMMIT_TOKENS) return null;
        return len;
    }

    /// Find the entry with the longest EFFECTIVELY RESTORABLE prefix shared
    /// with `prompt_ids` and matching `(has_tools, quant_config)`. For a hybrid
    /// target that means the highest SSM checkpoint at or below the raw token
    /// match; a longer raw match with no usable checkpoint must not hide an
    /// older entry that can actually restore. Returns the entry index and raw
    /// shared-prefix length; null if no entry matches the key. Wave 1.A:
    /// the config filter exists because cross-config buffer layouts differ
    /// — a slot running `kv_quant=4` cannot restore from an entry committed
    /// in dense (or 8-bit) mode and vice versa. The full `KVQuantConfig`
    /// (scheme + bits + group_size) is compared because `Scheme.affine`
    /// covers BOTH 4-bit and 8-bit packings: filtering on `Scheme` alone
    /// would let a 4-bit entry alias to an 8-bit slot and crash SDPA on
    /// restore. The match stops at the first media item whose position or
    /// pixels differ (`mediaSharedBound`). See
    /// `tests/test_kv_quant_per_request.sh`.
    fn findBestRestorableMatch(
        self: *const HotPrefixCache,
        prompt_ids: []const u32,
        has_tools: bool,
        media: []const MediaSpan,
        quant_config: kv_quant.KVQuantConfig,
        require_ssm_checkpoint: bool,
        probe: ?*MatchProbe,
    ) ?struct { idx: usize, shared: usize } {
        const m = self.findBestRestorableMatchWithModule(prompt_ids, has_tools, media, quant_config, require_ssm_checkpoint, probe, null) orelse return null;
        return .{ .idx = m.idx, .shared = m.shared };
    }

    const Match = struct { idx: usize, shared: usize, cut: usize = 0 };

    fn findBestRestorableMatchWithModule(
        self: *const HotPrefixCache,
        prompt_ids: []const u32,
        has_tools: bool,
        media: []const MediaSpan,
        quant_config: kv_quant.KVQuantConfig,
        require_ssm_checkpoint: bool,
        probe: ?*MatchProbe,
        module_request: ?ModuleRequest,
    ) ?Match {
        var best_idx: ?usize = null;
        var best_shared: usize = 0;
        var best_effective: usize = 0;
        var best_cut: usize = 0;
        for (self.entries.items, 0..) |*e, i| {
            // A checked-out entry's buffers belong to another slot; its snapshot is empty.
            if (e.checked_out_by != null) continue;
            if (e.has_tools != has_tools) continue;
            if (!std.meta.eql(e.quant_config, quant_config)) continue;

            const max_shared = @min(e.tokens.len, prompt_ids.len, mediaSharedBound(e.media, media));
            const shared = token_scan.commonPrefixLen(u32, e.tokens[0..max_shared], prompt_ids);

            // Record the RAW match before the restorability filter can drop
            // this candidate — a null return with a long raw match is the
            // expensive miss, and the only place that fact still exists.
            if (probe) |p| {
                p.candidates += 1;
                if (shared > p.best_raw) p.best_raw = shared;
            }

            if (e.module) |m| {
                const request = module_request orelse continue;
                if (!ModuleBinding.same(m.binding, request.binding) or m.n == 0) continue;
                // An entry that ends inside the prompt restores whole. One that outruns the prompt or leaves it is
                // worth what the plugin can cut it to, text only: its key covers image rows a cut cannot re-derive. A keyed
                // request takes none: an imported entry holds no direction, so a cut would replay its window plain.
                const whole = shared == m.n and m.n < prompt_ids.len;
                const cut = if (whole or !request.cuts or request.binding.variant != 0 or e.media.len > 0 or spansBelow(media, shared).len > 0) 0 else @min(shared, prompt_ids.len -| 1);
                const worth = if (whole) m.n else if (request.binding.peer != null) cut else cut -| MODULE_CUT_COST;
                if (worth <= best_effective) continue;
                var key: u64 = 0;
                const had_error = mlx.errorPending();
                if (!plugin_driver.auxPrefixKey(request.binding.xfm, e.tokens, request.media_rows, &key).isOk()) {
                    mlx.dropLatchedErrorUnless(had_error);
                    continue;
                }
                if (variantKey(key, request.binding.variant) != m.prefix_key) continue;
                best_effective = worth;
                best_shared = if (whole) m.n else cut;
                best_cut = cut;
                best_idx = i;
                continue;
            }
            if (module_request != null) continue;
            const tail: ?*const KVCacheSnapshot = if (e.ring_tail) |*t| t else null;
            const effective = if (require_ssm_checkpoint) blk: {
                const cps = e.ssm_checkpoints orelse continue;
                const cp = highestCheckpointAtOrBelow(cps, shared) orelse continue;
                if (!ringRestores(&e.snapshot, cp.pos, prompt_ids.len) and !(tail != null and tailRestores(tail.?, cp.pos, prompt_ids.len))) continue;
                break :blk cp.pos;
            } else if (ringRestores(&e.snapshot, shared, prompt_ids.len)) shared else if (tail != null and tailRestores(tail.?, @min(shared, tail.?.step), prompt_ids.len)) @min(shared, tail.?.step) else continue;
            if (effective > best_effective or
                (effective == best_effective and shared > best_shared))
            {
                best_effective = effective;
                best_shared = shared;
                best_idx = i;
            }
        }
        if (best_idx) |idx| return .{ .idx = idx, .shared = best_shared, .cut = best_cut };
        return null;
    }

    /// Checkpoint selection across RAM and committed disk records, with RAM winning ties: an entry restored whole,
    /// or a RAM entry the plugin cuts to what the prompt shares with it (`ModuleMatch.cut`).
    /// Keys use each candidate's IDs and the request's media rows. Retain the source and stable ID.
    pub fn findModuleMatch(
        self: *HotPrefixCache,
        binding: ModuleBinding,
        prompt_ids: []const u32,
        has_tools: bool,
        media: []const MediaSpan,
        media_rows: ?Array,
        quant_config: kv_quant.KVQuantConfig,
    ) ?ModuleMatch {
        return self.moduleMatch(.{ .binding = binding, .media_rows = media_rows, .cuts = binding.cuts() }, prompt_ids, has_tools, media, quant_config);
    }

    /// `findModuleMatch` among the entries that restore whole: what is left when the plugin holds no cut.
    pub fn findWholeModuleMatch(
        self: *HotPrefixCache,
        binding: ModuleBinding,
        prompt_ids: []const u32,
        has_tools: bool,
        media: []const MediaSpan,
        media_rows: ?Array,
        quant_config: kv_quant.KVQuantConfig,
    ) ?ModuleMatch {
        return self.moduleMatch(.{ .binding = binding, .media_rows = media_rows, .cuts = false }, prompt_ids, has_tools, media, quant_config);
    }

    /// The longest start the text prompt `ids` shares with an entry, whether or not anything restores there.
    pub fn sharedModuleStart(self: *const HotPrefixCache, binding: ModuleBinding, ids: []const u32, has_tools: bool, quant_config: kv_quant.KVQuantConfig) usize {
        var best: usize = 0;
        for (self.entries.items) |*e| {
            const m = e.module orelse continue;
            if (e.checked_out_by != null or e.has_tools != has_tools or e.media.len > 0) continue;
            if (!std.meta.eql(e.quant_config, quant_config) or !ModuleBinding.same(m.binding, binding)) continue;
            best = @max(best, sharedStart(e.tokens, ids));
        }
        return best;
    }

    fn moduleMatch(self: *HotPrefixCache, request: ModuleRequest, prompt_ids: []const u32, has_tools: bool, media: []const MediaSpan, quant_config: kv_quant.KVQuantConfig) ?ModuleMatch {
        const binding = request.binding;
        const media_rows = request.media_rows;
        if (binding.peer != null and (media_rows != null or media.len != 0 or binding.variant != 0)) return null;
        var best: ?ModuleMatch = null;
        if (self.findBestRestorableMatchWithModule(prompt_ids, has_tools, media, quant_config, false, null, request)) |m| {
            const e = &self.entries.items[m.idx];
            best = .{ .entry_id = e.id, .n = m.shared, .prefix_key = e.module.?.prefix_key, .cut = m.cut };
        }
        const d = if (self.disk) |*dd| dd else return best;
        var candidates = std.ArrayList(kv_disk_cache.DiskTier.ModuleCandidate).empty;
        defer candidates.deinit(d.allocator);
        defer self.syncModuleLosses();
        d.moduleCandidates(prompt_ids, has_tools, quant_config, media, &candidates) catch return best;
        for (candidates.items) |candidate| {
            if (best) |b| if (candidate.n <= b.n) break;
            var key: u64 = 0;
            const had_error = mlx.errorPending();
            const verdict = plugin_driver.auxPrefixKey(binding.xfm, prompt_ids[0..candidate.n], media_rows, &key);
            mlx.dropLatchedErrorUnless(had_error);
            if (!verdict.isOk() or variantKey(key, binding.variant) != candidate.prefix_key) continue;
            return .{ .source = .disk, .disk_id = candidate.id, .n = candidate.n, .prefix_key = candidate.prefix_key };
        }
        return best;
    }

    pub const RamModuleHit = struct {
        payload: ModulePayload,
        tokens: []const u32,
        quant_config: kv_quant.KVQuantConfig,
        cache_key: u64,
        has_tools: bool,
        media: []const MediaSpan,
        session: u64,
    };

    fn ramHit(e: *const Entry) ?RamModuleHit {
        return .{
            .payload = e.module orelse return null,
            .tokens = e.tokens,
            .quant_config = e.quant_config,
            .cache_key = e.cache_key,
            .has_tools = e.has_tools,
            .media = e.media,
            .session = 0,
        };
    }

    /// The RAM entry a session's newest tip names (`ramHitOfTip`).
    pub fn findSessionTip(self: *HotPrefixCache, session: u64) ?RamModuleHit {
        return self.ramHitOfTip(self.sessionTip(session) orelse return null, session);
    }

    /// The RAM entry a tip names: its prompt boundary as the index recorded it, never a decode-end tail and never an
    /// entry a slot has checked out. Null when the entry has left RAM (the SSD may still hold it).
    pub fn ramHitOfTip(self: *const HotPrefixCache, tip: SessionTip, session: u64) ?RamModuleHit {
        for (self.entries.items) |*e| {
            const m = e.module orelse continue;
            if (m.tail_from != 0 or e.checked_out_by != null) continue;
            if (e.tokens.len != tip.n or e.boundary != tip.id) continue;
            var hit = ramHit(e) orelse continue;
            hit.session = session;
            return hit;
        }
        return null;
    }

    /// The decode-end entry a session export sends beside the tip's boundary. Identity rule: the entry was committed by
    /// this session's request right after this very boundary commit (its session, and its `boundary_seq` is the tip's
    /// seq, so a cancelled request's late tail never replaces its retry's), in the boundary's context (binding with its
    /// variant, tools, quant config, no media), its tokens extend the boundary and its prompt is the boundary or one past
    /// it. Checked here at every export. Null when there is none. The identity lives on the entry and the tip's seq is
    /// in the index, so a tip read back from the index finds it as well.
    pub fn ramTailOfTip(self: *const HotPrefixCache, tip: SessionTip, session: u64) ?RamModuleHit {
        if (session == 0 or tip.seq == 0) return null;
        const boundary = self.ramHitOfTip(tip, session) orelse return null;
        const n = boundary.tokens.len;
        var best: ?*const Entry = null;
        for (self.entries.items) |*e| {
            const m = e.module orelse continue;
            if (m.tail_from == 0 or m.session != session or m.boundary_seq != tip.seq) continue;
            if (m.tail_from < n or m.tail_from > n + 1) continue;
            if (e.tokens.len <= n or e.checked_out_by != null or e.media.len != 0 or boundary.media.len != 0) continue;
            if (!ModuleBinding.same(m.binding, boundary.payload.binding) or m.binding.variant != tip.variant) continue;
            if (e.has_tools != boundary.has_tools or !std.meta.eql(e.quant_config, boundary.quant_config)) continue;
            if (!std.mem.eql(u32, e.tokens[0..n], boundary.tokens)) continue;
            if (best == null or e.last_used > best.?.last_used) best = e;
        }
        var hit = ramHit(best orelse return null) orelse return null;
        hit.session = session;
        return hit;
    }

    pub fn findRamModule(
        self: *const HotPrefixCache,
        binding: ModuleBinding,
        prompt_ids: []const u32,
        has_tools: bool,
        quant_config: kv_quant.KVQuantConfig,
    ) ?RamModuleHit {
        var best: ?*const Entry = null;
        var best_n: usize = 0;
        for (self.entries.items) |*e| {
            if (e.checked_out_by != null or e.has_tools != has_tools or !std.meta.eql(e.quant_config, quant_config) or e.media.len != 0) continue;
            const m = e.module orelse continue;
            if (m.tail_from != 0 or m.n == 0 or m.n > prompt_ids.len) continue;
            if (!ModuleBinding.same(m.binding, binding)) continue;
            if (m.n < best_n) continue;
            if (m.n == best_n and best != null and e.last_used <= best.?.last_used) continue;
            if (!std.mem.eql(u32, e.tokens[0..m.n], prompt_ids[0..m.n])) continue;
            var key: u64 = 0;
            const had_error = mlx.errorPending();
            if (!plugin_driver.auxPrefixKey(binding.xfm, e.tokens, null, &key).isOk()) {
                mlx.dropLatchedErrorUnless(had_error);
                continue;
            }
            if (variantKey(key, binding.variant) != m.prefix_key) continue;
            best = e;
            best_n = m.n;
        }
        return ramHit(best orelse return null);
    }

    /// Where a session's newest prompt boundary is: `boundary.id` and the token count name the entry in RAM or on the
    /// SSD, `seq` orders a session's commits across restarts.
    pub const SessionTip = struct {
        id: u64,
        n: usize,
        variant: u64,
        seq: u64,
        /// In the persisted index: a tip goes there only once its record is committed on the SSD (`persistDurableTips`).
        persisted: bool = false,
    };

    pub const MAX_SESSION_TIPS: usize = 4096;
    const SESSION_TIP_CEILING: usize = 16;

    pub fn sessionTip(self: *HotPrefixCache, session: u64) ?SessionTip {
        if (session == 0) return null;
        self.seedSessionTips();
        if (self.session_tips.get(session)) |tip| return tip;
        const record = (self.tipIndex() orelse return null).find(session) orelse return null;
        const tip = tipOf(record);
        _ = self.noteSessionTip(session, tip, false);
        return tip;
    }

    /// The session's newest tip of a boundary not in `tried`: the fallback when the records of the tips tried are gone.
    pub fn sessionTipExcluding(self: *HotPrefixCache, session: u64, tried: []const u64) ?SessionTip {
        const index = self.tipIndex() orelse return null;
        return tipOf(index.findExcluding(session, tried) orelse return null);
    }

    /// A session's tips newest first, each boundary once: a lookup tries one, and `next` is another boundary when its
    /// record is gone. Visits at most the boundaries the persisted index keeps.
    pub const TipWalk = struct {
        session: u64,
        tried: [session_index_mod.TIPS_PER_SESSION]u64 = undefined,
        count: usize = 0,

        pub fn next(self: *TipWalk, hc: *HotPrefixCache) ?SessionTip {
            if (self.count == self.tried.len) return null;
            const found = if (self.count == 0) hc.sessionTip(self.session) else hc.sessionTipExcluding(self.session, self.tried[0..self.count]);
            const tip = found orelse return null;
            self.tried[self.count] = tip.id;
            self.count += 1;
            return tip;
        }
    };

    fn tipOf(record: session_index_mod.Tip) SessionTip {
        return .{ .id = record.id, .n = @intCast(record.n), .variant = record.variant, .seq = record.seq, .persisted = true };
    }

    /// The persisted index, opened beside the SSD tier's records once there is a tier.
    fn tipIndex(self: *HotPrefixCache) ?*session_index_mod.Index {
        if (self.session_index) |*index| return index;
        const d = if (self.disk) |*dd| dd else return null;
        const path = std.fmt.allocPrint(self.allocator, "{s}/session-tips.bin", .{d.root}) catch return null;
        defer self.allocator.free(path);
        self.session_index = session_index_mod.Index.init(self.allocator, d.io, path, self.session_file_cap) catch return null;
        return &self.session_index.?;
    }

    /// The persisted tips are what a restart lost: the newest few return to memory, and new commit orders start above
    /// every one. Waits for a tier, so nothing is handed out before the file has been read.
    fn seedSessionTips(self: *HotPrefixCache) void {
        if (self.session_tips_seeded) return;
        const index = self.tipIndex() orelse return;
        self.session_tips_seeded = true;
        var records = std.ArrayList(session_index_mod.Tip).empty;
        defer records.deinit(self.allocator);
        index.load(&records) catch return;
        if (records.items.len == 0) return;
        self.session_seq = @max(self.session_seq, records.items[records.items.len - 1].seq);
        for (records.items[records.items.len -| self.session_tip_cap..]) |record| _ = self.noteSessionTip(record.session, tipOf(record), false);
    }

    fn nextSessionSeq(self: *HotPrefixCache) u64 {
        self.seedSessionTips();
        self.session_seq += 1;
        return self.session_seq;
    }

    /// A newer commit of a session replaces its tip; an older one never does. A `fresh` tip (a commit, not a read of the
    /// index) serves RAM exports at once and reaches the persisted index when its record is durable.
    fn noteSessionTip(self: *HotPrefixCache, session: u64, tip: SessionTip, fresh: bool) bool {
        if (session == 0) return false;
        if (self.session_tips.get(session)) |old| if (old.seq > tip.seq) return false;
        if (self.session_tips.count() >= self.session_tip_cap and !self.session_tips.contains(session)) self.makeRoomForSessionTip();
        var held = tip;
        held.persisted = !fresh;
        self.session_tips.put(self.allocator, session, held) catch return false;
        if (fresh) {
            self.tips_unpersisted = true;
            self.persistDurableTips();
        }
        return true;
    }

    fn publishSessionBoundary(self: *HotPrefixCache, session: u64, e: *const Entry) u64 {
        if (session == 0) return 0;
        const seq = self.nextSessionSeq();
        const tip: SessionTip = .{ .id = e.boundary, .n = e.tokens.len, .variant = e.module.?.binding.variant, .seq = seq };
        return if (self.noteSessionTip(session, tip, true)) seq else 0;
    }

    /// Memory gives up a tip nothing needs: one the file holds, else one no entry resolves. A live tip that has no
    /// record to persist (a checkpoint below the SSD floor, no tier) leaves only at the ceiling.
    fn makeRoomForSessionTip(self: *HotPrefixCache) void {
        if (self.dropOldestSessionTip(true) or self.dropGoneSessionTip()) return;
        if (self.session_tips.count() < SESSION_TIP_CEILING * self.session_tip_cap) return;
        log.warn("[hot-cache] {d} session tips are live: forgetting the oldest\n", .{self.session_tips.count()});
        _ = self.dropOldestSessionTip(false);
    }

    /// Drops a tip whose boundary is in neither RAM nor an SSD record, committed or still being written.
    fn dropGoneSessionTip(self: *HotPrefixCache) bool {
        const d = if (self.disk) |*dd| dd else null;
        var it = self.session_tips.iterator();
        while (it.next()) |kv| {
            const tip = kv.value_ptr.*;
            if (self.ramHoldsBoundary(tip)) continue;
            if (d) |tier| if (tier.moduleByBoundaryNow(tip.id, tip.n) != null or tier.moduleWritePending(tip.id, tip.n)) continue;
            return self.session_tips.remove(kv.key_ptr.*);
        }
        return false;
    }

    fn ramHoldsBoundary(self: *const HotPrefixCache, tip: SessionTip) bool {
        for (self.entries.items) |*e| {
            if (e.module != null and e.tokens.len == tip.n and e.boundary == tip.id) return true;
        }
        return false;
    }

    fn dropOldestSessionTip(self: *HotPrefixCache, persisted_only: bool) bool {
        var oldest: ?u64 = null;
        var oldest_seq: u64 = std.math.maxInt(u64);
        var it = self.session_tips.iterator();
        while (it.next()) |kv| {
            if (persisted_only and !kv.value_ptr.persisted) continue;
            if (kv.value_ptr.seq < oldest_seq) {
                oldest_seq = kv.value_ptr.seq;
                oldest = kv.key_ptr.*;
            }
        }
        return if (oldest) |k| self.session_tips.remove(k) else false;
    }

    /// Appends to the persisted index each tip whose record is committed on the SSD. A tip published before its record
    /// is written would outlive a stop in between, and a restart would find a session pointing at nothing.
    fn persistDurableTips(self: *HotPrefixCache) void {
        if (!self.tips_unpersisted) return;
        const d = if (self.disk) |*dd| dd else return;
        const index = self.tipIndex() orelse return;
        d.pollModuleWrites();
        var waiting = false;
        var it = self.session_tips.iterator();
        while (it.next()) |kv| {
            const tip = kv.value_ptr;
            if (tip.persisted) continue;
            if (d.moduleByBoundaryNow(tip.id, tip.n) == null) {
                waiting = true;
                continue;
            }
            index.append(.{ .session = kv.key_ptr.*, .id = tip.id, .n = tip.n, .variant = tip.variant, .seq = tip.seq }) catch |err| {
                if (!self.index_append_failing) log.warn("[session-index] append failed, the tip stays unpersisted and retries on the next flush: {s}\n", .{@errorName(err)});
                self.index_append_failing = true;
                self.disk_dirty = true;
                waiting = true;
                break;
            };
            self.index_append_failing = false;
            tip.persisted = true;
        }
        self.tips_unpersisted = waiting;
        while (self.session_tips.count() > self.session_tip_cap and self.dropOldestSessionTip(true)) {}
    }

    /// Whether a session other than `session` has the prompt boundary of `e` as its tip: a commit that supersedes `e`
    /// leaves it, and its owed SSD write, for that session's export.
    fn heldByOtherSession(self: *const HotPrefixCache, e: *const Entry, session: u64) bool {
        if (e.module == null) return false;
        var it = self.session_tips.iterator();
        while (it.next()) |kv| {
            if (kv.key_ptr.* == session) continue;
            const t = kv.value_ptr.*;
            if (t.id == e.boundary and t.n == e.tokens.len) return true;
        }
        return false;
    }

    fn covers(e: *const Entry, binding: ModuleBinding, ids: []const u32, media: []const MediaSpan, has_tools: bool, quant_config: kv_quant.KVQuantConfig) bool {
        if (e.checked_out_by != null) return false;
        const m = e.module orelse return false;
        return tokensCoveredBy(binding, ids, media, has_tools, quant_config, m.binding, e.tokens, e.media, e.has_tools, e.quant_config);
    }

    /// A covered import has a result. Its sequence is nonzero only when this call gave the session a new tip.
    pub fn claimCovering(
        self: *HotPrefixCache,
        binding: ModuleBinding,
        ids: []const u32,
        media: []const MediaSpan,
        has_tools: bool,
        quant_config: kv_quant.KVQuantConfig,
        session: u64,
    ) ?ModuleCommit {
        return self.claimCoveringWithBoundary(binding, ids, null, media, has_tools, quant_config, session);
    }

    pub fn claimCoveringBoundary(
        self: *HotPrefixCache,
        binding: ModuleBinding,
        ids: []const u32,
        prefix_key: u64,
        media: []const MediaSpan,
        has_tools: bool,
        quant_config: kv_quant.KVQuantConfig,
        session: u64,
    ) ?ModuleCommit {
        const eff_media = spansBelow(media, ids.len);
        const want_id = boundary_mod.id(variantKey(prefix_key, binding.variant), ids, eff_media, has_tools, quant_config);
        return self.claimCoveringWithBoundary(binding, ids, want_id, media, has_tools, quant_config, session);
    }

    fn claimCoveringWithBoundary(
        self: *HotPrefixCache,
        binding: ModuleBinding,
        ids: []const u32,
        want_boundary: ?u64,
        media: []const MediaSpan,
        has_tools: bool,
        quant_config: kv_quant.KVQuantConfig,
        session: u64,
    ) ?ModuleCommit {
        if (session == 0) return if (self.hasModuleCovering(binding, ids, media, has_tools, quant_config))
            .{ .n = ids.len, .entry_id = 0 }
        else
            null;
        if (self.exactModuleBoundary(binding, ids, media, has_tools, quant_config)) |e| {
            if (want_boundary) |want| if (e.boundary != want) {
                return .{ .n = ids.len, .entry_id = 0, .seq = 0 };
            };
            const seq = if (self.sessionCoversBoundary(session, e)) 0 else self.publishSessionBoundary(session, e);
            return .{ .n = ids.len, .entry_id = e.id, .seq = seq };
        }
        if (self.sessionCoversTokens(session, binding, ids, media, has_tools, quant_config)) {
            return .{ .n = ids.len, .entry_id = 0, .seq = 0 };
        }
        return null;
    }

    fn tokensCoveredBy(
        binding: ModuleBinding,
        ids: []const u32,
        media: []const MediaSpan,
        has_tools: bool,
        quant_config: kv_quant.KVQuantConfig,
        newer_binding: ModuleBinding,
        newer_tokens: []const u32,
        newer_media: []const MediaSpan,
        newer_has_tools: bool,
        newer_quant: kv_quant.KVQuantConfig,
    ) bool {
        if (!ModuleBinding.same(binding, newer_binding) or has_tools != newer_has_tools) return false;
        if (!std.meta.eql(quant_config, newer_quant) or ids.len > newer_tokens.len) return false;
        if (mediaSharedBound(media, newer_media) < ids.len) return false;
        if (ids.len > 0 and ids[ids.len - 1] != newer_tokens[ids.len - 1]) return false;
        return std.mem.eql(u32, ids, newer_tokens[0..ids.len]);
    }

    fn sessionCoversTokens(
        self: *HotPrefixCache,
        session: u64,
        binding: ModuleBinding,
        ids: []const u32,
        media: []const MediaSpan,
        has_tools: bool,
        quant_config: kv_quant.KVQuantConfig,
    ) bool {
        const tip = self.sessionTip(session) orelse return false;
        if (tip.n < ids.len or tip.variant != binding.variant) return false;
        const eff_media = spansBelow(media, ids.len);
        if (self.ramHitOfTip(tip, session)) |newer| {
            return tokensCoveredBy(binding, ids, eff_media, has_tools, quant_config, newer.payload.binding, newer.tokens, newer.media, newer.has_tools, newer.quant_config);
        }
        const disk = if (self.disk) |*d| d else return false;
        const newer = disk.moduleByBoundaryNow(tip.id, tip.n) orelse return false;
        return tokensCoveredBy(binding, ids, eff_media, has_tools, quant_config, binding, newer.tokens, newer.media, newer.has_tools, newer.quant);
    }

    /// If `entry_id` is `session`'s current tip in RAM, returns that tip's nonzero sequence.
    pub fn sessionTipSeqForEntry(self: *HotPrefixCache, session: u64, entry_id: u64) ?u64 {
        const tip = self.sessionTip(session) orelse return null;
        if (tip.seq == 0) return null;
        for (self.entries.items) |*e| {
            if (e.id != entry_id) continue;
            const m = e.module orelse return null;
            if (e.boundary == tip.id and e.tokens.len == tip.n and m.binding.variant == tip.variant) return tip.seq;
            return null;
        }
        return null;
    }

    pub fn hasSessionTail(self: *const HotPrefixCache, session: u64, boundary_seq: u64) bool {
        if (session == 0 or boundary_seq == 0) return false;
        for (self.entries.items) |*e| {
            const m = e.module orelse continue;
            if (m.tail_from > 0 and m.session == session and m.boundary_seq == boundary_seq) return true;
        }
        return false;
    }

    /// If `ids` is `session`'s exact current tip on SSD (not in RAM), returns that tip's nonzero sequence.
    pub fn ssdCurrentTipSeq(
        self: *HotPrefixCache,
        session: u64,
        binding: ModuleBinding,
        ids: []const u32,
        prefix_key: u64,
        media: []const MediaSpan,
        has_tools: bool,
        quant_config: kv_quant.KVQuantConfig,
    ) ?u64 {
        const tip = self.sessionTip(session) orelse return null;
        if (tip.seq == 0 or tip.n != ids.len or tip.variant != binding.variant) return null;
        const eff_media = spansBelow(media, ids.len);
        if (boundary_mod.id(variantKey(prefix_key, binding.variant), ids, eff_media, has_tools, quant_config) != tip.id) return null;
        if (self.ramHitOfTip(tip, session) != null) return null;
        const disk = if (self.disk) |*d| d else return null;
        const cur = disk.moduleByBoundaryNow(tip.id, tip.n) orelse return null;
        if (!tokensCoveredBy(binding, ids, eff_media, has_tools, quant_config, binding, cur.tokens, cur.media, cur.has_tools, cur.quant)) return null;
        return tip.seq;
    }

    fn sessionCoversBoundary(self: *HotPrefixCache, session: u64, e: *const Entry) bool {
        const tip = self.sessionTip(session) orelse return false;
        if (tip.id == e.boundary) return true;
        if (tip.n <= e.tokens.len or tip.variant != e.module.?.binding.variant) return false;
        return self.sessionCoversTokens(session, e.module.?.binding, e.tokens, e.media, e.has_tools, e.quant_config);
    }

    pub fn exactModuleBoundary(
        self: *const HotPrefixCache,
        binding: ModuleBinding,
        ids: []const u32,
        media: []const MediaSpan,
        has_tools: bool,
        quant_config: kv_quant.KVQuantConfig,
    ) ?*const Entry {
        for (self.entries.items) |*e| {
            if (e.tokens.len != ids.len or !covers(e, binding, ids, media, has_tools, quant_config) or e.module.?.tail_from != 0) continue;
            return e;
        }
        return null;
    }

    const peer_boundary_checkout = std.math.maxInt(usize);

    pub fn pinPeerBoundary(self: *HotPrefixCache, entry_id: u64) bool {
        for (self.entries.items) |*e| {
            if (e.id != entry_id or e.checked_out_by != null) continue;
            e.checked_out_by = peer_boundary_checkout;
            return true;
        }
        return false;
    }

    pub fn unpinPeerBoundary(self: *HotPrefixCache) void {
        self.releaseCheckout(peer_boundary_checkout, "peer bundle");
    }

    pub fn hasModuleCovering(
        self: *const HotPrefixCache,
        binding: ModuleBinding,
        ids: []const u32,
        media: []const MediaSpan,
        has_tools: bool,
        quant_config: kv_quant.KVQuantConfig,
    ) bool {
        for (self.entries.items) |*e| {
            if (covers(e, binding, ids, media, has_tools, quant_config)) return true;
        }
        return false;
    }

    /// Re-find by ID after admission. The entry stays: the slot's state shares its buffers until its
    /// first write copies them, so a request that ends without committing leaves it resumable. A failed
    /// restore loses the candidate. Zero means go cold.
    /// Caller updates slot counters and calls auxBeginPrompt at the returned n (zero establishes a cold slot).
    pub fn restoreModule(self: *HotPrefixCache, binding: ModuleBinding, entry_id: u64, slot: u32) usize {
        self.last_restored_used = null;
        self.last_restored_shared = 0;
        self.last_restored_disk_id = null;
        for (self.entries.items, 0..) |*e, i| {
            if (e.id != entry_id) continue;
            const payload = e.module orelse return 0;
            if (!ModuleBinding.same(payload.binding, binding)) return 0;
            const had_error = mlx.errorPending();
            if (!plugin_driver.auxRestoreAt(binding.xfm, slot, payload.snapshot, payload.n).isOk() or
                (binding.peer != null and (mlx.errorPending() or !tensor_prefix.restore(binding.peer.?, slot, payload.mirror_id, payload.n))))
            {
                mlx.dropLatchedErrorUnless(had_error);
                self.evictAt(i, "module restore failed");
                return 0;
            }
            e.last_used = self.bumpCounter();
            e.touched_ms = crt.monotonicMs();
            e.arc_list = .frequent;
            self.arcNoteServed(e, payload.n);
            // Evicting the entry this request runs on frees nothing while the slot shares it.
            self.last_restored_used = e.last_used;
            return payload.n;
        }
        return 0;
    }

    /// Restore by move: the capacity the plugin reports for the entry a slot was restored whole from at `n`, when
    /// dropping it would leave the live state its buffers' sole owner; null when an owed export keeps the snapshot or
    /// the request that read the prompt still runs on those buffers.
    pub fn restoredModuleCapacity(self: *HotPrefixCache, binding: ModuleBinding, n: usize) ?u64 {
        const i = self.movableRestoredModule(binding, n) orelse return null;
        var info: plugin_abi.AuxSnapshotInfo = .{};
        if (!plugin_driver.auxDescribe(binding.xfm, self.entries.items[i].module.?.snapshot, &info).isOk() or info.capacity <= n) return null;
        return info.capacity;
    }

    /// Drops the entry `restoredModuleCapacity` named, so the slot's appends write in place; false when none.
    pub fn moveRestoredModule(self: *HotPrefixCache, binding: ModuleBinding, n: usize) bool {
        const i = self.movableRestoredModule(binding, n) orelse return false;
        self.last_restored_used = null;
        self.evictAt(i, "restored by move");
        return true;
    }

    fn movableRestoredModule(self: *const HotPrefixCache, binding: ModuleBinding, n: usize) ?usize {
        const used = self.last_restored_used orelse return null;
        for (self.entries.items, 0..) |*e, i| {
            if (e.last_used != used) continue;
            const m = e.module orelse return null;
            if (m.n != n or !ModuleBinding.same(m.binding, binding) or self.moduleExportOwed(m) or m.answering or m.shared) return null;
            return i;
        }
        return null;
    }

    /// `restoreModule` of an entry that outruns the prompt or leaves it: the plugin cuts a snapshot of at most `cut`
    /// tokens off the entry's, the slot is restored from that, and the entry stays as it was. On a tensor group every
    /// rank cuts the host's rows itself. Returns where the slot stands; zero when no such prefix is held. The ranks may
    /// then stand apart until the caller begins the prompt again, and an entry a worker refused is gone.
    pub fn restoreModuleCut(self: *HotPrefixCache, binding: ModuleBinding, entry_id: u64, slot: u32, cut: usize) usize {
        self.last_restored_used = null;
        self.last_restored_shared = 0;
        self.last_restored_disk_id = null;
        for (self.entries.items, 0..) |*e, i| {
            if (e.id != entry_id) continue;
            const payload = e.module orelse return 0;
            if (!ModuleBinding.same(payload.binding, binding)) return 0;
            const had_error = mlx.errorPending();
            const n = if (binding.peer != null) restoreRankCut(binding, payload.snapshot, slot, cut) else restoreCut(binding, payload.snapshot, slot, cut);
            if (n == 0) {
                mlx.dropLatchedErrorUnless(had_error);
                return 0;
            }
            if (binding.peer) |p| if (!tensor_prefix.restore(p, slot, payload.mirror_id, n)) {
                mlx.dropLatchedErrorUnless(had_error);
                self.evictAt(i, "module restore failed");
                return 0;
            };
            self.noteRestore(e, n);
            if (arcReuse(n, e.tokens.len)) {
                e.arc_list = .frequent;
                self.arcNoteServed(e, n);
            }
            self.last_restored_used = e.last_used;
            return n;
        }
        return 0;
    }

    fn restoreRankCut(binding: ModuleBinding, snapshot: plugin_abi.Handle, slot: u32, cut: usize) usize {
        return if (plugin_driver.auxRestoreAt(binding.xfm, slot, snapshot, cut).isOk() and !mlx.errorPending()) cut else 0;
    }

    fn restoreCut(binding: ModuleBinding, snapshot: plugin_abi.Handle, slot: u32, cut: usize) usize {
        const part = plugin_driver.auxSlice(binding.xfm, snapshot, cut) orelse return 0;
        defer plugin_driver.auxFree(binding.xfm, part);
        var info: plugin_abi.AuxSnapshotInfo = .{};
        if (!plugin_driver.auxDescribe(binding.xfm, part, &info).isOk() or info.n == 0 or info.n > cut) return 0;
        if (!plugin_driver.auxRestoreAt(binding.xfm, slot, part, info.n).isOk()) return 0;
        return @intCast(info.n);
    }

    /// Tokens a RAM restore would cover for a text prompt, read without touching any state. A
    /// pre-filter only: the SSD tier, a lien, a QSA gap or a checkout taken since can still change
    /// what the real lookup restores.
    pub fn peekMatchedTokens(self: *const HotPrefixCache, prompt_ids: []const u32, has_tools: bool, quant_config: kv_quant.KVQuantConfig, require_ssm_checkpoint: bool) usize {
        const m = self.findBestRestorableMatch(prompt_ids, has_tools, &.{}, quant_config, require_ssm_checkpoint, null) orelse return 0;
        if (!require_ssm_checkpoint) return m.shared;
        const cps = self.entries.items[m.idx].ssm_checkpoints orelse return 0;
        const cp = highestCheckpointAtOrBelow(cps, m.shared) orelse return 0;
        return cp.pos;
    }

    /// `peekMatchedTokens` among the entries a plugin owns, those that restore whole.
    pub fn peekModuleTokens(self: *const HotPrefixCache, binding: ModuleBinding, prompt_ids: []const u32, has_tools: bool, quant_config: kv_quant.KVQuantConfig) usize {
        if (!self.ram_enabled or self.max_entries == 0) return 0;
        const m = self.findBestRestorableMatchWithModule(prompt_ids, has_tools, &.{}, quant_config, false, null, .{ .binding = binding, .media_rows = null, .cuts = false }) orelse return 0;
        return m.shared;
    }

    pub fn clearAwaited(self: *HotPrefixCache) void {
        for (self.entries.items) |*e| e.awaited = 0;
    }

    /// What a request in line will ask for (`Slot.cacheLookup`).
    pub const Lookup = struct {
        ids: []const u32,
        binding: ?ModuleBinding = null,
        has_tools: bool = false,
        media: []const MediaSpan = &.{},
        media_rows: ?Array = null,
        quant_config: kv_quant.KVQuantConfig = .dense,
        hybrid: bool = false,
    };

    /// The entries `l` would restore from: its best match and, behind a cut, which the plugin may refuse, the one that
    /// restores whole.
    fn waitingMatches(self: *const HotPrefixCache, l: Lookup) [2]?Match {
        var request: ?ModuleRequest = if (l.binding) |b| .{ .binding = b, .media_rows = l.media_rows, .cuts = b.cuts() } else null;
        var found: [2]?Match = @splat(null);
        for (&found) |*m| {
            m.* = self.findBestRestorableMatchWithModule(l.ids, l.has_tools, l.media, l.quant_config, l.hybrid, null, request);
            if ((m.* orelse break).cut == 0) break;
            request.?.cuts = false;
        }
        return found;
    }

    /// Marks what the text prompt at `place` in line restores from, if it goes on from most of it (`arcReuse`): a chat
    /// template's first tokens match every entry. An eviction takes marked entries last. A plugin state
    /// already on SSD is not marked: it comes back from there, and another one's write would be cancelled to keep it.
    pub fn awaitEntry(self: *HotPrefixCache, l: Lookup, place: u32) void {
        for (self.waitingMatches(l)) |match| if (match) |m| {
            const e = &self.entries.items[m.idx];
            if (e.awaited == 0 and arcReuse(m.shared, e.tokens.len) and !self.onDisk(e)) e.awaited = place;
        };
    }

    fn onDisk(self: *const HotPrefixCache, e: *const Entry) bool {
        const id = (e.module orelse return false).disk_id orelse return false;
        const d = if (self.disk) |*dd| dd else return false;
        return (d.moduleState(id) orelse return false) == .committed;
    }

    pub const KvExportMatch = struct { entry: *const Entry, n: usize, checkpoints: []const SSMCheckpoint };

    /// The text entry restoring the most of `prompt_ids`, cut to that length: what a peer export of a model whose
    /// engine owns its KV sends (`peer_kv`). A hybrid's length is its checkpoint's, the state that restores there,
    /// sent with up to `keep - 1` checkpoints before it.
    pub fn kvExportMatch(self: *const HotPrefixCache, prompt_ids: []const u32, has_tools: bool, quant_config: kv_quant.KVQuantConfig, hybrid: bool, keep: usize) ?KvExportMatch {
        const m = self.findBestRestorableMatch(prompt_ids, has_tools, &.{}, quant_config, hybrid, null) orelse return null;
        const e = &self.entries.items[m.idx];
        var n = m.shared;
        var cps: []const SSMCheckpoint = &.{};
        if (hybrid) {
            const all = e.ssm_checkpoints orelse return null;
            const cp = highestCheckpointAtOrBelow(all, m.shared) orelse return null;
            const top = (@intFromPtr(cp) - @intFromPtr(all.ptr)) / @sizeOf(SSMCheckpoint) + 1;
            cps = all[top -| keep..top];
            n = cp.pos;
        }
        // A restore only a ring tail serves stays here: the tail does not transfer.
        if (n == 0 or !ringRestores(&e.snapshot, n, prompt_ids.len)) return null;
        return .{ .entry = e, .n = n, .checkpoints = cps };
    }

    /// What a session export of an engine-owned cache sends: the session's newest text entry (RAM only), whole, with
    /// its two newest checkpoints: the next turn restores at the decode end, or where it re-renders the reply.
    pub fn kvSessionMatch(self: *const HotPrefixCache, session: u64, quant_config: kv_quant.KVQuantConfig, hybrid: bool) ?KvExportMatch {
        var newest: ?*const Entry = null;
        for (self.entries.items) |*e| {
            if (e.session == session and (newest == null or e.id > newest.?.id)) newest = e;
        }
        const e = newest orelse return null;
        return self.kvExportMatch(e.tokens, e.has_tools, quant_config, hybrid, 2);
    }

    /// Tags the text entry holding exactly `tokens` with `session`, after its commit.
    pub fn tagSession(self: *HotPrefixCache, tokens: []const u32, session: u64) void {
        if (session == 0) return;
        for (self.entries.items) |*e| {
            if (e.module == null and std.mem.eql(u32, e.tokens, tokens)) e.session = session;
        }
    }

    /// A sliding ring restores only where it still holds the window behind the match; a full
    /// match restores one token short.
    fn ringRestores(snap: *const KVCacheSnapshot, matched: usize, prompt_len: usize) bool {
        return matched - @intFromBool(matched == prompt_len and matched > 0) >= snap.ringFloor();
    }

    /// Whether a `ringTail` holds the window behind `pos`, keeping the row a full match re-forwards (`prompt_len`);
    /// checkpoint retention passes null, having no prompt to replay.
    fn tailRestores(tail: *const KVCacheSnapshot, pos: usize, prompt_len: ?usize) bool {
        return pos > 0 and pos <= tail.step and ringRestores(tail, pos, prompt_len orelse 0);
    }

    fn findBestMatch(self: *const HotPrefixCache, prompt_ids: []const u32, has_tools: bool, media: []const MediaSpan, quant_config: kv_quant.KVQuantConfig) ?struct { idx: usize, shared: usize } {
        const match = self.findBestRestorableMatch(prompt_ids, has_tools, media, quant_config, false, null) orelse return null;
        return .{ .idx = match.idx, .shared = match.shared };
    }

    /// `respell` the prompt against the RAM entry it follows furthest, when it leaves that entry inside it.
    pub fn respellPrompt(self: *const HotPrefixCache, allocator: std.mem.Allocator, prompt_ids: []const u32, media: []const MediaSpan, mrope: ?[]const i32, has_tools: bool, quant_config: kv_quant.KVQuantConfig, spelling: anytype) !?Respelled {
        var best: ?*const Entry = null;
        var best_shared: usize = 0;
        for (self.entries.items) |*e| {
            if (e.checked_out_by != null or e.module != null or e.has_tools != has_tools) continue;
            if (!std.meta.eql(e.quant_config, quant_config)) continue;
            const shared = std.mem.indexOfDiff(u32, e.tokens, prompt_ids) orelse return null;
            if (mediaSharedBound(e.media, media) < shared) continue;
            if (shared > best_shared) {
                best = e;
                best_shared = shared;
            }
        }
        return respell(allocator, (best orelse return null).tokens, prompt_ids, media, mrope, spelling);
    }

    /// Try to restore a matching entry into `target_cache`. On success, returns
    /// the matched prefix length. On miss, fully resets `target_cache` and
    /// returns 0. Caller should prefill the trailing tokens after this.
    ///
    /// The `target_*` parameters generalize the legacy single-slot path
    /// (`xfm.cache`, `xfm.moe_seq_offset`, `xfm.ssm_entries`) so Phase 2
    /// per-slot caches can reuse the same restore machinery.
    pub fn lookupAndRestore(
        self: *HotPrefixCache,
        target_cache: *KVCache,
        target_moe_seq_offset: *usize,
        target_ssm_entries: ?[]SSMCacheEntry,
        s: mlx.mlx_stream,
        prompt_ids: []const u32,
        has_tools: bool,
        media: []const MediaSpan,
        dflash_target: ?DflashTarget,
        mtp_target: ?DflashTarget,
    ) !LookupResult {
        return self.lookupAndRestoreWithMedia(
            target_cache,
            target_moe_seq_offset,
            target_ssm_entries,
            s,
            prompt_ids,
            has_tools,
            media,
            dflash_target,
            mtp_target,
            null,
            false,
        );
    }

    /// The checkout-capable entry point: `slot_id` names the slot that will own the restored buffers.
    pub fn lookupAndRestoreForSlot(
        self: *HotPrefixCache,
        target_cache: *KVCache,
        target_moe_seq_offset: *usize,
        target_ssm_entries: ?[]SSMCacheEntry,
        s: mlx.mlx_stream,
        prompt_ids: []const u32,
        has_tools: bool,
        media: []const MediaSpan,
        dflash_target: ?DflashTarget,
        mtp_target: ?DflashTarget,
        slot_id: usize,
    ) !LookupResult {
        return self.lookupAndRestoreWithMedia(
            target_cache,
            target_moe_seq_offset,
            target_ssm_entries,
            s,
            prompt_ids,
            has_tools,
            media,
            dflash_target,
            mtp_target,
            slot_id,
            false,
        );
    }

    pub fn lookupAndRestoreWithMedia(
        self: *HotPrefixCache,
        target_cache: *KVCache,
        target_moe_seq_offset: *usize,
        target_ssm_entries: ?[]SSMCacheEntry,
        s: mlx.mlx_stream,
        prompt_ids: []const u32,
        has_tools: bool,
        media: []const MediaSpan,
        dflash_target: ?DflashTarget,
        mtp_target: ?DflashTarget,
        /// Restore by move: non-null opts this request into the checkout (the caller promises
        /// `releaseCheckout` on every path that ends the slot).
        slot_id: ?usize,
        skip: bool,
    ) !LookupResult {
        self.last_restored_used = null;
        self.last_restored_disk_id = null;
        if (skip) {
            try target_cache.truncate(0, s);
            if (target_ssm_entries) |entries| resetSsmEntries(entries);
            target_moe_seq_offset.* = 0;
            return .{ .matched = 0, .full_match = false };
        }
        var probe: MatchProbe = .{};
        const match = self.findBestRestorableMatch(
            prompt_ids,
            has_tools,
            media,
            target_cache.config,
            target_ssm_entries != null,
            &probe,
        );

        // ── SSD tier: consult when it can beat the RAM match meaningfully
        // (fresh boot, post-eviction). Phase 3 handles hybrid targets too —
        // the tier persists per-position SSM checkpoints beside the KV chunks
        // and restores both.
        if (self.disk) |*d| disk: {
            // v9: the tier's records are (tokens, spans). The clamp moved
            // per-entry — `bestMatch` bounds each candidate at
            // `mediaSharedBound(entry.media, media)`: a request whose spans
            // agree reads its media rows back, one that diverges stops below
            // the first item whose start or pixel key differs, and a text turn
            // clamps at every media entry's first item exactly like the old
            // tier-wide `disk_limit` did. A row AT a placeholder is restored
            // only under an agreeing span list — the same pixels, so the
            // restored row IS what the vision splice would have produced.
            const dm = d.bestMatch(prompt_ids, has_tools, target_cache.config, media) orelse {
                // Silent no-entry misses are why a 40 GB disk tier looked
                // dead in a live post-mortem: nothing in the
                // log ever said the tier was consulted and found nothing.
                if (d.entryCount() > 0)
                    log.debug("  [disk-cache] lookup miss: {d} entries on disk, none share a token prefix under this (tools, quant) key\n", .{d.entryCount()});
                break :disk;
            };
            // `dm.usable` is already clamped to the entry's kv_len (see
            // DiskTier.bestMatch) and to the per-entry media bound.
            const usable: u32 = dm.usable;

            if (target_ssm_entries) |ssm_entries| {
                // Hybrid: compare EFFECTIVE restorable positions — the largest
                // SSM checkpoint ≤ the match on each tier, not the raw prefix
                // length (KV alone is useless without matching SSM state).
                // The disk side ranks entries by that checkpoint too (#312's
                // RAM lesson: a longer raw match whose checkpoints sit past
                // the divergence restores nothing — and it must not shadow a
                // shorter entry with a higher restorable position).
                const ram_eff: usize = if (match) |m| blk: {
                    const e = &self.entries.items[m.idx];
                    const cps = e.ssm_checkpoints orelse break :blk 0;
                    const cp = highestCheckpointAtOrBelow(cps, m.shared) orelse break :blk 0;
                    break :blk cp.pos;
                } else 0;
                // A stored entry can carry a checkpoint at exactly this prompt's length; restoring it leaves nothing to forward.
                const hm = d.bestHybridMatch(prompt_ids, has_tools, target_cache.config, @as(u32, @intCast(prompt_ids.len -| 1)), media) orelse break :disk;
                const disk_cp = hm.cp;
                if (@as(usize, disk_cp) < ram_eff + kv_disk_cache.MIN_DISK_ADVANTAGE_TOKENS) break :disk;
                const sw = io_util.Stopwatch.init(d.io);
                const disk_floor: u32 = @intCast(ram_eff + kv_disk_cache.MIN_DISK_ADVANTAGE_TOKENS);
                const restored = d.restoreIntoHybridCovered(target_cache, ssm_entries, hm.idx, disk_cp, disk_floor, s) catch |err| {
                    log.warn("  [disk-cache] hybrid restore failed: {s} — falling back to RAM/cold path\n", .{@errorName(err)});
                    // An unreadable file fails the same way on every later lookup; a coverage miss
                    // (no checkpoint, QSA gap) can still serve a shorter prefix, so it stays.
                    if (err == error.MlxError) _ = d.poisonId(d.entries.items[hm.idx].id, @errorName(err));
                    // A failed restore can leave the cache AND ssm entries
                    // half-rebuilt; reset both before the fall-through.
                    target_cache.truncate(0, s) catch {};
                    resetSsmEntries(ssm_entries);
                    break :disk;
                };
                if (self.qsa_history_required and !(entriesHaveQsaHistory(ssm_entries) and qsaRestoreSatisfiesForward(ssm_entries, restored))) {
                    log.warn("  [disk-cache] hybrid restore carries no QSA history — falling back to RAM/cold path\n", .{});
                    target_cache.truncate(0, s) catch {};
                    resetSsmEntries(ssm_entries);
                    break :disk;
                }
                // A checkpoint is always ≤ prompt_len−1, so a hybrid restore
                // never takes the full-match branch (same as the RAM path).
                target_moe_seq_offset.* = restored;
                self.last_restored_disk_id = d.entries.items[hm.idx].id;
                const ms = sw.read() / std.time.ns_per_ms;
                // The donor identity and the raw match values ride along:
                // without them a shallow restore is unattributable.
                log.info("  [disk-cache] restored {d}/{d} tokens from SSD in {d}ms (entry e{d} ssm@{d}, prefix match {d}, media match {d})\n", .{ restored, prompt_ids.len, ms, d.entries.items[hm.idx].id, disk_cp, hm.usable, dm.usable });
                const disk_mtp = diskRestoreSpec(d, hm.idx, mtp_target, restored, s, .mtp);
                return .{
                    .matched = restored,
                    .full_match = false,
                    // The spec sidecar of the entry the TRUNK came from: `dm` ranks by raw
                    // length, `hm` by restorable checkpoint, so they routinely differ.
                    .dflash_base = diskRestoreSpec(d, hm.idx, dflash_target, restored, s, .dflash),
                    .mtp_base = disk_mtp,
                    .slot_owned = true,
                };
            }

            const ram_len: usize = if (match) |m| m.shared else 0;
            if (usable <= ram_len) break :disk;
            if (usable - ram_len < kv_disk_cache.MIN_DISK_ADVANTAGE_TOKENS) break :disk;
            // `usable` is `dm.usable` clamped to the entry's kv_len (see
            // DiskTier.bestMatch) and to the request's media boundary, so it
            // IS the restorable length — restore
            // only the chunks covering it. Loading the whole entry
            // (restoreInto) would read a long stored prefix in full to serve a
            // short shared prefix, making a diverged-prefix "hit" slower than a
            // cold miss.
            const effective: usize = usable;
            const full_match = effective == prompt_ids.len;
            const final_len: usize = if (full_match and effective > 1) effective - 1 else effective;
            const sw = io_util.Stopwatch.init(d.io);
            d.restorePrefixInto(target_cache, dm.idx, @intCast(final_len), s) catch |err| {
                log.warn("  [disk-cache] restore failed: {s} — falling back to RAM/cold path\n", .{@errorName(err)});
                if (err == error.MlxError) _ = d.poisonId(d.entries.items[dm.idx].id, @errorName(err));
                // A failed restore can leave a half-rebuilt cache; reset it.
                target_cache.truncate(0, s) catch {};
                break :disk;
            };
            target_moe_seq_offset.* = final_len;
            const ms = sw.read() / std.time.ns_per_ms;
            log.info("  [disk-cache] restored {d}/{d} tokens from SSD ({d} chunks) in {d}ms (entry e{d}, match {d})\n", .{ final_len, prompt_ids.len, d.chunks_loaded_last, ms, d.entries.items[dm.idx].id, dm.usable });
            const disk_mtp = diskRestoreSpec(d, dm.idx, mtp_target, final_len, s, .mtp);
            return .{
                .matched = final_len,
                .full_match = full_match,
                .dflash_base = diskRestoreSpec(d, dm.idx, dflash_target, final_len, s, .dflash),
                .mtp_base = disk_mtp,
                .slot_owned = true,
            };
        }

        if (match == null) {
            try target_cache.truncate(0, s);
            if (target_ssm_entries) |entries| resetSsmEntries(entries);
            target_moe_seq_offset.* = 0;
            // The filter dropped every candidate. This arm used to be silent,
            // so a 393k-token prompt that the cache almost had cold-prefilled
            // for 560 s with no `[hot-cache]` line at all. Same phrasing as
            // the one-entry miss below — one string to grep for.
            switch (missKind(probe.candidates, probe.best_raw)) {
                .cold => {},
                .no_checkpoint => log.info(
                    "  [hot-cache] hybrid miss (no checkpoint ≤ {d} of {d} in {d} entries); cold prefill\n",
                    .{ probe.best_raw, prompt_ids.len, probe.candidates },
                ),
            }
            return .{ .matched = 0, .full_match = false };
        }
        const m = match.?;
        const e = &self.entries.items[m.idx];
        // Decline a restore that is a lien (`restoreWouldPinEntry`), before the bump and before
        // `last_restored_used`; weighed on the DELIVERABLE share (a hybrid is clamped to its
        // highest checkpoint at or below the match). SSD-first only.
        const deliverable = deliverableShare(e.ssm_checkpoints, target_ssm_entries != null, m.shared);
        if (self.ssd_first and restoreWouldPinEntry(e.kv_bytes, self.restore_pin_min_bytes, e.tokens.len, deliverable)) {
            try target_cache.truncate(0, s);
            if (target_ssm_entries) |entries| resetSsmEntries(entries);
            target_moe_seq_offset.* = 0;
            log.info("  [hot-cache] declined a {d}-token restore ({d} deliverable) from a {d}-token entry ({d} MB): the share is a lien on the whole entry; cold prefill\n", .{
                m.shared,
                deliverable,
                e.tokens.len,
                e.kv_bytes / (1024 * 1024),
            });
            return .{ .matched = 0, .full_match = false };
        }
        // A full reuse re-forwards the last token; a one-token prompt has nothing before it.
        if (prompt_ids.len == 1) {
            try target_cache.truncate(0, s);
            if (target_ssm_entries) |entries| resetSsmEntries(entries);
            target_moe_seq_offset.* = 0;
            return .{ .matched = 0, .full_match = false };
        }
        const would_full = m.shared == prompt_ids.len and m.shared > 1;
        const restore_cap: usize = blk: {
            if (target_ssm_entries == null or !would_full) break :blk m.shared;
            const cps = e.ssm_checkpoints orelse break :blk m.shared;
            const cp = highestCoveringCheckpoint(cps, m.shared) orelse break :blk m.shared;
            if (cp.pos == m.shared) break :blk m.shared - 1;
            break :blk m.shared;
        };
        if (e.ssm_checkpoints) |cps| {
            if (highestCoveringCheckpoint(cps, restore_cap) == null and highestCheckpointAtOrBelow(cps, restore_cap) != null) {
                return error.QsaHistoryGap;
            }
        }
        const used_before_restore = e.last_used;
        const part_before_restore = e.part_used;
        self.noteRestore(e, deliverable);
        // Identity of the entry this request runs on: evicting it frees nothing (shared buffers).
        self.last_restored_used = e.last_used;
        self.last_restored_shared = m.shared;

        // The sole caller reads an error as "no match" and cold-prefills the whole prompt, so a
        // failed restore must hand back an EMPTY cache, never a half-bound one.
        errdefer {
            target_cache.truncate(0, s) catch {};
            if (target_ssm_entries) |entries| resetSsmEntries(entries);
            target_moe_seq_offset.* = 0;
            self.last_restored_used = null;
        }
        try target_cache.restore(&e.snapshot);

        // Hybrid path: if the entry carries SSM checkpoints, restore the SSM
        // state at the largest stride-aligned position ≤ m.shared and clamp
        // the effective matched length to that position. KV is positionally
        // trimmable; SSM is only restorable at the snapshotted positions.
        // The two MUST stay in sync, so we rewind KV further too.
        var dump = restore_dump.RestoreDumpMeta{ .kind = "restore", .pos = 0 };
        var effective_matched: usize = restore_cap;
        if (target_ssm_entries) |entries| {
            if (e.ssm_checkpoints) |cps| {
                if (highestCoveringCheckpoint(cps, restore_cap)) |cp| {
                    try restoreSsmCheckpoint(entries, cp);
                    effective_matched = cp.pos;
                    const bank = qsaHistorySource(cps, cp);
                    if (bank) |src| {
                        try applyQsaHistoryAt(entries, src, cp.pos, s, false);
                    }
                    const ring_rows: c_int = blk: {
                        for (entries) |*ent| {
                            if (ent.aux_state.ctx == null) continue;
                            const sh = mlx.getShape(ent.aux_state);
                            if (sh.len >= 2) break :blk sh[1];
                        }
                        break :blk 0;
                    };
                    dump.cp = cp.pos;
                    dump.bank_from = if (bank) |b| b.pos else cp.pos;
                    dump.source = if (bank == null) "own" else "donor";
                    dump.entry_idx = m.idx + 1;
                    dump.entry_count = self.entries.items.len;
                    log.debug("  [hot-cache] restore pos={d} cp={d} bank_from=cp@{d} ring_rows={d} source={s}\n", .{
                        effective_matched,
                        dump.cp,
                        dump.bank_from,
                        ring_rows,
                        dump.source,
                    });
                    if (self.qsa_history_required and !(entriesHaveQsaHistory(entries) and qsaRestoreSatisfiesForward(entries, effective_matched))) {
                        resetSsmEntries(entries);
                        effective_matched = 0;
                    }
                } else {
                    // No checkpoint at or before this prefix length — reset
                    // SSM and treat the match as zero-effective (we have to
                    // cold-prefill anyway because SSM state would be wrong).
                    resetSsmEntries(entries);
                    effective_matched = 0;
                }
            } else {
                // Hybrid model without checkpoints (e.g., committed pre-Phase-1).
                // Reset and treat as cold prefill — we can't safely reuse.
                resetSsmEntries(entries);
                effective_matched = 0;
            }
        }
        // Rings past the match restore through the rows the entry kept at its prompt's end.
        var ring_from_tail = false;
        if (effective_matched > 0 and !ringRestores(&e.snapshot, effective_matched, prompt_ids.len)) if (e.ring_tail) |*t| {
            if (target_ssm_entries == null) effective_matched = @min(effective_matched, t.step);
            if (tailRestores(t, effective_matched, prompt_ids.len)) {
                try target_cache.restoreRingTail(t);
                ring_from_tail = true;
            }
        };
        if (effective_matched > 0 and !ring_from_tail and !ringRestores(&e.snapshot, effective_matched, prompt_ids.len)) {
            log.info("  [hot-cache] sliding ring holds rows from {d}; match {d} falls behind them\n", .{ e.snapshot.ringFloor(), effective_matched });
            effective_matched = 0;
        }
        target_moe_seq_offset.* = effective_matched;

        // Miss path (hybrid without a usable checkpoint, the QSA-history decline and a
        // sliding ring past the match): also reset KV.
        if (effective_matched == 0) {
            try target_cache.truncate(0, s);
            // A 0-token outcome is not a restore: the marker was set above the restore (the hybrid
            // clamp needs the entry live) and would otherwise shield a fully reclaimable entry from
            // the admission pass. The LRU hand-back takes the same `ssd_first` gate as the lien decline.
            self.last_restored_used = null;
            if (self.ssd_first) {
                e.last_used = used_before_restore;
                e.part_used = part_before_restore;
            }
            log.info("  [hot-cache] hybrid miss (no checkpoint ≤ {d} of {d}); cold prefill\n", .{ m.shared, prompt_ids.len });
            return .{ .matched = 0, .full_match = false };
        }

        const full_match = effective_matched == prompt_ids.len;
        const final_len: usize = if (full_match and effective_matched > 1) effective_matched - 1 else effective_matched;

        // ALWAYS clamp the restored cache to the matched length. The old guard
        // (`final_len < e.tokens.len`) skipped this on a WHOLE-entry match — but a
        // snapshot can be committed with a KV buffer LONGER than its logical token
        // count: PLD/speculative decode leaves stale draft positions in the buffer
        // past the committed step, and `commit` snapshots them. Restoring that
        // (then skipping the truncate) left `cache.offset` AHEAD of the matched
        // length that generation tracks (`moe_seq_offset`) — a silent drift that
        // corrupts RoPE positions and CRASHES the Gemma sliding-window prefill mask
        // (`broadcast_shapes` mask-vs-KV mismatch; live on
        // gemma-4-26B-A4B at ~16K ctx). truncate is a no-op when the buffer is
        // already `final_len`, so unconditional clamping is safe and restores the
        // invariant cache.offset == matched. The stale KV tail has no matching
        // token id, so the match can never reach into it — discarding it is correct.
        try target_cache.truncate(final_len, s);
        // A hit on a shared system prompt does not identify a returning conversation.
        if (arcReuse(effective_matched, e.tokens.len)) {
            e.arc_list = .frequent;
            self.arcNoteServed(e, effective_matched);
        }

        const full_reuse = full_match and effective_matched > 1;
        const matched = if (full_reuse) effective_matched - 1 else effective_matched;
        if (full_reuse) {
            target_moe_seq_offset.* = matched;
            log.info("  [hot-cache] full reuse {d}/{d}, re-forwarding last token\n", .{ matched, prompt_ids.len });
        } else {
            log.info("  [hot-cache] reused {d}/{d} tokens (matched {d}; entry {d}/{d})\n", .{ effective_matched, prompt_ids.len, m.shared, m.idx + 1, self.entries.items.len });
        }
        var res: LookupResult = .{
            .matched = matched,
            .full_match = full_match,
            .dflash_base = restoreDflash(e, dflash_target, matched, s),
            .mtp_base = restoreMtp(e, mtp_target, matched, s),
            .entry_id = e.id,
        };
        if (!full_reuse) {
            res.checked_out = self.checkoutIfEligible(m.idx, m.shared, prompt_ids.len, slot_id);
        }
        dump.pos = res.matched;
        dump.mtp_base = res.mtp_base;
        dump.entry_idx = m.idx + 1;
        dump.entry_count = self.entries.items.len;
        _ = restore_dump.dumpRestoreIfEnabled(target_cache, target_ssm_entries, s, dump);
        return res;
    }

    /// Restore by move, the decision: only on a full-prefix hit (the commit's replace path lands
    /// on this same entry) with something to append. A partial hit keeps the refcount share.
    pub fn checkoutEligible(
        ssd_first: bool,
        move_enabled: bool,
        pending_disk: bool,
        entry_tokens: usize,
        shared: usize,
        prompt_len: usize,
        has_slot: bool,
    ) bool {
        if (!ssd_first or !move_enabled or !has_slot) return false;
        // The pending disk record shares the same buffers, so a checkout could not donate anyway.
        if (pending_disk) return false;
        if (entry_tokens == 0 or shared != entry_tokens) return false;
        return prompt_len > shared;
    }

    /// Take the checkout: mark the entry as this slot's; `donateCheckout` releases the handles
    /// at the last moment before the slot's first write. Returns whether it was taken (the
    /// admission bill's input).
    fn checkoutIfEligible(self: *HotPrefixCache, idx: usize, shared: usize, prompt_len: usize, slot_id: ?usize) bool {
        const e = &self.entries.items[idx];
        if (!checkoutEligible(
            self.ssd_first,
            restoreMoveEnabled(),
            self.pending_disk != null or self.finishing_disk != null,
            e.tokens.len,
            shared,
            prompt_len,
            slot_id != null,
        )) return false;
        e.checked_out_by = slot_id;
        log.info("  [hot-cache] checked out {d}-token entry to the slot (restore by move; the append donates in place)\n", .{e.tokens.len});
        return true;
    }

    /// Restore by move on demand: the admission pass found this slot's share does not fit (its first
    /// append would copy the whole prefix). Takes the checkout `checkoutIfEligible` takes up front in
    /// SSD-first mode, on the entry the slot just restored.
    pub fn checkoutRestored(self: *HotPrefixCache, slot_id: usize, prompt_len: usize) bool {
        const used = self.last_restored_used orelse return false;
        for (self.entries.items) |*e| {
            if (e.last_used != used) continue;
            // A module snapshot has no KV handles to donate.
            if (e.checked_out_by != null or e.module != null) return false;
            if (!checkoutEligible(true, restoreMoveEnabled(), self.pending_disk != null or self.finishing_disk != null, e.tokens.len, self.last_restored_shared, prompt_len, true)) return false;
            e.checked_out_by = slot_id;
            log.info("  [hot-cache] checked out {d}-token entry to the slot (the share does not fit; the append donates in place)\n", .{e.tokens.len});
            return true;
        }
        return false;
    }

    /// Restore by move, the transfer: give up the entry's own handles so the slot is the sole
    /// owner and its first `writeAtOffset` donates in place. Called right before
    /// `Generator.initWithOptions`, after the admission pass that can still refuse: releasing at
    /// restore time threw away a 364k session for a request that never ran. Idempotent.
    pub fn donateCheckout(self: *HotPrefixCache, slot_id: usize) void {
        for (self.entries.items) |*e| {
            if (e.checked_out_by != slot_id) continue;
            if (e.checkout_donated) continue;
            e.snapshot.releaseHandles();
            e.checkout_donated = true;
        }
    }

    /// End of a slot's life. Not donated: the entry never gave its handles up, hand it back
    /// unchanged. Donated: the bytes die with the slot, drop the record. Reaching here with a
    /// mark set means the slot ended without committing. Idempotent.
    pub fn releaseCheckout(self: *HotPrefixCache, slot_id: usize, reason: []const u8) void {
        var i: usize = self.entries.items.len;
        while (i > 0) {
            i -= 1;
            const e = &self.entries.items[i];
            if (e.checked_out_by != slot_id) continue;
            const tokens_len = e.tokens.len;
            if (!e.checkout_donated) {
                // Nothing was handed over; only the mark is undone (no LRU bump for a request that never ran).
                e.checked_out_by = null;
                if (e.disk_dirty) self.disk_dirty = true;
                log.info("  [hot-cache] checked-out entry returned intact: {s} ({d} tokens; the append never ran)\n", .{ reason, tokens_len });
                continue;
            }
            // Clear the mark before `evictAt`; the snapshot is already empty.
            e.checked_out_by = null;
            e.checkout_donated = false;
            self.evictAt(i, "checked-out entry dropped");
            log.info("  [hot-cache] checked-out entry dropped: {s} ({d} tokens; its KV died with the slot)\n", .{ reason, tokens_len });
        }
    }

    /// Takes snapshot ownership on every outcome, including allocation errors and declines.
    /// IDs/key must come from auxDescribe and describe the committing prompt's forwarded prefix.
    /// Media is clipped below that boundary. Oversized checkpoints are declined whole, never trimmed.
    pub fn commitModule(
        self: *HotPrefixCache,
        binding: ModuleBinding,
        snapshot: plugin_abi.Handle,
        ids: []const u32,
        prefix_key: u64,
        media: []const MediaSpan,
        has_tools: bool,
        quant_config: kv_quant.KVQuantConfig,
        cache_key: u64,
        session: u64,
    ) !ModuleCommitStatus {
        return self.commitModuleTail(binding, snapshot, ids, prefix_key, media, has_tools, quant_config, cache_key, session, 0, 0);
    }

    /// `commitModule` of the state where a request's decode stopped, `tail_from` prompt tokens then what it
    /// generated (`ModulePayload.tail_from`); 0 is a prompt boundary.
    pub fn commitModuleTail(
        self: *HotPrefixCache,
        binding: ModuleBinding,
        snapshot: plugin_abi.Handle,
        ids: []const u32,
        prefix_key: u64,
        media: []const MediaSpan,
        has_tools: bool,
        quant_config: kv_quant.KVQuantConfig,
        cache_key: u64,
        session: u64,
        tail_from: usize,
        boundary_seq: u64,
    ) !ModuleCommitStatus {
        var retained = false;
        defer if (!retained) plugin_driver.auxFree(binding.xfm, snapshot);
        if (!self.ram_enabled or self.max_entries == 0) return .declined;
        if (snapshot == null) return .declined;
        if (ids.len == 0) return .declined;
        var info: plugin_abi.AuxSnapshotInfo = .{};
        if (!plugin_driver.auxDescribe(binding.xfm, snapshot, &info).isOk()) return .declined;
        if (info.n != ids.len or info.prefix_key != prefix_key or !std.mem.eql(u32, info.ids.slice(), ids)) return .declined;
        var aux_bytes = plugin_driver.auxBytes(binding.xfm, snapshot);
        var mirror_id: u64 = 0;
        if (binding.peer) |p| {
            if (tail_from != 0 or media.len != 0 or binding.variant != 0 or self.disk != null or info.size < @sizeOf(plugin_abi.AuxSnapshotInfo)) return .declined;
            var key: u64 = 0;
            if (!plugin_driver.auxPrefixKey(binding.xfm, ids, null, &key).isOk() or key != prefix_key or mlx.errorPending()) return .declined;
            mirror_id = try tensor_prefix.store(p, binding.slot, ids.len, key, &aux_bytes) orelse {
                self.logModuleDecline(ids.len, aux_bytes, "a worker kept no copy; if it had no room, its log says so");
                return .declined;
            };
        }
        defer if (!retained and mirror_id != 0) tensor_prefix.drop(binding.peer.?, mirror_id);
        if (aux_bytes > std.math.maxInt(u64) - self.current_kv_bytes) return .declined;
        // A state over the budget is kept whole or lost: with an SSD tier to write it to, it is held past the budget
        // until the writer has it, so the next turn restores instead of prefilling the conversation cold.
        const over = self.max_kv_bytes > 0 and aux_bytes > self.max_kv_bytes;
        if (over and (tail_from > 0 or !self.moduleExportable(ids.len))) {
            self.logModuleDecline(ids.len, aux_bytes, if (self.squeezed_from > 0) "larger than the budget free memory allows" else "larger than the budget, raise --prefix-cache-mem");
            return .declined;
        }
        const eff_media = spansBelow(media, ids.len);
        const keys = try dupeEntryKeys(self.allocator, ids, eff_media);
        defer if (!retained) {
            self.allocator.free(keys[0]);
            self.allocator.free(keys[1]);
        };
        // Allocate before removing any donor; OOM leaves the resident history intact.
        try self.entries.ensureUnusedCapacity(self.allocator, 1);
        const boundary_key = boundary_mod.id(variantKey(prefix_key, binding.variant), ids, eff_media, has_tools, quant_config);
        var reused = false;
        var is_start = false;
        var resident_shared: usize = 0;
        for (self.entries.items) |*e| {
            const m = e.module orelse continue;
            const rung = moduleRungOf(e, binding, ids, eff_media, has_tools, quant_config);
            // The same checkpoint, saved again by a prompt that ends where several start, whatever workload it is of.
            is_start = is_start or (rung and m.shared and m.n == ids.len);
            if (e.cache_key != cache_key) continue;
            reused = reused or rung;
            if (m.prefix_key != variantKey(prefix_key, binding.variant) or !ModuleBinding.same(m.binding, binding)) continue;
            if (e.has_tools != has_tools or !std.meta.eql(e.quant_config, quant_config) or e.media.len != eff_media.len) continue;
            resident_shared = @max(resident_shared, std.mem.indexOfDiff(u32, e.tokens, ids) orelse @min(e.tokens.len, ids.len));
        }
        if (tail_from == 0 and eff_media.len == 0) {
            const served = self.arcTakeServed(cache_key, variantKey(prefix_key, binding.variant), has_tools, ids);
            if (served > 0) reused = true;
            resident_shared = @max(resident_shared, served);
        }
        const arc_incoming: ?ArcList = if (!over and tail_from == 0)
            self.arcReadmit(
                .{ .boundary = boundary_key, .workload = cache_key, .module = true },
                variantKey(prefix_key, binding.variant),
                ids,
                eff_media,
                has_tools,
                quant_config,
                resident_shared,
            )
        else
            null;
        self.supersedeModuleRungs(binding, ids, eff_media, has_tools, quant_config, session, tail_from, boundary_seq);
        self.dropSupersededTails(binding, ids, has_tools, quant_config, session, tail_from, boundary_seq);
        // A prompt whose request still answers counts as in use, whichever kind of entry needs the room.
        for (self.entries.items) |*e| if (e.module) |m| if (m.answering) self.touch(e);
        const own = if (tail_from > 0) self.ownBoundary(binding, ids, eff_media, has_tools, quant_config, tail_from) else null;
        const room = if (tail_from > 0) self.makeTailRoom(aux_bytes, cache_key, own) else blk: {
            self.incoming_tip = .{ .binding = binding, .ids = ids, .media = eff_media, .has_tools = has_tools, .quant_config = quant_config };
            defer self.incoming_tip = null;
            // An over-budget state takes the whole budget: everything else goes first, so only it overshoots.
            break :blk self.makeModuleRoom(if (over) self.max_kv_bytes else aux_bytes, cache_key, arc_incoming);
        };
        if (!room) {
            self.logModuleDecline(ids.len, aux_bytes, "no entry could be evicted for it");
            return .declined;
        }
        // Replacement gets a new ID so an earlier selection cannot consume a different checkpoint.
        self.entries.appendAssumeCapacity(.{
            .tokens = keys[0],
            .media = keys[1],
            .has_tools = has_tools,
            .quant_config = quant_config,
            .cache_key = cache_key,
            .boundary = boundary_key,
            .arc_list = if (reused or arc_incoming != null) .frequent else .recent,
            .saved_by = self.saver,
            .id = self.bumpCounter(),
            .last_used = self.bumpCounter(),
            .touched_ms = crt.monotonicMs(),
            .snapshot = .{ .entries = &.{}, .step = 0, .allocator = self.allocator, .config = quant_config },
            .module = .{ .binding = binding, .snapshot = snapshot, .n = ids.len, .prefix_key = variantKey(prefix_key, binding.variant), .aux_bytes = aux_bytes, .mirror_id = mirror_id, .tail_from = tail_from, .session = if (tail_from > 0) session else 0, .boundary_seq = if (tail_from > 0) boundary_seq else 0, .shared = is_start },
            .kv_bytes = aux_bytes,
        });
        retained = true;
        self.current_kv_bytes += aux_bytes;
        const last = self.entries.items.len - 1;
        if (tail_from == 0) self.registerModuleEntry(&self.entries.items[last]);
        if (over) {
            // Held for the writer only: a state the tier did not take would overshoot for good.
            if (!self.entries.items[last].disk_dirty) {
                self.evictAt(last, "over the byte budget and the SSD tier did not take it");
                return .declined;
            }
            self.entries.items[last].over_budget = true;
            log.info("  [hot-cache] module snapshot ({d} tokens, {d:.2} MB) is over the {d:.2} MB budget: held until the SSD tier has it\n", .{
                ids.len,
                @as(f64, @floatFromInt(aux_bytes)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(self.max_kv_bytes)) / (1024.0 * 1024.0),
            });
        }
        const entry = &self.entries.items[last];
        const seq = if (tail_from == 0) self.publishSessionBoundary(session, entry) else 0;
        self.logResident();
        return .{ .ok = .{ .n = ids.len, .entry_id = entry.id, .seq = seq, .disk_id = entry.module.?.disk_id } };
    }

    /// Whether the SSD tier writes a module state of `tokens` tokens.
    fn moduleExportable(self: *const HotPrefixCache, tokens: usize) bool {
        const d = if (self.disk) |*dd| dd else return false;
        return d.module_context != null and tokens >= kv_disk_cache.MIN_PERSIST_TOKENS;
    }

    /// An entry held past the byte budget leaves RAM once its export is on the SSD tier, which serves it from then on.
    fn dropWrittenOverBudget(self: *HotPrefixCache, d: *const kv_disk_cache.DiskTier) void {
        var i: usize = 0;
        while (i < self.entries.items.len) {
            const e = &self.entries.items[i];
            const id = if (e.over_budget and e.checked_out_by == null) (if (e.module) |m| m.disk_id else null) else null;
            if (id != null and d.moduleState(id.?) == .committed) {
                self.evictAt(i, "over the byte budget, now on the SSD tier");
            } else i += 1;
        }
    }

    /// A module snapshot is kept whole or not at all, so the next turn of its conversation prefills cold.
    fn logModuleDecline(self: *const HotPrefixCache, tokens: usize, bytes: u64, why: []const u8) void {
        log.info("  [hot-cache] skipped module snapshot ({d} tokens, {d:.2} MB; {d:.2} MB budget): {s}\n", .{
            tokens,
            @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(self.max_kv_bytes)) / (1024.0 * 1024.0),
            why,
        });
    }

    pub const MODULE_QUIET_MS: i64 = 60_000;

    /// Superseded rungs a conversation keeps below its tip. A plugin snapshot restores whole only at its
    /// exact length, so each rung is one more fork point that hits without a cut.
    pub const MODULE_RUNGS_KEPT: usize = 3;

    /// Whether resident module entry `e` lies on the conversation `ids` extends.
    fn moduleRungOf(e: *const Entry, binding: ModuleBinding, ids: []const u32, media: []const MediaSpan, has_tools: bool, quant_config: kv_quant.KVQuantConfig) bool {
        const m = e.module orelse return false;
        return tokensCoveredBy(m.binding, e.tokens, e.media, e.has_tools, e.quant_config, binding, ids, media, has_tools, quant_config);
    }

    /// Whether entry `i` is a rung: a longer resident prompt boundary of its conversation extends it, or the tip
    /// a commit is making room for does (`incoming_tip`). A decode-end entry makes no rung.
    /// Computed from what is resident, never stored, so a tip that leaves by any path (thinning, a
    /// failed restore, the stale or idle passes) turns its rungs back into ordinary entries.
    fn isModuleRung(self: *const HotPrefixCache, i: usize) bool {
        const e = &self.entries.items[i];
        if (e.module == null or isSharedStart(e)) return false;
        if (self.incoming_tip) |t| {
            if (t.ids.len > e.tokens.len and moduleRungOf(e, t.binding, t.ids, t.media, t.has_tools, t.quant_config)) return true;
        }
        for (self.entries.items, 0..) |*o, j| {
            if (j == i or o.tokens.len <= e.tokens.len) continue;
            const m = o.module orelse continue;
            if (m.tail_from == 0 and moduleRungOf(e, m.binding, o.tokens, o.media, o.has_tools, o.quant_config)) return true;
        }
        return false;
    }

    /// A decode-end entry is its request's prompt and what that request generated. Once a commit of its conversation
    /// reaches past that prompt, the tail is inside the new entry or its template rendered it differently: either
    /// way the entry restores nothing the new one does not.
    fn dropSupersededTails(
        self: *HotPrefixCache,
        binding: ModuleBinding,
        ids: []const u32,
        has_tools: bool,
        quant_config: kv_quant.KVQuantConfig,
        session: u64,
        tail_from: usize,
        boundary_seq: u64,
    ) void {
        var i: usize = self.entries.items.len;
        while (i > 0) {
            i -= 1;
            const e = &self.entries.items[i];
            const m = e.module orelse continue;
            if (m.tail_from == 0 or m.tail_from >= ids.len or e.checked_out_by != null) continue;
            if (m.session != session) continue;
            if (tail_from > 0 and boundary_seq < m.boundary_seq) continue;
            if (!ModuleBinding.same(m.binding, binding) or e.has_tools != has_tools or !std.meta.eql(e.quant_config, quant_config)) continue;
            if (std.mem.eql(u32, e.tokens[0..m.tail_from], ids[0..m.tail_from])) self.evictAt(i, "decode-end checkpoint superseded");
        }
    }

    /// The commit of `ids` makes every shorter entry of its conversation a rung. An entry of the
    /// same length is the same checkpoint and is replaced. Past `MODULE_RUNGS_KEPT` rungs the
    /// ladder is thinned by `ladderVictim`. A rung another session's tip names is no rung of this commit's: it is
    /// neither cancelled nor thinned, since that session may still export it.
    fn supersedeModuleRungs(self: *HotPrefixCache, binding: ModuleBinding, ids: []const u32, media: []const MediaSpan, has_tools: bool, quant_config: kv_quant.KVQuantConfig, session: u64, tail_from: usize, boundary_seq: u64) void {
        const owed = tail_from == 0;
        // Only a conversation's latest state is owed to the SSD: what this commit extends or replaces is not written.
        if (owed) for (self.entries.items) |*e| {
            const m = e.module orelse continue;
            if (!moduleRungOf(e, binding, ids, media, has_tools, quant_config) or !self.moduleExportOwed(m)) continue;
            if (e.tokens.len < ids.len and self.heldByOtherSession(e, session)) continue;
            self.cancelModule(m, .superseded);
            e.disk_dirty = false;
        };
        var i: usize = self.entries.items.len;
        while (i > 0) {
            i -= 1;
            const e = &self.entries.items[i];
            if (e.tokens.len != ids.len) continue;
            const m = e.module orelse continue;
            if (m.tail_from > 0 and (m.session != session or (tail_from > 0 and boundary_seq < m.boundary_seq))) continue;
            if (moduleRungOf(e, binding, ids, media, has_tools, quant_config)) self.evictAt(i, "module checkpoint replaced");
        }
        // A decode-end entry leaves the ladder as its prompt boundary's commit thinned it.
        if (!owed) return;
        while (true) {
            var lens: [MODULE_RUNGS_KEPT + 2]usize = undefined;
            var idxs: [MODULE_RUNGS_KEPT + 2]usize = undefined;
            var awaited: [MODULE_RUNGS_KEPT + 2]bool = undefined;
            var n: usize = 0;
            for (self.entries.items, 0..) |*e, j| {
                const m = e.module orelse continue;
                if (m.tail_from > 0 or m.shared or e.checked_out_by != null or self.heldByOtherSession(e, session)) continue;
                if (!moduleRungOf(e, binding, ids, media, has_tools, quant_config)) continue;
                if (n == lens.len) break;
                lens[n] = e.tokens.len;
                idxs[n] = j;
                awaited[n] = e.awaited > 0;
                n += 1;
            }
            if (n <= MODULE_RUNGS_KEPT) return;
            const victim = ladderVictim(lens[0..n], awaited[0..n]) orelse ladderVictim(lens[0..n], &.{}) orelse return;
            self.evictAt(idxs[victim], "module ladder thinned");
        }
    }

    /// Which rung to drop from a ladder over capacity, by index into `lens` (any order). The
    /// lowest rung (the shared system prompt) and the newest (the previous tip, where recaps and
    /// regenerates fork) stay; of the rest, the one closest to the rung below it goes, so the
    /// survivors spread out. A rung set in `awaited` (empty = none) stays too.
    pub fn ladderVictim(lens: []const usize, awaited: []const bool) ?usize {
        if (lens.len < 3) return null;
        var lo: usize = 0;
        var hi: usize = 0;
        for (lens, 0..) |l, k| {
            if (l < lens[lo]) lo = k;
            if (l > lens[hi]) hi = k;
        }
        var best: ?usize = null;
        var best_gap: usize = std.math.maxInt(usize);
        for (lens, 0..) |l, k| {
            if (k == lo or k == hi or (awaited.len > 0 and awaited[k])) continue;
            var below: usize = 0;
            for (lens) |o| if (o < l and o > below) {
                below = o;
            };
            if (l - below < best_gap) {
                best_gap = l - below;
                best = k;
            }
        }
        return best;
    }

    /// While the request that read a prompt answers, its state shares the entry's buffers: no restore takes the entry
    /// over, and it counts as in use when room is made. The end of the answer leaves it fresh.
    pub fn holdModuleBoundary(self: *HotPrefixCache, b: ModuleBoundary, answering: bool) void {
        for (self.entries.items) |*e| if (e.id == b.entry_id) if (e.module) |*m| {
            m.answering = answering;
            self.touch(e);
        };
    }

    fn touch(self: *HotPrefixCache, e: *Entry) void {
        e.last_used = self.bumpCounter();
        e.touched_ms = crt.monotonicMs();
    }

    /// A chat template's first tokens match every entry: only a restore of most of one renews its age.
    fn noteRestore(self: *HotPrefixCache, e: *Entry, n: usize) void {
        if (arcReuse(n, e.tokens.len)) return self.touch(e);
        e.part_used = self.bumpCounter();
        e.part_ms = crt.monotonicMs();
    }

    fn makeModuleRoom(self: *HotPrefixCache, bytes: u64, cache_key: u64, arc_incoming: ?ArcList) bool {
        while (self.entries.items.len >= self.max_entries) {
            if (!self.evictOneForCapacity("count cap", cache_key, null, arc_incoming)) return false;
        }
        if (self.max_kv_bytes == 0) return true;
        return self.evictModuleBytesToFit(self.max_kv_bytes - bytes, "byte budget", cache_key, arc_incoming);
    }

    /// A decode-end entry makes room by age too, but never from `own`, the prompt boundary it goes on from, from an
    /// awaited entry, nor from a state still owed to the SSD: it is not written there itself.
    fn makeTailRoom(self: *HotPrefixCache, bytes: u64, cache_key: u64, own: ?u64) bool {
        // What stays whatever is evicted. Without room beside it, nothing is evicted for a commit that is declined anyway.
        var stays: u64 = self.residentBytes() - self.current_kv_bytes;
        var count: usize = 0;
        for (self.entries.items) |*e| if (e.last_used == own or e.checked_out_by != null or e.awaited > 0 or self.entryExportOwed(e)) {
            stays +|= e.kv_bytes;
            count += 1;
        };
        if (count >= self.max_entries or (self.max_kv_bytes > 0 and stays +| bytes > self.max_kv_bytes)) return false;
        while (self.entries.items.len >= self.max_entries or (self.max_kv_bytes > 0 and self.residentBytes() > self.max_kv_bytes - bytes)) {
            const i = self.lruIndexWithFilter(own, cache_key, true, true, null) orelse return false;
            self.evictCapacityAt(i, "for a decode-end checkpoint", null);
        }
        return true;
    }

    /// `last_used` of the prompt boundary a decode-end entry of `ids` goes on from, `tail_from` the prompt's length.
    fn ownBoundary(self: *const HotPrefixCache, binding: ModuleBinding, ids: []const u32, media: []const MediaSpan, has_tools: bool, quant_config: kv_quant.KVQuantConfig, tail_from: usize) ?u64 {
        var best: ?*const Entry = null;
        for (self.entries.items) |*e| {
            const m = e.module orelse continue;
            if (m.tail_from > 0 or e.tokens.len >= tail_from or !moduleRungOf(e, binding, ids, media, has_tools, quant_config)) continue;
            if (best == null or e.tokens.len > best.?.tokens.len) best = e;
        }
        return if (best) |e| e.last_used else null;
    }

    /// Free bytes down to `limit` without losing in-flight SSD module exports when
    /// already-persisted or non-exporting entries can cover the room. Parked holders
    /// are cancelled one at a time only after non-exporting entries are exhausted.
    fn evictModuleBytesToFit(self: *HotPrefixCache, limit: u64, reason: []const u8, incoming_key: ?u64, arc_incoming: ?ArcList) bool {
        while (self.residentBytes() > limit) {
            const idx = self.lruIndexWithFilter(null, incoming_key, true, true, arc_incoming) orelse break;
            self.evictCapacityAt(idx, reason, .memory_pressure);
        }
        if (self.residentBytes() > limit) {
            self.cancelPendingModule(&self.finishing_disk, .memory_pressure);
        }
        if (self.residentBytes() > limit) {
            self.cancelPendingModule(&self.pending_disk, .memory_pressure);
        }
        while (self.residentBytes() > limit) {
            const idx = self.lruIndexExcluding(null, incoming_key, arc_incoming) orelse return false;
            self.evictCapacityAt(idx, reason, .memory_pressure);
        }
        return true;
    }

    fn registerModuleEntry(self: *HotPrefixCache, e: *Entry) void {
        const d = if (self.disk) |*dd| dd else return;
        if (d.module_context == null or e.tokens.len < kv_disk_cache.MIN_PERSIST_TOKENS) return;
        const had_error = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had_error);
        defer self.syncModuleLosses();
        const exported = ModuleExport.create(self.allocator, e.module.?) catch return;
        defer exported.destroy(self.allocator);
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const inventory_ = exported.inventory(arena.allocator()) catch return;
        const id = d.registerModule(.{
            .tokens = e.tokens,
            .prefix_key = e.module.?.prefix_key,
            .has_tools = e.has_tools,
            .quant = e.quant_config,
            .media = e.media,
            .header = exported.header[0..exported.out.header_len],
            .tensors = inventory_,
        }) catch |err| {
            log.warn("  [disk-cache] module registration failed: {s}\n", .{@errorName(err)});
            return;
        };
        e.module.?.disk_id = id;
        e.disk_dirty = id != null;
        if (e.disk_dirty) self.disk_dirty = true;
    }

    fn syncModuleLosses(self: *HotPrefixCache) void {
        if (self.disk) |*d| self.module_export_losses_total = d.module_export_losses_total;
    }

    fn moduleExportOwed(self: *const HotPrefixCache, m: ModulePayload) bool {
        const id = m.disk_id orelse return false;
        const d = if (self.disk) |*dd| dd else return false;
        const state = d.moduleState(id) orelse return false;
        return state == .registered or state == .exporting;
    }

    fn entryExportOwed(self: *const HotPrefixCache, e: *const Entry) bool {
        if (!e.disk_dirty) return false;
        const m = e.module orelse return false;
        return self.moduleExportOwed(m);
    }

    /// A removal moves its bill into a free holder; pressure and holder exhaustion cancel only it.
    fn releaseModuleEntry(self: *HotPrefixCache, e: *Entry, cancellation: ?kv_disk_cache.DiskTier.ModuleCancellation) void {
        defer freeEntryOwnedState(self.allocator, e);
        const m = e.module orelse return;
        if (!self.moduleExportOwed(m)) return;
        if (cancellation) |reason| {
            self.cancelModule(m, reason);
            return;
        }
        const holder = self.freePendingHolder() orelse {
            self.cancelModule(m, .holder_exhaustion);
            return;
        };
        holder.* = .{
            .snapshot = e.snapshot,
            .tokens = e.tokens,
            .has_tools = e.has_tools,
            .media = e.media,
            .module = m,
        };
        e.module = null;
        e.tokens = &.{};
        e.media = &.{};
        e.snapshot.entries = &.{};
        self.disk_dirty = true;
    }

    fn freePendingHolder(self: *HotPrefixCache) ?*?PendingDiskFlush {
        if (self.finishing_disk == null) return &self.finishing_disk;
        if (self.pending_disk == null) return &self.pending_disk;
        return null;
    }

    fn cancelModule(self: *HotPrefixCache, m: ModulePayload, reason: kv_disk_cache.DiskTier.ModuleCancellation) void {
        if (self.disk) |*d| if (m.disk_id) |id| d.cancelModule(id, reason);
        self.syncModuleLosses();
    }

    fn cancelPendingModule(self: *HotPrefixCache, slot: *?PendingDiskFlush, reason: kv_disk_cache.DiskTier.ModuleCancellation) void {
        const p = if (slot.*) |*pp| pp else return;
        const m = p.module orelse return;
        self.cancelModule(m, reason);
        p.deinit(self.allocator);
        slot.* = null;
        // A cancelled export is no longer owed: the idle loop must not keep a write it cannot make.
        self.disk_dirty = self.flushOwed();
    }

    fn cancelPendingModules(self: *HotPrefixCache, reason: kv_disk_cache.DiskTier.ModuleCancellation) void {
        self.cancelPendingModule(&self.finishing_disk, reason);
        self.cancelPendingModule(&self.pending_disk, reason);
    }

    fn cancelModuleExports(self: *HotPrefixCache, reason: kv_disk_cache.DiskTier.ModuleCancellation) void {
        self.cancelPendingModules(reason);
        if (self.disk) |*d| {
            for (d.entries.items) |*e| {
                if (e.kind != .module) continue;
                const state = e.module.?.state;
                if (state == .registered or state == .exporting or state == .submitted) d.cancelModule(e.id, reason);
            }
        }
        for (self.entries.items) |*e| if (e.module != null) {
            e.disk_dirty = false;
        };
        self.syncModuleLosses();
        self.disk_dirty = self.flushOwed();
    }

    /// Commit the current `source_cache` state under the given key. Updates
    /// the matching entry if one exists for this exact prefix, otherwise
    /// inserts a new entry, evicting the oldest if at capacity. Snapshot is
    /// taken here (cheap — refcount-share, no data copy).
    pub fn commit(
        self: *HotPrefixCache,
        source_cache: *const KVCache,
        tokens: []const u32,
        has_tools: bool,
    ) !CommitStatus {
        return self.commitWithSsm(source_cache, tokens, has_tools, null, null, null);
    }

    /// Commit with optional SSM checkpoint array (Phase 1). The caller
    /// transfers ownership of the slice — the entry frees it on eviction via
    /// the shared `freeEntryOwnedState`. Pass null on plain-attention archs;
    /// the entry stays SSM-free.
    pub fn commitWithSsm(
        self: *HotPrefixCache,
        source_cache: *const KVCache,
        tokens: []const u32,
        has_tools: bool,
        ssm_cps: ?[]SSMCheckpoint,
        dflash: ?DflashCommit,
        mtp: ?DflashCommit,
    ) !CommitStatus {
        return self.commitWithState(source_cache, tokens, has_tools, &.{}, ssm_cps, dflash, mtp);
    }

    /// Commit with SSM checkpoints; ownership of the payload transfers to
    /// the entry.
    pub fn commitWithState(
        self: *HotPrefixCache,
        source_cache: *const KVCache,
        tokens: []const u32,
        has_tools: bool,
        media: []const MediaSpan,
        ssm_cps: ?[]SSMCheckpoint,
        dflash: ?DflashCommit,
        mtp: ?DflashCommit,
    ) !CommitStatus {
        return self.commitWithMediaState(source_cache, tokens, has_tools, media, 0, ssm_cps, dflash, mtp, tokens.len, null);
    }

    /// `prompt_len` is the committing request's PROMPT length inside `tokens`
    /// (which may carry the generated tail too): inherited checkpoints are capped
    /// at it, because a donor's checkpoints past the prompt hold the donor's own
    /// generation and a greedy continuation can match those tokens verbatim.
    /// `commitWithState` passes `tokens.len`, right only for a prompt-only array.
    pub fn commitWithMediaState(
        self: *HotPrefixCache,
        source_cache: *const KVCache,
        tokens: []const u32,
        has_tools: bool,
        media: []const MediaSpan,
        cache_key: u64,
        ssm_cps: ?[]SSMCheckpoint,
        dflash: ?DflashCommit,
        mtp: ?DflashCommit,
        prompt_len: usize,
        ring_tail: ?KVCacheSnapshot,
    ) !CommitStatus {
        // External/default callers have no proof that their incoming short
        // snapshots were generated by the local canonical prefill path. Strip
        // only those snapshots before entering the trusted local commit path.
        var incoming = ssm_cps;
        if (self.require_short_checkpoint_provenance) if (ssm_cps) |cps| {
            const has_unproven_short = for (cps) |cp| {
                if (!shortCheckpointInheritanceAllowed(cp.pos, 0)) break true;
            } else false;
            if (has_unproven_short) {
                incoming = cloneCheckpointsFilteredUpTo(self.allocator, cps, std.math.maxInt(usize), null, 0) catch |err| {
                    for (cps) |*cp| cp.deinit(self.allocator);
                    self.allocator.free(cps);
                    if (ring_tail) |t| {
                        var tail = t;
                        tail.deinit();
                    }
                    return err;
                };
                for (cps) |*cp| cp.deinit(self.allocator);
                self.allocator.free(cps);
            }
        };
        return self.commitWithMediaStateRestored(source_cache, tokens, has_tools, media, cache_key, incoming, dflash, mtp, prompt_len, ring_tail, .{});
    }

    pub const RestoredCheckpointProvenance = struct {
        entry_id: u64 = 0,
        matched: usize = 0,
    };

    pub fn commitWithMediaStateRestored(
        self: *HotPrefixCache,
        source_cache: *const KVCache,
        tokens: []const u32,
        has_tools: bool,
        media: []const MediaSpan,
        cache_key: u64,
        ssm_cps: ?[]SSMCheckpoint,
        dflash: ?DflashCommit,
        mtp: ?DflashCommit,
        prompt_len: usize,
        ring_tail: ?KVCacheSnapshot,
        restored: RestoredCheckpointProvenance,
    ) !CommitStatus {
        const quant_config = source_cache.config;
        var new_tail = ring_tail;
        defer if (new_tail) |*t| t.deinit();
        // An item's key applies only to rows the entry covers: a cancelled
        // prefill that stopped before an item commits without it.
        var eff_media = spansBelow(media, tokens.len);
        // Taken before the budget trim moves the record: the disk side persists
        // the full media-keyed prefix (v9); the per-request depth is clamped at
        // lookup by `mediaSharedBound`. The spec snapshots describe rows past
        // the first item under NO media key gate, so only a text-only commit
        // rides them to the tier.
        const disk_tokens = tokens;
        const disk_media = spansBelow(eff_media, disk_tokens.len);
        const disk_spec = eff_media.len == 0;

        // Record what the live cache holds now, before any byte-budget trim.
        if (self.ssd_first and self.disk != null and disk_tokens.len > 0) {
            self.capturePendingDisk(source_cache, disk_tokens, has_tools, disk_media, ssm_cps, if (disk_spec) dflash else null, if (disk_spec) mtp else null);
        }
        // The record shares the live KV; on an error return nothing consumes it and the slot's
        // KVCache deinit then frees nothing. Function scope on purpose.
        errdefer if (self.pending_disk) |*p| {
            if (p.module == null) {
                p.deinit(self.allocator);
                self.pending_disk = null;
            }
        };

        if (!self.ram_enabled) {
            if (ssm_cps) |cps| {
                for (cps) |*cp| cp.deinit(self.allocator);
                self.allocator.free(cps);
            }
            if (self.pending_disk == null) return .declined;
            self.disk_dirty = true;
            return .{ .disk_only = tokens.len };
        }

        var new_snap = try source_cache.snapshot();
        var replace_idx: ?usize = null;
        for (self.entries.items, 0..) |*e, i| {
            if (e.module != null) continue;
            if (e.has_tools != has_tools) continue;
            if (mediaSharedBound(e.media, eff_media) < e.tokens.len) continue;
            if (!std.meta.eql(e.quant_config, quant_config)) continue;
            if (e.tokens.len <= tokens.len) {
                if (std.mem.eql(u32, e.tokens, tokens[0..e.tokens.len])) {
                    replace_idx = i;
                    // A shorter fork may coexist with a compacted entry for this exact prompt.
                    if (self.hybrid or e.tokens.len >= new_snap.ringFloor()) break;
                }
            }
        }

        // A tail the entry's own rings already restore is not worth its bytes.
        if (new_tail) |*t| if (ringRestores(&new_snap, t.step, t.step + 1)) {
            t.deinit();
            new_tail = null;
        };
        // The speculative-side payloads are best-effort: a snapshot failure
        // must not cost the trunk KV entry they ride on.
        var new_dflash: ?DflashSnap = null;
        var new_dflash_bytes: u64 = 0;
        if (dflash) |d| {
            if (d.cache.snapshot()) |snap| {
                new_dflash = .{ .snapshot = snap, .base_pos = d.base_pos };
                new_dflash_bytes = snapshotBytes(&new_dflash.?.snapshot);
            } else |err| {
                log.warn("  [hot-cache] dflash context snapshot failed: {s}\n", .{@errorName(err)});
            }
        }
        var new_mtp: ?DflashSnap = null;
        var new_mtp_bytes: u64 = 0;
        if (mtp) |m2| {
            if (m2.cache.snapshot()) |snap| {
                new_mtp = .{
                    .snapshot = snap,
                    .base_pos = m2.base_pos,
                    .head_aux = if (m2.head) |h| transformer_mod.ssmSnapshot(h) else null,
                    .head_pos_base = m2.head_pos_base,
                    .head_marks = transformer_mod.QsaHeadMarkSet.share(m2.head_marks),
                    .tail_hidden = if (m2.tail_hidden) |h| shareArray(h) else null,
                };
                new_mtp_bytes = specSnapBytes(&new_mtp.?);
            } else |err| {
                log.warn("  [hot-cache] mtp history snapshot failed: {s}\n", .{@errorName(err)});
            }
        }
        var new_kv_bytes = snapshotBytes(&new_snap) + if (new_tail) |*t| t.bytes() else 0;
        var new_ssm_bytes: u64 = 0;
        if (ssm_cps) |cps| {
            for (cps) |*cp| new_ssm_bytes += ssmCheckpointBytes(cp);
        }
        var new_bytes = new_kv_bytes + new_ssm_bytes + new_dflash_bytes + new_mtp_bytes;
        // Effective candidate: a byte-budget trim below shortens these.
        var eff_tokens = tokens;
        var eff_cps = ssm_cps;
        // The byte budget is a hard retention cap, including for the first (or
        // only) entry. The old eviction loop could empty the cache and then
        // append an entry larger than the cap, defeating the load-time clamp
        // precisely for long single-conversation prefixes (#326). But a flat
        // decline is a CLIFF (#330): a long agent session crosses the budget
        // once mid-conversation and then cold-prefills every turn while the
        // cap "holds" zero bytes. Retain the longest restorable prefix that
        // fits instead; decline only when nothing above the floor does.
        if (self.max_kv_bytes > 0 and new_bytes > self.max_kv_bytes) {
            var trimmed_ok = false;
            var decline: TrimDecline = .no_restorable_prefix;
            var decline_err: ?anyerror = null;
            var limit = tokens.len;
            var inputs_logged = false;
            trim_blk: while (true) {
                const rows = snapshotRows(&new_snap);
                const row_bytes = rows.width;
                // Plain attention copies only [base, len) in each layer. Keep checkpoint pricing unchanged.
                const dropped = if (!self.hybrid and (eff_cps == null or eff_cps.?.len == 0)) rows.dropped else 0;
                const tl_opt = self.trimLenForBudget(self.max_kv_bytes +| dropped, limit, row_bytes, eff_cps);
                if (!inputs_logged) {
                    inputs_logged = true;
                    logTrimInputs(tokens.len, row_bytes, self.max_kv_bytes, eff_cps, tl_opt, self.cp_thin != .min_span);
                }
                const tl = tl_opt orelse break :trim_blk;
                if (dropped > 0 and tl < new_snap.ringFloor()) break :trim_blk;
                // One-shot: when the resident covered entry already retains
                // the trim target, keep it and drop the candidate — the
                // target is budget-derived and stable, so replacing would
                // re-copy an identical multi-GB prefix every turn.
                if (replace_idx) |idx| {
                    // ...unless the entry is checked out: its snapshot is empty, so fall through to the trim/replace.
                    if (self.entries.items[idx].checked_out_by == null and
                        self.entries.items[idx].tokens.len >= tl)
                    {
                        // The resident entry already covers the trim target;
                        // the candidate's EXTRA tokens still belong on disk.
                        self.spillDeclinedToDisk(&new_snap, disk_tokens, has_tools, disk_media, eff_cps, if (disk_spec) specCommits(&new_dflash, &new_mtp) else .{});
                        var discarded = new_snap;
                        discarded.deinit();
                        if (new_dflash) |*d| d.deinit();
                        if (new_mtp) |*m3| m3.deinit();
                        if (eff_cps) |cps| {
                            for (cps) |*cp| cp.deinit(self.allocator);
                            self.allocator.free(cps);
                        }
                        log.info("  [hot-cache] kept resident {d}-token prefix; oversized candidate ({d} tokens, {d:.2} MB > {d:.2} MB budget) trims no further\n", .{
                            self.entries.items[idx].tokens.len,
                            tokens.len,
                            @as(f64, @floatFromInt(new_bytes)) / (1024.0 * 1024.0),
                            @as(f64, @floatFromInt(self.max_kv_bytes)) / (1024.0 * 1024.0),
                        });
                        return .{ .kept_resident = self.entries.items[idx].tokens.len };
                    }
                }
                // A capped bank: the copy is live beside the cache, and nothing evicts on live memory.
                const compact_bytes = trimmedEntryBytes(tl, row_bytes, eff_cps) -| dropped;
                const tail_bytes = if (new_tail) |*t| t.bytes() else 0;
                const retain_tail = dropped > 0 and tl == tokens.len and tail_bytes <= self.max_kv_bytes -| compact_bytes;
                const bill = compact_bytes +| if (retain_tail) tail_bytes else 0;
                // An earlier fork cannot use the advanced ring. Keep its entry when both fit.
                if (replace_idx) |idx| {
                    const prior = self.entries.items[idx];
                    if (dropped > 0 and prior.checked_out_by == null and prior.tokens.len < new_snap.ringFloor() and
                        self.entries.items.len < self.max_entries and self.current_kv_bytes +| bill <= self.max_kv_bytes)
                        replace_idx = null;
                }
                if (self.evict_before_copy) replace_idx = self.roomBeforeCopy(bill, replace_idx, cache_key);
                const trimmed = new_snap.trimmedCopy(tl, mlx.gpuStream()) catch |err| {
                    // A copy that failed at this width is not a verdict on the entry: retry at the next-lower checkpoint.
                    decline = .snapshot_copy_failed;
                    decline_err = err;
                    // Arch gate: a retry allocates again under memory pressure; ungated declines as before.
                    if (self.cp_thin == .min_span) break :trim_blk;
                    log.warn("  [hot-cache] trimmed copy to {d} tokens failed: {s}; retrying at the next-lower checkpoint\n", .{ tl, @errorName(err) });
                    if (tl == 0) break :trim_blk;
                    limit = tl - 1;
                    continue;
                };
                new_snap.deinit();
                new_snap = trimmed;
                // Spec payloads describe the FULL-length state; a trimmed
                // prefix rebuilds them on its first reused turn.
                if (new_dflash) |*d| {
                    d.deinit();
                    new_dflash = null;
                    new_dflash_bytes = 0;
                }
                if (new_mtp) |*m3| {
                    m3.deinit();
                    new_mtp = null;
                    new_mtp_bytes = 0;
                }
                if (eff_cps) |cps| {
                    var kept: usize = 0;
                    while (kept < cps.len and cps[kept].pos <= tl) kept += 1;
                    if (kept < cps.len) {
                        // The pooled indexer bank lives only on the latest snap (every snap
                        // carries its own leftover), so it is sliced onto the last KEPT snap
                        // before the tail is dropped.
                        if (kept > 0 and checkpointHasQsaPooled(&cps[cps.len - 1])) {
                            sliceQsaHistoryOntoCheckpoint(&cps[kept - 1], &cps[cps.len - 1], cps[kept - 1].pos, mlx.gpuStream()) catch |err| {
                                // Retaining a history-less hybrid entry makes every later
                                // restore a silent miss; decline and let the SSD tier take it.
                                decline = .qsa_history_slice_failed;
                                decline_err = err;
                                break :trim_blk;
                            };
                        }
                        const shrunk = self.allocator.dupe(SSMCheckpoint, cps[0..kept]) catch |err| {
                            decline = .checkpoint_list_copy_failed;
                            decline_err = err;
                            break :trim_blk;
                        };
                        for (cps[kept..]) |*cp| cp.deinit(self.allocator);
                        self.allocator.free(cps);
                        eff_cps = shrunk;
                    }
                }
                if (!retain_tail) {
                    if (new_tail) |*t| t.deinit();
                    new_tail = null;
                }
                eff_tokens = tokens[0..tl];
                // The entry keeps only the items whose rows it still holds.
                eff_media = spansBelow(eff_media, tl);
                new_kv_bytes = snapshotBytes(&new_snap) + if (retain_tail) tail_bytes else 0;
                new_ssm_bytes = 0;
                if (eff_cps) |cps| {
                    for (cps) |*cp| new_ssm_bytes += ssmCheckpointBytes(cp);
                }
                new_bytes = new_kv_bytes + new_ssm_bytes;
                log.info("  [hot-cache] trimmed oversized entry to {d}/{d} tokens ({d:.2} MB before checkpoint shedding; {d:.2} MB budget)\n", .{
                    tl,
                    tokens.len,
                    @as(f64, @floatFromInt(new_bytes)) / (1024.0 * 1024.0),
                    @as(f64, @floatFromInt(self.max_kv_bytes)) / (1024.0 * 1024.0),
                });
                trimmed_ok = true;
                break;
            }
            if (!trimmed_ok) {
                // RAM decline is not a value verdict: offer the candidate to
                // the SSD tier before discarding it.
                self.spillDeclinedToDisk(&new_snap, disk_tokens, has_tools, disk_media, eff_cps, if (disk_spec) specCommits(&new_dflash, &new_mtp) else .{});
                var discarded_snap = new_snap;
                discarded_snap.deinit();
                if (new_dflash) |*d| d.deinit();
                if (new_mtp) |*m3| m3.deinit();
                if (eff_cps) |cps| {
                    for (cps) |*cp| cp.deinit(self.allocator);
                    self.allocator.free(cps);
                }
                const err_sep: []const u8 = if (decline_err != null) ": " else "";
                const err_name: []const u8 = if (decline_err) |e| @errorName(e) else "";
                log.info("  [hot-cache] skipped oversized entry ({d} tokens, {d:.2} MB > {d:.2} MB budget): {s}{s}{s}\n", .{
                    tokens.len,
                    @as(f64, @floatFromInt(new_bytes)) / (1024.0 * 1024.0),
                    @as(f64, @floatFromInt(self.max_kv_bytes)) / (1024.0 * 1024.0),
                    decline.reason(),
                    err_sep,
                    err_name,
                });
                return .declined;
            }
        }
        // Ownership of the checkpoint slice transfers to the cache
        // UNCONDITIONALLY — success, decline, or error (#330 adjacent: the
        // scheduler's `catch` arm also freed them, so every failed commit was
        // a double free, with a different allocator). After a trim `eff_cps`
        // may be a cache-allocated replacement of the caller's slice, so the
        // cache is the only party that can still free correctly.
        const tokens_owned, const media_owned = dupeEntryKeys(self.allocator, eff_tokens, eff_media) catch |err| {
            var snap = new_snap;
            snap.deinit();
            if (new_dflash) |*d| d.deinit();
            if (new_mtp) |*m3| m3.deinit();
            if (eff_cps) |cps| {
                for (cps) |*cp| cp.deinit(self.allocator);
                self.allocator.free(cps);
            }
            return err;
        };

        // A commit built on a RESTORED prefix must be at least as restorable
        // as the entry it restored from. The replace path below inherits from
        // the entry it overwrites; a commit that lands as a NEW entry had no
        // inheritance at all, and that is the common shape whenever one prompt
        // is answered twice (an MTP arm then a serial arm, two clients, a
        // retry): the two entries agree on the whole prompt and diverge in
        // their generated tails, so neither is a prefix of the other. The
        // second entry then holds no snapshot of its own: a restored ~31-token
        // tail forwards as one span (`ssmSnapshotBackoff`). Evict the first and
        // the prompt becomes uncacheable.
        //
        // Inherit by refcount-SHARE, never copy: the buffers are already
        // resident, so this costs GPU memory only in the accounting, and only
        // until the donor is evicted.
        if (replace_idx == null) inherit: {
            const donor = self.bestCheckpointDonor(eff_tokens, has_tools, eff_media, quant_config, restored) orelse
                break :inherit;
            const budget: ?u64 = if (self.max_kv_bytes == 0)
                null
            else if (new_bytes >= self.max_kv_bytes)
                break :inherit
            else
                self.max_kv_bytes - new_bytes;
            const donor_cps = self.entries.items[donor.idx].ssm_checkpoints.?;
            const prompt_cap = @min(if (prompt_len == 0) eff_tokens.len else prompt_len, eff_tokens.len);
            const inherit_limit = @min(donor.shared, prompt_cap);
            const short_limit = self.shortCheckpointInheritanceLimit(self.entries.items[donor.idx].id, restored);
            const cloned = (cloneCheckpointsFilteredUpTo(self.allocator, donor_cps, inherit_limit, budget, short_limit) catch |err| {
                log.warn("  [hot-cache] checkpoint inheritance failed: {s}\n", .{@errorName(err)});
                break :inherit;
            }) orelse break :inherit;
            var donor_bank: ?*const SSMCheckpoint = null;
            for (donor_cps) |*cp| {
                if (checkpointHasQsaPooled(cp)) donor_bank = cp;
            }
            if (donor_bank) |src| {
                if (src.pos > inherit_limit and cloned.len > 0) {
                    sliceQsaHistoryOntoCheckpoint(&cloned[cloned.len - 1], src, cloned[cloned.len - 1].pos, mlx.gpuStream()) catch |err| {
                        log.warn("  [hot-cache] inherited QSA bank slice failed: {s}\n", .{@errorName(err)});
                        for (cloned) |*c| c.deinit(self.allocator);
                        self.allocator.free(cloned);
                        break :inherit;
                    };
                }
            }
            if (eff_cps) |own| {
                // Consumes both on every path; on error neither survives.
                const merged = self.mergeCheckpointLists(cloned, own, firstSpanStart(eff_media), new_snap.ringFloor(), if (new_tail) |*t| t else null) catch |err| {
                    log.warn("  [hot-cache] checkpoint merge failed: {s}\n", .{@errorName(err)});
                    eff_cps = null;
                    new_bytes -= new_ssm_bytes;
                    new_ssm_bytes = 0;
                    break :inherit;
                };
                if (merged) |m| {
                    eff_cps = m;
                } else {
                    eff_cps = null;
                    new_bytes -= new_ssm_bytes;
                    new_ssm_bytes = 0;
                    break :inherit;
                }
            } else {
                eff_cps = cloned;
            }
            if (eff_cps) |cps| {
                if (self.takeCpsIfQsaBank(cps)) |kept| {
                    eff_cps = kept;
                } else {
                    eff_cps = null;
                    new_bytes -= new_ssm_bytes;
                    new_ssm_bytes = 0;
                    break :inherit;
                }
            }
            var inherited_bytes: u64 = 0;
            for (eff_cps.?) |*cp| inherited_bytes += ssmCheckpointBytes(cp);
            new_bytes = new_bytes - new_ssm_bytes + inherited_bytes;
            new_ssm_bytes = inherited_bytes;
            log.info("  [hot-cache] inherited {d} checkpoints (<= {d} tokens) from a shared prefix\n", .{
                eff_cps.?.len,
                inherit_limit,
            });
        }

        var reused_resident = false;
        var resident_shared: usize = 0;
        for (self.entries.items) |*e| {
            if (e.module != null or e.cache_key != cache_key or e.has_tools != has_tools or !std.meta.eql(e.quant_config, quant_config)) continue;
            if (e.media.len != eff_media.len) continue;
            const shared = std.mem.indexOfDiff(u32, e.tokens, eff_tokens) orelse @min(e.tokens.len, eff_tokens.len);
            if (arcReuse(shared, e.tokens.len)) reused_resident = true;
            resident_shared = @max(resident_shared, shared);
        }
        if (eff_media.len == 0) {
            const served = self.arcTakeServed(cache_key, null, has_tools, eff_tokens);
            if (served > 0) reused_resident = true;
            resident_shared = @max(resident_shared, served);
        }
        const arc_incoming: ?ArcList = if (self.arc_ghosts.items.len > 0)
            self.arcReadmit(
                .{
                    .boundary = boundary_mod.id(0, eff_tokens, eff_media, has_tools, quant_config),
                    .workload = cache_key,
                    .module = false,
                },
                0,
                eff_tokens,
                eff_media,
                has_tools,
                quant_config,
                resident_shared,
            )
        else
            null;

        if (replace_idx) |idx| {
            const e = &self.entries.items[idx];

            // Phase 1: SSM checkpoint inheritance on prefix-extend. The
            // replace path triggers when the new entry's tokens fully
            // extend the old's (i.e., e.tokens is a prefix of `tokens`).
            // The old SSM checkpoints were captured at positions inside
            // e.tokens, so they're still valid for the new entry — those
            // positions are a strict prefix of `tokens`. Inherit them and
            // append any new checkpoints from this turn that don't overlap.
            //
            // Without this, multi-turn flows lose checkpoints fast: turn 2's
            // prefill of the short tail captures few or no checkpoints, so
            // turn 3 has nothing to restore from even though turn 2's match
            // covered nearly the full prefix. (Reproducible by alternating
            // identical-prompt requests at ssm_checkpoint_stride > prompt_len.)
            const merged_cps: ?[]SSMCheckpoint = blk: {
                const old = e.ssm_checkpoints orelse break :blk eff_cps;
                // Detach old from its container either way: it is either moved
                // wholesale or consumed by the merge, and the free-below must
                // not touch it.
                // A replace can also follow a cold prefill or a different restore donor.
                // Short state follows the exact restored KV path, not merely equal token IDs.
                const short_limit = self.shortCheckpointInheritanceLimit(e.id, restored);
                const needs_filter = for (old) |cp| {
                    if (!shortCheckpointInheritanceAllowed(cp.pos, short_limit)) break true;
                } else false;
                const retained = if (needs_filter)
                    cloneCheckpointsFilteredUpTo(self.allocator, old, std.math.maxInt(usize), null, short_limit) catch |err| {
                        // The old entry has not been detached; discard only the failed candidate.
                        self.allocator.free(tokens_owned);
                        self.allocator.free(media_owned);
                        new_snap.deinit();
                        if (new_dflash) |*d| d.deinit();
                        if (new_mtp) |*m4| m4.deinit();
                        if (eff_cps) |cps| {
                            for (cps) |*cp| cp.deinit(self.allocator);
                            self.allocator.free(cps);
                        }
                        return err;
                    }
                else
                    old;
                if (needs_filter) {
                    for (old) |*cp| cp.deinit(self.allocator);
                    self.allocator.free(old);
                }
                e.ssm_checkpoints = null;
                const kept = retained orelse break :blk eff_cps;
                const new = eff_cps orelse break :blk kept;
                // The merge consumes both lists even on error. Finish replacement without
                // checkpoints, so ownership and byte accounting still match the resident entry.
                break :blk self.mergeCheckpointLists(kept, new, firstSpanStart(eff_media), new_snap.ringFloor(), if (new_tail) |*t| t else null) catch |err| {
                    log.warn("  [hot-cache] checkpoint merge failed: {s}\n", .{@errorName(err)});
                    break :blk null;
                };
            };

            // Free everything the old entry owned EXCEPT the (now-detached)
            // ssm_checkpoints, which were moved above.
            self.allocator.free(e.tokens);
            self.allocator.free(e.media);
            e.snapshot.deinit();
            if (e.ring_tail) |*t| t.deinit();
            e.ring_tail = new_tail;
            new_tail = null;
            // The old speculative payloads describe a strict PREFIX of the
            // new tokens, but they are keyed to their own base_pos and
            // length; the new ones supersede them outright. A commit with no
            // payload drops the old rather than keeping a shorter stale one.
            if (e.dflash) |*d| d.deinit();
            e.dflash = null;
            if (e.mtp) |*m4| m4.deinit();
            e.mtp = null;
            self.current_kv_bytes -|= e.kv_bytes;

            // Recompute ssm bytes from the merged list.
            var merged_ssm_bytes: u64 = 0;
            if (merged_cps) |cps| {
                for (cps) |*cp| merged_ssm_bytes += ssmCheckpointBytes(cp);
            }
            e.tokens = tokens_owned;
            e.digest_hash_len = 0;
            e.digest_prefix_hash = 0;
            e.snapshot = new_snap;
            e.has_tools = has_tools;
            e.media = media_owned;
            e.cache_key = cache_key;
            e.quant_config = quant_config;
            e.kv_bytes = new_kv_bytes + merged_ssm_bytes + new_dflash_bytes + new_mtp_bytes;
            e.ssm_checkpoints = merged_cps;
            e.ssm_bytes = merged_ssm_bytes;
            e.dflash = new_dflash;
            e.dflash_bytes = new_dflash_bytes;
            e.mtp = new_mtp;
            e.mtp_bytes = new_mtp_bytes;
            // Restore by move: the replacement the checkout promised; the entry is whole again.
            e.checked_out_by = null;
            e.checkout_donated = false;
            e.arc_list = .frequent;
            e.last_used = self.bumpCounter();
            e.touched_ms = crt.monotonicMs();
            e.disk_dirty = self.disk != null;
            self.current_kv_bytes += e.kv_bytes;
            // Inherited SSM checkpoints can make a replacement larger than
            // `new_bytes`, so enforce the cap again on the final entry — but
            // never by evicting the entry we just paid to update (#330
            // adjacent: near the budget that thrashed commit → evict all →
            // cold prefill, every turn). Evict OTHER entries first, then shed
            // this entry's checkpoints; eviction of the sole entry is the
            // last resort that keeps the load-time headroom clamp real.
            if (self.max_kv_bytes > 0) {
                const updated = e.last_used;
                while (self.current_kv_bytes > self.max_kv_bytes and self.entries.items.len > 1) {
                    if (!self.evictOneForCapacity("byte budget", null, updated, arc_incoming)) break;
                }
                self.shedCheckpointsToFit();
                while (self.current_kv_bytes > self.max_kv_bytes and
                    self.entries.items.len > 0)
                {
                    if (!self.evictOneForCapacity("byte budget", null, null, arc_incoming)) break;
                }
            }
            if (self.disk != null) self.disk_dirty = true;
            self.logResident();
            return .{ .ok = eff_tokens.len };
        }

        while (self.entries.items.len >= self.max_entries) {
            if (!self.evictOneForCapacity("count cap", cache_key, null, arc_incoming)) break;
        }
        if (self.max_kv_bytes > 0) {
            while (self.current_kv_bytes + new_bytes > self.max_kv_bytes and self.entries.items.len > 0) {
                if (!self.evictOneForCapacity("byte budget", cache_key, null, arc_incoming)) break;
            }
        }

        if (eff_cps) |cps| {
            if (self.takeCpsIfQsaBank(cps)) |kept| {
                eff_cps = kept;
            } else {
                new_bytes -= new_ssm_bytes;
                new_ssm_bytes = 0;
                eff_cps = null;
            }
        }
        self.entries.append(self.allocator, .{
            .tokens = tokens_owned,
            .arc_list = if (reused_resident or arc_incoming != null) .frequent else .recent,
            .has_tools = has_tools,
            .media = media_owned,
            .cache_key = cache_key,
            .snapshot = new_snap,
            .saved_by = self.saver,
            .id = self.bumpCounter(),
            .last_used = self.bumpCounter(),
            .touched_ms = crt.monotonicMs(),
            .quant_config = quant_config,
            .kv_bytes = new_bytes,
            .ssm_checkpoints = eff_cps,
            .ring_tail = new_tail,
            .ssm_bytes = new_ssm_bytes,
            .dflash = new_dflash,
            .dflash_bytes = new_dflash_bytes,
            .mtp = new_mtp,
            .mtp_bytes = new_mtp_bytes,
            .disk_dirty = self.disk != null,
        }) catch |err| {
            self.allocator.free(tokens_owned);
            self.allocator.free(media_owned);
            var snap = new_snap;
            snap.deinit();
            if (new_dflash) |*d| d.deinit();
            if (new_mtp) |*m5| m5.deinit();
            if (eff_cps) |cps| {
                for (cps) |*cp| cp.deinit(self.allocator);
                self.allocator.free(cps);
            }
            return err;
        };
        new_tail = null;
        self.current_kv_bytes += new_bytes;
        // The trim prices a prefix against the checkpoints that survive a shed, so the shed runs here too.
        if (self.max_kv_bytes > 0) self.shedCheckpointsToFit();
        if (self.disk != null) self.disk_dirty = true;
        self.logResident();
        return .{ .ok = eff_tokens.len };
    }

    /// Offer a budget-declined candidate to the SSD tier before discarding
    /// it. The RAM budget declines RETENTION, not value: under a small
    /// --prefix-cache-mem a long agent session's cancelled-prefill prefixes
    /// were thrown away on every retry while a much larger disk tier sat
    /// idle. Text-prefix candidates only — the disk never
    /// holds pixel-keyed rows. Best-effort: a failed write costs nothing the
    /// RAM decline hadn't already lost, and a byte-capped write continues
    /// from the next commit of the same conversation (chunks are
    /// content-deduped by token range). Since v9 a media candidate rides too:
    /// `media` carries the spans the record was keyed under (clamped to it).
    /// `specs` are the candidate's spec payloads, text-only as on every commit.
    fn spillDeclinedToDisk(
        self: *HotPrefixCache,
        snap: *const KVCacheSnapshot,
        tokens: []const u32,
        has_tools: bool,
        media: []const MediaSpan,
        cps: ?[]SSMCheckpoint,
        specs: EntrySpecs,
    ) void {
        const d = if (self.disk) |*dd| dd else return;
        // SSD-first captured the live state as `pending_disk` before the trim; the
        // normal flush lands it under the writer's own readback bound.
        if (self.ssd_first) {
            if (self.pending_disk != null) self.disk_dirty = true;
            return;
        }
        if (tokens.len < kv_disk_cache.MIN_PERSIST_TOKENS) return;
        // Spans at/after the record cover no persisted row — carrying one past
        // the record would make the tier reject the manifest at scan.
        const rec_media = spansBelow(media, tokens.len);
        // A decline-spill runs after the client is gone: the per-flush cap
        // exists to bound the stall a LIVE next request pays, and capping
        // here stranded most of each retry's work (512 MB
        // ≈ 13k tokens banked per retry while ~35k were recomputed every
        // time). Raise the budget for the spill's duration — the tier's
        // byte budget + LRU eviction is the real bound.
        const saved_cap = d.max_flush_bytes;
        d.max_flush_bytes = @max(saved_cap, kv_disk_cache.DECLINE_SPILL_FLUSH_FLOOR);
        defer d.max_flush_bytes = saved_cap;
        const outcome = d.appendCommitWithSpec(snap.entries, snap.step, snap.config, tokens, has_tools, rec_media, cps, specs.dflash, specs.mtp, mlx.gpuStream()) catch |err| {
            log.warn("  [disk-cache] declined-candidate spill failed: {s}\n", .{@errorName(err)});
            return;
        };
        const note: []const u8 = switch (outcome) {
            .persisted => "complete",
            .partial => "byte-capped, continues on later commits",
            .skipped => "already persisted — nothing new to write",
        };
        log.info("  [disk-cache] declined RAM candidate spilled to SSD ({d} tokens, {s})\n", .{ tokens.len, note });
    }

    /// Snapshot the live cache (refcount-shared) plus the full token record and this turn's
    /// checkpoints. Best effort; the caller still owns `ssm_cps`/`dflash`/`mtp`.
    fn capturePendingDisk(
        self: *HotPrefixCache,
        source_cache: *const KVCache,
        tokens: []const u32,
        has_tools: bool,
        media: []const MediaSpan,
        ssm_cps: ?[]SSMCheckpoint,
        dflash: ?DflashCommit,
        mtp: ?DflashCommit,
    ) void {
        if (self.pending_disk) |p| if (p.module != null) {
            if (self.finishing_disk != null) return;
            self.finishing_disk = p;
            self.pending_disk = null;
        };
        if (self.finishing_disk) |p| if (p.module != null and self.pending_disk != null) return;
        if (self.pending_disk) |*old| {
            // A commit that extends the pending prefix covers it; another session's is parked for
            // the flushes to finish. At most one waits: an older one still parked is dropped.
            if (old.has_tools != has_tools or !std.meta.eql(old.snapshot.config, source_cache.config) or
                !std.mem.startsWith(u32, tokens, old.tokens))
            {
                if (self.finishing_disk) |*f| {
                    log.info("  [disk-cache] dropped an unfinished {d}-token snapshot for a newer session's\n", .{f.tokens.len});
                    f.deinit(self.allocator);
                }
                self.finishing_disk = old.*;
            } else {
                old.deinit(self.allocator);
            }
            self.pending_disk = null;
        }
        var snap = source_cache.snapshot() catch |err| {
            log.warn("  [disk-cache] live snapshot failed: {s} — flushing the RAM entry instead\n", .{@errorName(err)});
            return;
        };
        // Dupe the spans FIRST: a media record must never reach the tier with
        // an empty list (token-only matching would then read placeholders as
        // text). OOM here drops the pending capture whole — the RAM entry is
        // still the source of truth, same as any failed capture.
        const media_owned = self.allocator.dupe(MediaSpan, media) catch {
            snap.deinit();
            return;
        };
        var rec: PendingDiskFlush = .{
            .snapshot = snap,
            .tokens = self.allocator.dupe(u32, tokens) catch {
                self.allocator.free(media_owned);
                snap.deinit();
                return;
            },
            .has_tools = has_tools,
            .media = media_owned,
        };
        if (ssm_cps) |cps| {
            rec.ssm_cps = cloneCheckpointsUpTo(self.allocator, cps, std.math.maxInt(usize), null) catch null;
        }
        if (dflash) |d| {
            if (d.cache.snapshot()) |ds| {
                rec.dflash = .{ .snapshot = ds, .base_pos = d.base_pos };
            } else |_| {}
        }
        if (mtp) |m2| {
            if (m2.cache.snapshot()) |ms| {
                rec.mtp = .{
                    .snapshot = ms,
                    .base_pos = m2.base_pos,
                    .head_aux = if (m2.head) |h| transformer_mod.ssmSnapshot(h) else null,
                    .head_pos_base = m2.head_pos_base,
                    .head_marks = transformer_mod.QsaHeadMarkSet.share(m2.head_marks),
                    .tail_hidden = if (m2.tail_hidden) |h| shareArray(h) else null,
                };
            } else |_| {}
        }
        rec.captured_ms = crt.monotonicMs();
        self.pending_disk = rec;
    }

    const EntrySpecs = struct {
        dflash: ?kv_disk_cache.SpecCommit = null,
        mtp: ?kv_disk_cache.SpecCommit = null,
    };

    /// The disk-tier spec payloads of a RAM entry, a parked record or a declined candidate;
    /// every tier write builds them here so none drifts.
    fn specCommits(dflash: *?DflashSnap, mtp: *?DflashSnap) EntrySpecs {
        return .{
            .dflash = if (dflash.*) |*df| .{
                .entries = df.snapshot.entries,
                .step = df.snapshot.step,
                .config = df.snapshot.config,
                .base_pos = df.base_pos,
            } else null,
            .mtp = if (mtp.*) |*mm| .{
                .entries = mm.snapshot.entries,
                .step = mm.snapshot.step,
                .config = mm.snapshot.config,
                .base_pos = mm.base_pos,
                .head_aux = if (mm.head_aux) |*a| a else null,
                .head_pos_base = mm.head_pos_base,
                .head_marks = mm.head_marks.slice(),
                .tail_hidden = mm.tail_hidden,
            } else null,
        };
    }

    /// At the end of a request every idle entry is written to the SSD tier, and RAM is trimmed
    /// back to the active session plus the idle allowance. Writing is unconditional; the
    /// allowance is a hard cap shed in two tiers: entries with a proven durable copy first,
    /// then (naming the reason) the rest, oldest first.
    pub fn spillIdleEntries(self: *HotPrefixCache, s: mlx.mlx_stream) void {
        if (!self.ssd_first) return;
        if (self.entries.items.len <= 1) return;
        const d = if (self.disk) |*dd| dd else return;

        // The active session is the single MRU entry; `last_used` is a strictly increasing counter.
        var newest_used: u64 = 0;
        for (self.entries.items) |*e| newest_used = @max(newest_used, e.last_used);

        // Pass 1: write, unconditionally. Attribute anything the writer lost since the last pass
        // before sampling the error counter: a failure between two passes is invisible to the delta.
        _ = d.harvestWriteFailures();
        const errs_before = d.writeErrors();
        var spilled: usize = 0;
        var idle_bytes: u64 = 0;
        for (self.entries.items) |*e| {
            e.spill_durable = false;
            if (e.last_used == newest_used) continue; // the active session
            // Checked out: the bytes are the slot's, the snapshot is empty. Skipped before the allowance count.
            if (e.checked_out_by != null) continue;
            // Counted against the allowance before the vision skip: it occupies RAM either way.
            idle_bytes +|= e.kv_bytes;
            // v9: media entries spill too — the tier's record carries the spans,
            // so the media-keyed rows are no longer ambiguous on disk. The spec
            // payloads describe rows past the first item under NO media key
            // gate, so they stay text-only rides (same rule as the commit path).
            const specs: EntrySpecs = if (e.media.len == 0) specCommits(&e.dflash, &e.mtp) else .{};
            const outcome = d.appendCommitWithSpec(
                e.snapshot.entries,
                e.snapshot.step,
                e.snapshot.config,
                e.tokens,
                e.has_tools,
                e.media,
                e.ssm_checkpoints,
                specs.dflash,
                specs.mtp,
                s,
            ) catch |err| {
                log.warn("  [hot-cache] idle spill failed: {s} — entry stays resident\n", .{@errorName(err)});
                continue;
            };
            // Only `.persisted`: a silent skip or a `.partial` copy is not a copy.
            if (outcome != .persisted) continue;
            // `.persisted` is the write path's claim; the index has to agree.
            const disk_id = d.fullPrefixEntryId(e.snapshot.entries, e.snapshot.step, e.tokens, e.has_tools, e.snapshot.config, e.media) orelse {
                log.warn("  [hot-cache] idle spill: the tier does not hold the full prefix — entry stays resident\n", .{});
                continue;
            };
            // A staged copy is not durable yet, and the check must not be a drain (this runs on
            // the inference thread at every finish); the next pass asks again.
            if (d.entryWritesPending(disk_id)) continue;
            if (d.writeErrors() != errs_before) {
                log.warn("  [hot-cache] idle spill: background write failed — entry stays resident\n", .{});
                continue;
            }
            // Ask the filesystem too: one stat per chunk, against the eviction of a whole session.
            if (!d.entryWholeOnDisk(disk_id)) {
                log.warn("  [hot-cache] idle spill: the persisted chunks do not match the index — entry stays resident\n", .{});
                continue;
            }
            e.spill_durable = true;
            spilled += 1;
        }

        // Pass 2: evict the durable, oldest first, down to the allowance.
        var evicted: usize = 0;
        while (idle_bytes > self.ssd_idle_mem) {
            const idx = self.oldestIdleIndex(newest_used, true) orelse break;
            idle_bytes -|= self.entries.items[idx].kv_bytes;
            self.evictAt(idx, "SSD-first idle spill");
            evicted += 1;
        }

        // Pass 3: still over. Entries with no durable copy go too, oldest first, naming why.
        while (idle_bytes > self.ssd_idle_mem) {
            const idx = self.oldestIdleIndex(newest_used, false) orelse break;
            const e = &self.entries.items[idx];
            log.info("  [hot-cache] idle allowance exceeded: dropped unpersistable entry ({s}) {d} tokens, {d:.1} MB\n", .{
                unpersistableReason(d, e),
                e.tokens.len,
                @as(f64, @floatFromInt(e.kv_bytes)) / (1024.0 * 1024.0),
            });
            idle_bytes -|= e.kv_bytes;
            self.evictAt(idx, "SSD-first idle allowance");
            evicted += 1;
        }

        if (spilled > 0 or evicted > 0) {
            log.info("  [hot-cache] SSD-first: wrote {d} idle entries to disk, evicted {d}; RAM holds the active session + {d} MB idle allowance\n", .{
                spilled, evicted, self.ssd_idle_mem >> 20,
            });
        }
    }

    /// Least-recently-used idle entry (never the active session). Since v9 a
    /// media entry is ordinary durable-LRU prey once its media-keyed copy is
    /// durable (pass 2's `durable_only` already proves it); an UNPERSISTED media
    /// entry stays exempt from the non-durable shed — that single RAM copy is
    /// the only home of its media-suffix state until the tier holds one.
    fn oldestIdleIndex(self: *HotPrefixCache, newest_used: u64, durable_only: bool) ?usize {
        var best: ?usize = null;
        var best_used: u64 = std.math.maxInt(u64);
        for (self.entries.items, 0..) |*e, i| {
            if (e.last_used == newest_used) continue;
            if (e.checked_out_by != null) continue;
            if (durable_only and !e.spill_durable) continue;
            if (!durable_only and e.media.len != 0 and !e.spill_durable) continue;
            if (e.last_used < best_used) {
                best_used = e.last_used;
                best = i;
            }
        }
        return best;
    }

    /// Why pass 1 could not leave a durable copy of `e` (for the log).
    fn unpersistableReason(d: *kv_disk_cache.DiskTier, e: *const Entry) []const u8 {
        if (d.store_declined) return "store declined: volume is short";
        if (e.tokens.len < @as(usize, kv_disk_cache.MIN_PERSIST_TOKENS)) return "under the persist floor";
        const target = kv_disk_cache.persistTargetLen(e.snapshot.entries, e.snapshot.step, e.tokens.len);
        for (e.snapshot.entries) |*le| {
            if (le.initialized and le.offset < target) return "layer offset short of the range";
        }
        return "partial copy";
    }

    /// What one slice did to its record. Results other than `owed`/`busy` give it up until its
    /// next commit: retrying a failed or empty slice would spin the idle loop.
    const SliceResult = enum {
        /// Bytes landed and the tier owes the record more.
        owed,
        /// Writer retained the current file; retry its blob and cursor later.
        busy,
        /// The tier holds the record whole.
        whole,
        /// Nothing to write: under the floor, unpersistable, the store declined, or nothing landed.
        skipped,
        /// The write raised.
        failed,
        /// An earlier write for the record failed and the tier poisoned it.
        poisoned,
    };

    /// One bounded append of a record.
    fn appendSlice(
        d: *kv_disk_cache.DiskTier,
        snap: *const KVCacheSnapshot,
        tokens: []const u32,
        has_tools: bool,
        media: []const MediaSpan,
        cps: ?[]const SSMCheckpoint,
        specs: EntrySpecs,
        s: mlx.mlx_stream,
    ) SliceResult {
        if (d.resumesPoisoned(tokens, has_tools, media, snap.config)) {
            log.warn("  [disk-cache] a write for this {d}-token session failed; it waits for its next commit\n", .{tokens.len});
            return .poisoned;
        }
        const landed_before = d.counter;
        const out = d.appendCommitWithSpec(snap.entries, snap.step, snap.config, tokens, has_tools, media, cps, specs.dflash, specs.mtp, s) catch |err| {
            log.warn("  [disk-cache] persist failed: {s}; the {d}-token session waits for its next commit\n", .{ @errorName(err), tokens.len });
            return .failed;
        };
        return switch (out) {
            .persisted => .whole,
            .skipped => .skipped,
            .partial => if (d.counter != landed_before) .owed else .skipped,
        };
    }

    /// One slice of a parked snapshot; dropped once whole or given up.
    fn slicePending(self: *HotPrefixCache, d: *kv_disk_cache.DiskTier, slot: *?PendingDiskFlush, s: mlx.mlx_stream) ?SliceResult {
        const p = if (slot.*) |*pp| pp else return null;
        if (p.module) |m| {
            const r = self.sliceModule(d, m, s);
            if (r == .owed or r == .busy) return r;
            p.deinit(self.allocator);
            slot.* = null;
            return r;
        }
        const r = appendSlice(d, &p.snapshot, p.tokens, p.has_tools, p.media, p.ssm_cps, specCommits(&p.dflash, &p.mtp), s);
        if (r == .owed) return r;
        p.deinit(self.allocator);
        slot.* = null;
        return r;
    }

    /// One slice of a RAM entry; its flag stays set only while the tier owes it more.
    fn sliceEntry(self: *HotPrefixCache, d: *kv_disk_cache.DiskTier, e: *Entry, s: mlx.mlx_stream) SliceResult {
        // A media entry's spec payloads stay behind (they describe rows past the first item).
        const r = if (e.module) |m| self.sliceModule(d, m, s) else appendSlice(d, &e.snapshot, e.tokens, e.has_tools, e.media, e.ssm_checkpoints, if (e.media.len == 0) specCommits(&e.dflash, &e.mtp) else .{}, s);
        e.disk_dirty = r == .owed or r == .busy;
        return r;
    }

    fn sliceModule(self: *HotPrefixCache, d: *kv_disk_cache.DiskTier, m: ModulePayload, s: mlx.mlx_stream) SliceResult {
        const id = m.disk_id orelse return .skipped;
        const had_error = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had_error);
        defer self.syncModuleLosses();
        const result = self.stageModule(d, m, id, s) catch |err| {
            if (err == error.DiskCacheModuleMissing) return .poisoned;
            _ = d.poisonId(id, @errorName(err));
            return .failed;
        };
        return switch (result) {
            .progress => .owed,
            .busy => .busy,
            .done => .whole,
        };
    }

    fn stageModule(self: *HotPrefixCache, d: *kv_disk_cache.DiskTier, m: ModulePayload, id: u64, s: mlx.mlx_stream) !kv_disk_cache.DiskTier.ModuleSlice {
        if (d.pending_module == null and d.modulePartIndex(id) != null) {
            const exported = try ModuleExport.create(self.allocator, m);
            defer exported.destroy(self.allocator);
            var part = try exported.takePart(d, id);
            defer d.freeNamed(&part);
            return d.stageModulePart(id, part.items, s);
        }
        const r = try d.stageModulePart(id, &.{}, s);
        if (r != .done) return r;
        return d.submitModuleMeta(id);
    }

    /// The owed entry the next slice goes to, newest or oldest; never one checked out (its
    /// bytes are the slot's until the commit that replaces it).
    fn owedEntryIndex(self: *const HotPrefixCache, newest: bool, past_quiet: bool) ?usize {
        var best: ?usize = null;
        const now = if (past_quiet) crt.monotonicMs() else 0;
        for (self.entries.items, 0..) |*e, i| {
            if (!e.disk_dirty or e.checked_out_by != null) continue;
            if (past_quiet and now - @max(e.touched_ms, e.part_ms) < if (e.module != null) self.module_quiet_ms else self.native_quiet_ms) continue;
            const b = best orelse {
                best = i;
                continue;
            };
            if ((lastRead(e) > lastRead(&self.entries.items[b])) == newest) best = i;
        }
        return best;
    }

    /// Does the tier still owe a slice anything it can write?
    pub fn diskOwed(self: *const HotPrefixCache) bool {
        if (self.disk == null) return false;
        if (self.finishing_disk != null or self.pending_disk != null) return true;
        if (self.owedEntryIndex(false, false) != null) return true;
        return self.modulePublicationPending();
    }

    /// A tip whose index append failed is owed another try; `diskOwed` leaves it out so a shutdown does not wait on it.
    fn indexRetryOwed(self: *const HotPrefixCache) bool {
        return self.tips_unpersisted and self.index_append_failing;
    }

    fn flushOwed(self: *const HotPrefixCache) bool {
        return self.diskOwed() or self.indexRetryOwed();
    }

    fn modulePublicationPending(self: *const HotPrefixCache) bool {
        const d = if (self.disk) |*dd| dd else return false;
        for (d.entries.items) |e| {
            if (e.kind == .module and e.module.?.state == .submitted) return true;
        }
        return false;
    }

    /// `oldest_quiet` is the idle loop's order: the oldest owed record, module tips only past their quiet period.
    const SliceOrder = enum { newest_first, oldest_first, oldest_quiet };

    /// One bounded slice, then `disk_dirty` says whether anything is still owed. A parked
    /// snapshot goes first: it is an earlier session's, and RAM holds at most a trimmed copy.
    fn flushSlice(self: *HotPrefixCache, s: mlx.mlx_stream, order: SliceOrder) ?SliceResult {
        const d = if (self.disk) |*dd| dd else return null;
        d.pollModuleWrites();
        self.persistDurableTips();
        d.cleanupModules();
        self.syncModuleLosses();
        self.dropWrittenOverBudget(d);
        if (!self.diskOwed()) {
            self.persistDurableTips();
            self.disk_dirty = self.indexRetryOwed();
            return null;
        }
        if (self.native_quiet_ms > 0) self.dropSupersededNative();
        defer self.disk_dirty = self.flushOwed();
        if (self.sliceStagedModule(d, s)) |r| return r;
        const quiet = order == .oldest_quiet;
        if (self.finishing_disk != null and !(quiet and self.nativeFresh(self.finishing_disk.?)))
            return self.slicePending(d, &self.finishing_disk, s);
        // The live state captured at commit, not what the RAM entry kept after its trim.
        if (order == .newest_first and self.pending_disk != null) return self.slicePending(d, &self.pending_disk, s);
        if (self.owedEntryIndex(order == .newest_first, order == .oldest_quiet)) |i| return self.sliceEntry(d, &self.entries.items[i], s);
        if (!(quiet and self.pending_disk != null and self.nativeFresh(self.pending_disk.?)))
            if (self.slicePending(d, &self.pending_disk, s)) |r| return r;
        return if (self.modulePublicationPending()) .busy else null;
    }

    /// Only a conversation's latest native record is owed: one a longer resident record extends is restored from that.
    fn dropSupersededNative(self: *HotPrefixCache) void {
        for (self.entries.items) |*e| {
            if (e.disk_dirty and e.checked_out_by == null and self.supersededNative(e)) e.disk_dirty = false;
        }
    }

    /// A later turn re-renders the previous answer, so its record shares all but that record's tail: superseded when
    /// what the older one adds is under one chunk (a retry of its request prefills less than that).
    fn supersededNative(self: *const HotPrefixCache, e: *const Entry) bool {
        if (e.module != null or e.media.len != 0) return false;
        const chunk: usize = if (self.disk) |d| d.chunk_tokens else return false;
        for (self.entries.items) |*o| {
            if (nativeSupersedes(o, e, chunk)) return true;
        }
        return false;
    }

    fn lastRead(e: *const Entry) u64 {
        return @max(e.last_used, e.part_used);
    }

    fn nativeSupersedes(newer: *const Entry, older: *const Entry, chunk: usize) bool {
        if (newer == older or newer.module != null or newer.has_tools != older.has_tools) return false;
        if (!std.meta.eql(newer.quant_config, older.quant_config)) return false;
        if (lastRead(newer) < lastRead(older) or newer.tokens.len < older.tokens.len) return false;
        const shared = std.mem.indexOfDiff(u32, newer.tokens, older.tokens) orelse older.tokens.len;
        return shared + chunk > older.tokens.len;
    }

    /// A native record still inside its quiet period: the conversation's next turn would supersede it.
    fn nativeFresh(self: *const HotPrefixCache, p: PendingDiskFlush) bool {
        return p.module == null and crt.monotonicMs() - p.captured_ms < self.native_quiet_ms;
    }

    fn sliceStagedModule(self: *HotPrefixCache, d: *kv_disk_cache.DiskTier, s: mlx.mlx_stream) ?SliceResult {
        const pending = d.pending_module orelse return null;
        if (self.finishing_disk) |p| if (p.module) |m| {
            if (m.disk_id == pending.id) return self.slicePending(d, &self.finishing_disk, s);
        };
        if (self.pending_disk) |p| if (p.module) |m| {
            if (m.disk_id == pending.id) return self.slicePending(d, &self.pending_disk, s);
        };
        for (self.entries.items) |*e| {
            const m = e.module orelse continue;
            if (m.disk_id == pending.id) return self.sliceEntry(d, e, s);
        }
        return null;
    }

    /// The finish path: one slice of the turn that just committed. Called AFTER `markFinished`,
    /// on the inference thread; snapshot arrays are refcount-shared with the RAM entry.
    /// A new module part stages host bytes, so only the idle loop's admitted flush starts one.
    pub fn flushPendingDisk(self: *HotPrefixCache, s: mlx.mlx_stream) void {
        if (self.nextSliceStartsModulePart(.newest_first)) return;
        // A native record waits for the idle loop's quiet period; only a staged module part continues here.
        if (self.native_quiet_ms > 0 and (self.disk == null or self.disk.?.pending_module == null)) return;
        _ = self.flushSlice(s, .newest_first);
    }

    /// Mirrors `flushSlice`'s pick: would this slice begin staging a module part? A part already
    /// staged (`pending_module`) was admitted when it started, so continuing it is not a new one.
    fn nextSliceStartsModulePart(self: *const HotPrefixCache, order: SliceOrder) bool {
        const d = if (self.disk) |*dd| dd else return false;
        if (d.pending_module != null) return false;
        if (self.finishing_disk) |p| return p.module != null;
        if (order == .newest_first) if (self.pending_disk) |p| return p.module != null;
        if (self.owedEntryIndex(order == .newest_first, false)) |i| return self.entries.items[i].module != null;
        if (self.pending_disk) |p| return p.module != null;
        return false;
    }

    /// The idle loop's flush: one bounded slice to the OLDEST owed session (the next the LRU
    /// drops). Busy retains the file and source; the scheduler should wait before retrying it.
    pub fn flushOwedSlice(self: *HotPrefixCache, s: mlx.mlx_stream) FlushResult {
        const r = self.flushSlice(s, .oldest_quiet) orelse return if (self.disk_dirty) .quiet else .done;
        if (r == .busy) return .busy;
        return if (self.disk_dirty) .progress else .done;
    }

    /// One shutdown slice in the idle loop's order, tallied. The caller saw `diskOwed()`.
    fn shutdownSlice(self: *HotPrefixCache, s: mlx.mlx_stream, t: *ShutdownTally) FlushResult {
        const d = if (self.disk) |*dd| dd else return .done;
        self.disk_dirty = true;
        const before = d.bytes_persisted;
        const r = self.flushSlice(s, .oldest_first) orelse return .done;
        const landed = d.bytes_persisted - before;
        t.bytes += landed;
        switch (r) {
            // A record already covered on disk (a parked snapshot's RAM twin) writes nothing.
            .whole => t.written += @intFromBool(landed > 0 and d.module_context == null),
            .skipped => t.left_declined += @intFromBool(d.store_declined),
            .failed => t.failures += 1,
            // The writer's failure that poisoned it is counted from the writer.
            .owed, .busy, .poisoned => {},
        }
        if (r == .busy) return .busy;
        return if (self.disk_dirty) .progress else .done;
    }

    fn moduleCommittedCount(self: *const HotPrefixCache) u32 {
        const d = if (self.disk) |*dd| dd else return 0;
        var n: u32 = 0;
        for (d.entries.items) |e| {
            if (e.kind == .module and e.module.?.state == .committed) n += 1;
        }
        return n;
    }

    fn moduleUnfinishedCount(self: *const HotPrefixCache) u32 {
        const d = if (self.disk) |*dd| dd else return 0;
        var n: u32 = 0;
        for (d.entries.items) |e| {
            if (e.kind != .module) continue;
            const state = e.module.?.state;
            if (state == .registered or state == .exporting or state == .submitted) n += 1;
        }
        return n;
    }

    fn owedKvCount(self: *const HotPrefixCache) u32 {
        var n = self.owedCount();
        if (self.finishing_disk) |p| n -= @intFromBool(p.module != null);
        if (self.pending_disk) |p| n -= @intFromBool(p.module != null);
        for (self.entries.items) |e| n -= @intFromBool(e.module != null and e.disk_dirty and e.checked_out_by == null);
        return n;
    }

    /// How many records the tier still owes and a slice could write.
    fn owedCount(self: *const HotPrefixCache) u32 {
        var n: u32 = @intFromBool(self.finishing_disk != null) + @intFromBool(self.pending_disk != null);
        for (self.entries.items) |*e| n += @intFromBool(e.disk_dirty and e.checked_out_by == null);
        return n;
    }

    /// Owed entries an in-flight request holds.
    fn checkedOutOwed(self: *const HotPrefixCache) u32 {
        var n: u32 = 0;
        for (self.entries.items) |*e| n += @intFromBool(e.disk_dirty and e.checked_out_by != null);
        return n;
    }

    /// Arm the attached disk tier for this model: SSD-first per `ssdFirstActive`, and on both
    /// arms the background writer, which chunk share rides (it lands files by rename).
    pub fn armDiskTier(self: *HotPrefixCache, config: *const model_mod.ModelConfig) void {
        self.ssd_first = ssdFirstActive(config, self.disk != null, self.ram_enabled);
        const d = if (self.disk) |*dd| dd else return;
        if (d.module_context != null) self.ssd_first = false;
        d.ssd_first = self.ssd_first;
        d.enableBackgroundWriter();
        // Startup sweep of strays + root-wide LRU across sibling fingerprints.
        d.sweepSiblings();
    }

    /// #330 adjacent: when the byte budget is exceeded with the just-updated
    /// entry as the sole survivor, drop its checkpoints (the inherited bytes
    /// the pre-check could not price) instead of evicting it. Reuses the
    /// replace path's interior-thinning rule (keep the first and the newest).
    /// The pre-check guarantees the entry's own KV + this turn's checkpoints
    /// fit, so shedding converges under budget before the list empties in
    /// practice; if it doesn't, the caller's eviction fallback decides.
    /// Merge two OWNED checkpoint lists into one ascending, pos-deduped list
    /// (on a tie the `new` state wins — it is the more recently observed one
    /// at that position), re-apply `ssm_checkpoint_max`, and collapse to ONE
    /// QSA history. Takes ownership of BOTH slices on every path; the caller
    /// must have detached them from whatever owned them.
    ///
    /// The cap is re-applied here because a merged list spans more than one
    /// prefill, so `generate.zig`'s per-prefill cap no longer bounds it — and
    /// NOT oldest-first. Within one prefill oldest-first is fine; across turns
    /// it collapses the survivors onto the end of the prompt, and then a
    /// request that diverges early finds no checkpoint at or below its match
    /// and pays a FULL cold prefill:
    ///     [hot-cache] hybrid miss (no checkpoint <= 16382 of 178509)
    /// That one cost 415 s. Oldest-first is also the expensive choice: a
    /// checkpoint costs roughly a constant plus a term linear in its position,
    /// so it discards the cheap early ones and keeps the large late ones.
    ///
    /// Thin the interior instead, always keeping the first and the newest:
    /// drop whichever checkpoint sits between the closest pair of neighbours,
    /// i.e. the one whose removal widens the coverage gap least. Same count,
    /// spread over the whole prompt, LESS memory. `n` is at most
    /// `ssm_checkpoint_max`, so the quadratic scan is trivial. The selection is
    /// `transformer.ssmCheckpointDropIndex`, shared with every other thinning site.
    fn mergeCheckpointLists(
        self: *HotPrefixCache,
        old: []SSMCheckpoint,
        new: []SSMCheckpoint,
        media_start: ?usize,
        ring_floor: usize,
        tail: ?*const KVCacheSnapshot,
    ) !?[]SSMCheckpoint {
        var merged = std.ArrayList(SSMCheckpoint).empty;
        var i: usize = 0;
        var j: usize = 0;
        var sources_freed = false;
        // Ownership of BOTH slices is ours from the first line, so the error
        // path owes the un-moved tails too — items still sitting in old[i..]
        // / new[j..] plus the two backing slices.
        errdefer {
            for (merged.items) |*c| c.deinit(self.allocator);
            merged.deinit(self.allocator);
            if (!sources_freed) {
                for (old[@min(i, old.len)..]) |*c| c.deinit(self.allocator);
                for (new[@min(j, new.len)..]) |*c| c.deinit(self.allocator);
                self.allocator.free(old);
                self.allocator.free(new);
            }
        }
        while (i < old.len or j < new.len) {
            if (i >= old.len) {
                try merged.append(self.allocator, new[j]);
                j += 1;
            } else if (j >= new.len) {
                try merged.append(self.allocator, old[i]);
                i += 1;
            } else if (old[i].pos < new[j].pos) {
                try merged.append(self.allocator, old[i]);
                i += 1;
            } else if (old[i].pos > new[j].pos) {
                try merged.append(self.allocator, new[j]);
                j += 1;
            } else {
                var dropped = old[i];
                dropped.deinit(self.allocator);
                i += 1;
                try merged.append(self.allocator, new[j]);
                j += 1;
            }
        }
        self.allocator.free(old);
        self.allocator.free(new);
        sources_freed = true;
        // The entry's sliding ring restores nothing below its floor (`ringRestores`) but where its ring tail holds the
        // window: the cap must not thin away the checkpoints it can still reach to keep ones it never will.
        var reachable: usize = 0;
        for (merged.items) |c| {
            var cp = c;
            if (cp.pos < ring_floor and !(tail != null and tailRestores(tail.?, cp.pos, null))) cp.deinit(self.allocator) else {
                merged.items[reachable] = cp;
                reachable += 1;
            }
        }
        merged.shrinkRetainingCapacity(reachable);
        if (reachable == 0) {
            merged.deinit(self.allocator);
            return null;
        }
        // The checkpoint the ring tail restores at is thinned last: without it the tail restores nothing.
        var tail_cp: ?SSMCheckpoint = if (tail) |t| for (merged.items, 0..) |c, k| {
            if (c.pos == t.step) break merged.orderedRemove(k);
        } else null else null;
        defer if (tail_cp) |*c| c.deinit(self.allocator);
        const keep_max = self.ssm_checkpoint_max -| @intFromBool(tail_cp != null);
        while (self.ssm_checkpoint_max > 0 and
            merged.items.len > keep_max)
        {
            // Under three there is no interior to thin; honour the cap by
            // dropping the oldest, which is also the cheapest to redo.
            const drop = transformer_mod.ssmCheckpointDropIndexLowAnchored(
                merged.items,
                self.cp_thin,
                boundaryCheckpointIndex(merged.items, media_start),
                self.ssm_low_anchors,
            );
            var dropped = merged.orderedRemove(drop);
            dropped.deinit(self.allocator);
        }
        if (tail_cp) |c| {
            var at: usize = 0;
            while (at < merged.items.len and merged.items[at].pos < c.pos) at += 1;
            try merged.insert(self.allocator, at, c);
            tail_cp = null;
        }
        const owned = try merged.toOwnedSlice(self.allocator);
        // The inherited latest and this turn's latest both carry the indexer
        // history: keep one.
        keepOnlyLatestQsaHistory(owned);
        return self.takeCpsIfQsaBank(owned);
    }

    fn takeCpsIfQsaBank(self: *HotPrefixCache, cps: []SSMCheckpoint) ?[]SSMCheckpoint {
        if (!self.qsa_history_required) return cps;
        if (checkpointListHasQsaPooled(cps)) return cps;
        for (cps) |*cp| cp.deinit(self.allocator);
        self.allocator.free(cps);
        log.info("  [hot-cache] dropped checkpoints: no QSA indexer bank\n", .{});
        return null;
    }

    fn shortCheckpointInheritanceLimit(self: *const HotPrefixCache, donor_id: u64, restored: RestoredCheckpointProvenance) ?usize {
        if (!self.require_short_checkpoint_provenance) return null;
        // A short restore itself proves the canonical trajectory. A longer restore
        // need not have traversed the short canonical path (and an entry ID can
        // survive replacement while another slot is in flight).
        return if (restored.entry_id != 0 and restored.entry_id == donor_id and
            restored.matched <= @import("../generate/prefill_chunk.zig").QWEN4_CANONICAL_SHORT_CP_MAX)
            restored.matched
        else
            0;
    }

    fn shortCheckpointInheritanceAllowed(pos: usize, limit: ?usize) bool {
        return pos > @import("../generate/prefill_chunk.zig").QWEN4_CANONICAL_SHORT_CP_MAX or
            limit == null or pos <= limit.?;
    }

    /// The resident entry whose checkpoints a commit of `tokens` may inherit:
    /// the key-compatible entry maximizing the highest checkpoint at or below
    /// its shared prefix with `tokens`. Returns that entry's index and the
    /// shared length (the inheritance limit — a checkpoint past it describes
    /// state this prompt never reached).
    ///
    /// Checkpoint inheritance was a property of the REPLACE path — an entry
    /// whose tokens are a strict PREFIX of the new ones. It is really a
    /// property of the TOKENS. A prompt sent twice (an MTP arm then a serial
    /// arm; two clients; any retry) commits two entries that agree on the
    /// whole prompt and diverge in their GENERATED tails, so neither replaces
    /// the other — and the second one, having restored ~everything and
    /// prefilled a ~31-token tail, earns no checkpoint of its own (a restored
    /// tail inside the window forwards as one span, `ssmSnapshotBackoff`). Evict the first and the
    /// prompt is uncacheable: 393k tokens, 560 s of cold prefill, every rung.
    fn bestCheckpointDonor(
        self: *const HotPrefixCache,
        tokens: []const u32,
        has_tools: bool,
        media: []const MediaSpan,
        quant_config: kv_quant.KVQuantConfig,
        restored: RestoredCheckpointProvenance,
    ) ?struct { idx: usize, shared: usize } {
        var best_idx: ?usize = null;
        var best_shared: usize = 0;
        var best_pos: usize = 0;
        for (self.entries.items, 0..) |*e, i| {
            if (e.has_tools != has_tools) continue;
            if (!std.meta.eql(e.quant_config, quant_config)) continue;
            const cps = e.ssm_checkpoints orelse continue;
            const max_shared = @min(e.tokens.len, tokens.len, mediaSharedBound(e.media, media));
            const shared = token_scan.commonPrefixLen(u32, e.tokens[0..max_shared], tokens);
            const highest = highestCheckpointAtOrBelow(cps, shared) orelse continue;
            const short_limit = self.shortCheckpointInheritanceLimit(e.id, restored);
            const cp = if (shortCheckpointInheritanceAllowed(highest.pos, short_limit))
                highest
            else
                highestCheckpointAtOrBelow(cps, @min(shared, short_limit.?)) orelse continue;
            if (cp.pos > best_pos) {
                best_pos = cp.pos;
                best_shared = shared;
                best_idx = i;
            }
        }
        if (best_idx) |idx| return .{ .idx = idx, .shared = best_shared };
        return null;
    }

    /// Refcount-share `src`'s checkpoints with `pos <= limit` into a fresh
    /// ASCENDING slice the caller owns. Newest-first while a budget remains
    /// (the highest position is the most valuable), then re-sorted; `budget`
    /// null means unbounded. Null when nothing qualifies.
    ///
    /// The clones share the donor's buffers, so this costs no GPU memory —
    /// but `current_kv_bytes` bills them again, because the accounting is
    /// per-entry and cannot see the sharing. That over-bills only while BOTH
    /// entries are resident and self-corrects the moment the donor is evicted
    /// (its bill goes, the buffers stay alive under the inheritor). Erring
    /// toward eviction is the safe direction for a hard cap.
    fn cloneCheckpointsUpTo(
        allocator: std.mem.Allocator,
        src: []const SSMCheckpoint,
        limit: usize,
        budget: ?u64,
    ) !?[]SSMCheckpoint {
        return cloneCheckpointsFilteredUpTo(allocator, src, limit, budget, null);
    }

    fn cloneCheckpointsFilteredUpTo(
        allocator: std.mem.Allocator,
        src: []const SSMCheckpoint,
        limit: usize,
        budget: ?u64,
        short_limit: ?usize,
    ) !?[]SSMCheckpoint {
        var out = std.ArrayList(SSMCheckpoint).empty;
        errdefer {
            for (out.items) |*c| c.deinit(allocator);
            out.deinit(allocator);
        }
        var spent: u64 = 0;
        var k = src.len;
        while (k > 0) {
            k -= 1;
            const cp = &src[k];
            if (cp.layers.len == 0) continue;
            if (cp.pos > limit or !shortCheckpointInheritanceAllowed(cp.pos, short_limit)) continue;
            const cost = ssmCheckpointBytes(cp);
            if (budget) |b| {
                if (spent + cost > b) break;
            }
            spent += cost;
            try out.ensureUnusedCapacity(allocator, 1);
            out.appendAssumeCapacity(try transformer_mod.shareSsmCheckpoint(allocator, cp));
        }
        if (out.items.len == 0) {
            out.deinit(allocator);
            return null;
        }
        // Collected newest-first; the list contract is ascending by pos.
        std.mem.reverse(SSMCheckpoint, out.items);
        return try out.toOwnedSlice(allocator);
    }

    fn shedCheckpointsToFit(self: *HotPrefixCache) void {
        if (self.max_kv_bytes == 0 or self.current_kv_bytes <= self.max_kv_bytes) return;
        if (self.entries.items.len == 0) return;
        var newest: *Entry = &self.entries.items[0];
        for (self.entries.items[1..]) |*e| {
            if (e.last_used > newest.last_used) newest = e;
        }
        const cps = newest.ssm_checkpoints orelse return;
        var n = cps.len;
        var shed: usize = 0;
        while (n > 1 and self.current_kv_bytes > self.max_kv_bytes) {
            const drop = transformer_mod.ssmCheckpointDropIndexLowAnchored(
                cps[0..n],
                self.cp_thin,
                boundaryCheckpointIndex(cps[0..n], firstSpanStart(newest.media)),
                self.ssm_low_anchors,
            );
            const freed = ssmCheckpointBytes(&cps[drop]);
            if (checkpointHasQsaPooled(&cps[drop])) {
                if (drop > 0) {
                    sliceQsaHistoryOntoCheckpoint(&cps[drop - 1], &cps[drop], cps[drop - 1].pos, mlx.gpuStream()) catch |err| {
                        log.warn("  [hot-cache] shed dropped the QSA indexer history: {s}\n", .{@errorName(err)});
                    };
                }
            }
            cps[drop].deinit(self.allocator);
            var k = drop;
            while (k + 1 < n) : (k += 1) cps[k] = cps[k + 1];
            n -= 1;
            shed += 1;
            newest.ssm_bytes -|= freed;
            newest.kv_bytes -|= freed;
            self.current_kv_bytes -|= freed;
        }
        if (shed == 0) return;
        // Shrink-in-place realloc cannot practically fail; if it somehow
        // does, the deinit'd tail stubs (pos 0, zero layers) stay in the
        // slice — `highestCheckpointAtOrBelow` skips empty checkpoints and a
        // re-deinit of a stub is a no-op, so they are inert.
        newest.ssm_checkpoints = self.allocator.realloc(cps, n) catch cps;
        if (self.takeCpsIfQsaBank(newest.ssm_checkpoints.?)) |kept| {
            newest.ssm_checkpoints = kept;
            n = kept.len;
        } else {
            const leftover = newest.ssm_bytes;
            newest.ssm_checkpoints = null;
            newest.ssm_bytes = 0;
            newest.kv_bytes -|= leftover;
            self.current_kv_bytes -|= leftover;
            n = 0;
        }
        log.info("  [hot-cache] shed {d} checkpoints to fit the byte budget ({d} kept)\n", .{ shed, n });
    }

    /// Would `next` cap the cache below `current`? 0 is uncapped.
    pub fn budgetShrinks(current: u64, next: u64) bool {
        return next != 0 and (current == 0 or next < current);
    }

    /// Re-clamp the byte budget after the machine's residency changed (a model loaded
    /// or unloaded beside this one). A shrink evicts down to the new cap. Zero removes the cap.
    pub fn setBudget(self: *HotPrefixCache, max_kv_bytes: u64) void {
        if (max_kv_bytes == self.max_kv_bytes) return;
        if (max_kv_bytes >> 20 != self.max_kv_bytes >> 20)
            log.info("  [hot-cache] budget revised {d} -> {d} MB\n", .{ self.max_kv_bytes >> 20, max_kv_bytes >> 20 });
        const shrank = budgetShrinks(self.max_kv_bytes, max_kv_bytes);
        if (shrank and self.squeezed_from == 0) self.squeezed_from = self.max_kv_bytes;
        if (max_kv_bytes == 0 or max_kv_bytes >= self.squeezed_from / 4 * 3) self.squeezed_from = 0;
        const unit_changed = (self.max_kv_bytes == 0) != (max_kv_bytes == 0);
        self.max_kv_bytes = max_kv_bytes;
        self.arc_recent_target = if (unit_changed) self.arcStartTarget() else @min(self.arc_recent_target, self.arcCapacity());
        if (unit_changed) self.arc_cold_floor = 0;
        if (!shrank) return;
        _ = self.evictModuleBytesToFit(max_kv_bytes, "budget revised", null, null);
        self.shedCheckpointsToFit();
        self.logResident();
    }

    /// What a trim to `len` rows will hold: its rows and the checkpoints at or below them, before any shed.
    fn trimmedEntryBytes(len: usize, row_bytes: u64, cps: ?[]const SSMCheckpoint) u64 {
        var bytes = @as(u64, len) *| row_bytes;
        const list = cps orelse return bytes;
        for (list) |*cp| {
            if (cp.pos <= len) bytes +|= ssmCheckpointBytes(cp);
        }
        return bytes;
    }

    /// `evict_before_copy`: evicts until a `copy_bytes` copy fits the budget beside the cache, the entry the commit
    /// replaces (`replace_idx`) last. Returns that entry's index, which an eviction moves, or null once it went too.
    fn roomBeforeCopy(self: *HotPrefixCache, copy_bytes: u64, replace_idx: ?usize, incoming_key: u64) ?usize {
        const target: ?u64 = if (replace_idx) |i| self.entries.items[i].last_used else null;
        var protect = target;
        while (self.current_kv_bytes +| copy_bytes > self.max_kv_bytes) {
            const idx = self.lruIndexExcluding(protect, incoming_key, null) orelse {
                if (protect == null) break;
                protect = null;
                continue;
            };
            self.evictCapacityAt(idx, "byte budget, before the commit copy", null);
        }
        const kept = target orelse return null;
        for (self.entries.items, 0..) |*e, i| {
            if (e.last_used == kept) return i;
        }
        return null;
    }

    fn evictOneForCapacity(self: *HotPrefixCache, reason: []const u8, incoming_key: ?u64, protect: ?u64, arc_incoming: ?ArcList) bool {
        const idx = self.lruIndexExcluding(protect, incoming_key, arc_incoming) orelse return false;
        self.evictCapacityAt(idx, reason, null);
        return true;
    }

    pub fn dropLastRestored(self: *HotPrefixCache) bool {
        var dropped = false;
        if (self.last_restored_disk_id) |id| {
            self.last_restored_disk_id = null;
            if (self.disk) |*d| {
                if (d.poisonId(id, "QSA history check")) dropped = true;
            }
        }
        const used = self.last_restored_used orelse return dropped;
        for (self.entries.items, 0..) |*e, i| {
            if (e.last_used != used) continue;
            self.last_restored_used = null;
            self.evictAt(i, "QSA history check");
            return true;
        }
        self.last_restored_used = null;
        return dropped;
    }

    pub fn dropQsaGapEntry(slot_cache: ?*HotPrefixCache) bool {
        if (slot_cache) |hc| return hc.dropLastRestored();
        return false;
    }

    fn arcCapacity(self: *const HotPrefixCache) u64 {
        return if (self.max_kv_bytes == 0) self.max_entries else self.max_kv_bytes;
    }

    /// Half the capacity, so a burst of new entries before any ghost returns evicts idle reused entries, not its own.
    fn arcStartTarget(self: *const HotPrefixCache) u64 {
        return self.arcCapacity() / 2;
    }

    fn arcCost(self: *const HotPrefixCache, bytes: u64) u64 {
        return if (self.max_kv_bytes == 0) 1 else @max(1, bytes);
    }

    fn arcReadmit(
        self: *HotPrefixCache,
        key: ArcKey,
        prefix_key: u64,
        tokens: []const u32,
        media: []const MediaSpan,
        has_tools: bool,
        quant_config: kv_quant.KVQuantConfig,
        resident_shared: usize,
    ) ?ArcList {
        var counts = [_]u64{ 0, 0 };
        var exact_hit: ?usize = null;
        var prefix_hit: ?usize = null;
        var best_anchor: u32 = 0;
        const can_prefix = media.len == 0 and tokens.len >= ARC_REUSE_MIN_TOKENS;
        for (self.arc_ghosts.items, 0..) |ghost, i| {
            counts[@backingInt(ghost.list)] += 1;
            if (std.meta.eql(ghost.key, key)) {
                exact_hit = i;
                continue;
            }
            if (exact_hit != null or !can_prefix) continue;
            if (ghost.key.workload != key.workload or ghost.key.module != key.module or ghost.prefix_key != prefix_key) continue;
            if (ghost.anchor_len == 0 or ghost.anchor_len > tokens.len or ghost.anchor_len < best_anchor) continue;
            const h = boundary_mod.id(prefix_key, tokens[0..ghost.anchor_len], &.{}, has_tools, quant_config);
            if (h == ghost.anchor_hash) {
                best_anchor = ghost.anchor_len;
                prefix_hit = i;
            }
        }
        const hit = exact_hit orelse prefix_hit orelse return null;
        const ghost = self.arc_ghosts.orderedRemove(hit);
        // A superseded turn whose conversation a resident entry still holds: the entry returns, but it was no miss.
        const covered = if (exact_hit != null) tokens.len else ghost.anchor_len;
        if (covered > 0 and resident_shared >= covered) return ghost.list;
        const list = @backingInt(ghost.list);
        const step = self.arcCost(ghost.bytes) *| @max(1, counts[1 - list] / counts[list]);
        self.arc_recent_target = switch (ghost.list) {
            .recent => @min(self.arcCapacity(), self.arc_recent_target +| step),
            .frequent => self.arc_recent_target -| step,
        };
        self.arc_cold_floor = null;
        return ghost.list;
    }

    fn arcNoteServed(self: *HotPrefixCache, e: *const Entry, len: usize) void {
        if (self.ssd_first or self.max_entries == 0 or !arcEnabled() or e.media.len != 0 or len > e.tokens.len) return;
        while (self.arc_served.items.len >= self.max_entries) _ = self.arc_served.orderedRemove(0);
        self.arc_served.append(self.allocator, .{
            .workload = e.cache_key,
            .module_key = if (e.module) |m| m.prefix_key else null,
            .has_tools = e.has_tools,
            .len = len,
            .hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(e.tokens[0..len])),
        }) catch {};
    }

    /// The longest served prefix `tokens` continues past; every such record is consumed.
    fn arcTakeServed(self: *HotPrefixCache, workload: u64, module_key: ?u64, has_tools: bool, tokens: []const u32) usize {
        var longest: usize = 0;
        var i: usize = 0;
        while (i < self.arc_served.items.len) {
            const r = self.arc_served.items[i];
            if (r.workload == workload and std.meta.eql(r.module_key, module_key) and r.has_tools == has_tools and r.len < tokens.len and
                std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(tokens[0..r.len])) == r.hash)
            {
                longest = @max(longest, r.len);
                _ = self.arc_served.orderedRemove(i);
                continue;
            }
            i += 1;
        }
        return longest;
    }

    fn evictCapacityAt(self: *HotPrefixCache, idx: usize, reason: []const u8, cancellation: ?kv_disk_cache.DiskTier.ModuleCancellation) void {
        if (!self.ssd_first and self.max_entries > 0 and arcEnabled()) {
            if (self.arc_cold_floor) |floor| self.arc_cold_floor = @max(floor, self.arcListCost(.frequent));
            self.recordArcGhost(&self.entries.items[idx]);
        }
        self.evictAtWithCancellation(idx, reason, cancellation);
    }

    fn arcListCost(self: *const HotPrefixCache, list: ArcList) u64 {
        var cost: u64 = 0;
        for (self.entries.items) |*e| {
            if (e.arc_list == list) cost +|= self.arcCost(e.kv_bytes);
        }
        return cost;
    }

    fn recordArcGhost(self: *HotPrefixCache, e: *const Entry) void {
        const prefix_key: u64 = if (e.module) |m| m.prefix_key else 0;
        const key: ArcKey = .{
            .boundary = if (e.module != null) e.boundary else boundary_mod.id(0, e.tokens, e.media, e.has_tools, e.quant_config),
            .workload = e.cache_key,
            .module = e.module != null,
        };
        const anchor_len = arcGhostAnchorLen(e.tokens.len, e.media.len > 0);
        const anchor_hash: u64 = if (anchor_len > 0)
            boundary_mod.id(prefix_key, e.tokens[0..anchor_len], &.{}, e.has_tools, e.quant_config)
        else
            0;
        for (self.arc_ghosts.items, 0..) |ghost, i| {
            if (!std.meta.eql(ghost.key, key)) continue;
            _ = self.arc_ghosts.orderedRemove(i);
            break;
        }
        while (self.arc_ghosts.items.len >= self.max_entries) _ = self.arc_ghosts.orderedRemove(0);
        self.arc_ghosts.append(self.allocator, .{
            .key = key,
            .prefix_key = prefix_key,
            .anchor_len = anchor_len,
            .anchor_hash = anchor_hash,
            .list = e.arc_list,
            .bytes = e.kv_bytes,
        }) catch {};
    }

    /// Entry `id` starts several prompts: it leaves a full cache only as the one used longest ago.
    pub fn holdSharedStart(self: *HotPrefixCache, id: u64) void {
        for (self.entries.items) |*e| if (e.id == id) if (e.module) |*m| {
            m.shared = true;
        };
    }

    fn isSharedStart(e: *const Entry) bool {
        return if (e.module) |m| m.shared else false;
    }

    /// Drops a committed boundary on both tiers: a suspect state must not come back. The entry may have left RAM since,
    /// with its record written or its export still held for the writer, or have been read back under a new id.
    pub fn dropModuleBoundary(self: *HotPrefixCache, b: ModuleBoundary, reason: []const u8) void {
        if (b.disk_id) |id| {
            for ([_]*?PendingDiskFlush{ &self.finishing_disk, &self.pending_disk }) |holder| if (holder.*) |p| if (p.module) |m| {
                if (m.disk_id == id) self.cancelPendingModule(holder, .invalidation);
            };
            if (self.disk) |*d| d.cancelModule(id, .invalidation);
            self.syncModuleLosses();
        }
        var i = self.entries.items.len;
        while (i > 0) {
            i -= 1;
            const e = &self.entries.items[i];
            const m = e.module orelse continue;
            if (e.id == b.entry_id or (b.disk_id != null and m.disk_id == b.disk_id)) self.evictAt(i, reason);
        }
    }

    pub fn evictAt(self: *HotPrefixCache, lru_idx: usize, reason: []const u8) void {
        self.evictAtWithCancellation(lru_idx, reason, null);
    }

    fn evictAtWithCancellation(self: *HotPrefixCache, lru_idx: usize, reason: []const u8, cancellation: ?kv_disk_cache.DiskTier.ModuleCancellation) void {
        // A native record still waiting out its quiet period is written as it leaves RAM.
        const e = &self.entries.items[lru_idx];
        if (self.native_quiet_ms > 0 and e.disk_dirty and e.module == null and e.checked_out_by == null and !self.supersededNative(e))
            self.spillDeclinedToDisk(&e.snapshot, e.tokens, e.has_tools, e.media, e.ssm_checkpoints, if (e.media.len == 0) specCommits(&e.dflash, &e.mtp) else .{});
        // Its request still holds what they share.
        if (e.saved_by) |slot| for (self.entries.items) |*o| if (o.saved_by == null and o.start().mayShare(e.start())) {
            o.saved_by = slot;
        };
        var evicted = self.entries.swapRemove(lru_idx);
        const tokens_len = evicted.tokens.len;
        const kv_mb = @as(f64, @floatFromInt(evicted.kv_bytes)) / (1024.0 * 1024.0);
        const had_ssm = evicted.ssm_checkpoints != null;
        const ssm_mb = @as(f64, @floatFromInt(evicted.ssm_bytes)) / (1024.0 * 1024.0);
        const key = evicted.cache_key;
        const billed = evicted.kv_bytes;
        self.current_kv_bytes -|= billed;
        var live_before: usize = 0;
        _ = mlx.mlx_get_active_memory(&live_before);
        const parked_before = self.parkedBytes();
        self.releaseModuleEntry(&evicted, cancellation);
        var live_after: usize = 0;
        _ = mlx.mlx_get_active_memory(&live_after);
        const freed_live: u64 = @as(u64, live_before) -| @as(u64, live_after);
        self.evicted_billed_bytes +|= billed;
        self.evicted_live_bytes +|= freed_live;
        log.debug("  [hot-cache] eviction ({s}) returned {d} MB live of {d} MB billed, {d} MB parked for the SSD tier; since load {d} of {d} MB\n", .{
            reason,                                      freed_live >> 20,              billed >> 20,
            (self.parkedBytes() -| parked_before) >> 20, self.evicted_live_bytes >> 20, self.evicted_billed_bytes >> 20,
        });
        if (had_ssm) {
            log.info("  [hot-cache] evicted LRU entry ({s}; key={x}; was {d} tokens, {d:.2} MB; ssm {d:.2} MB)\n", .{
                reason, key, tokens_len, kv_mb, ssm_mb,
            });
        } else {
            log.info("  [hot-cache] evicted LRU entry ({s}; key={x}; was {d} tokens, {d:.2} MB)\n", .{
                reason, key, tokens_len, kv_mb,
            });
        }
    }

    /// Bytes the cache currently holds resident. A hint for the connection thread's admission
    /// guard; the decision that matters is made on the inference thread by `evictLruToAdmit`.
    /// Host bytes this cache's SSD writer holds for files not yet written (up to the permit,
    /// ~1 GiB), peaking at a long prefill's chunk boundary. Inference thread only.
    pub fn stagedHostBytes(self: *HotPrefixCache) u64 {
        const d = if (self.disk) |*dd| dd else return 0;
        return d.stagedHostBytes();
    }

    pub fn residentBytes(self: *const HotPrefixCache) u64 {
        var bytes = self.current_kv_bytes;
        if (self.finishing_disk) |p| if (p.module) |m| {
            bytes +|= m.aux_bytes;
        };
        if (self.pending_disk) |p| if (p.module) |m| {
            bytes +|= m.aux_bytes;
        };
        return bytes;
    }

    /// KV, checkpoint and spec bytes the two disk holders keep until their SSD flush lands. `residentBytes` bills a
    /// holder's module state only, so these are in no other figure (they may share buffers with a live slot).
    pub fn parkedBytes(self: *const HotPrefixCache) u64 {
        var bytes: u64 = 0;
        for ([_]*const ?PendingDiskFlush{ &self.finishing_disk, &self.pending_disk }) |holder| {
            const p = if (holder.*) |*h| h else continue;
            bytes += snapshotBytes(&p.snapshot);
            if (p.ssm_cps) |cps| for (cps) |*cp| {
                bytes += ssmCheckpointBytes(cp);
            };
            if (p.dflash) |*d| bytes += specSnapBytes(d);
            if (p.mtp) |*m| bytes += specSnapBytes(m);
        }
        return bytes;
    }

    pub const CheckedOut = struct { entries: u32 = 0, bytes: u64 = 0 };

    /// Entries a slot took by move: out of reach of every match, eviction and flush until that slot commits or ends.
    pub fn checkedOut(self: *const HotPrefixCache) CheckedOut {
        var out: CheckedOut = .{};
        for (self.entries.items) |*e| if (e.checked_out_by != null) {
            out.entries += 1;
            out.bytes += e.kv_bytes;
        };
        return out;
    }

    /// Call when no request is alive. An entry still checked out then has no slot left to commit or drop it and
    /// stays out of every match, eviction and flush for good; says so once per change in their count.
    pub fn noteIdle(self: *HotPrefixCache) void {
        const out = self.checkedOut();
        if (out.entries == self.idle_checked_out) return;
        self.idle_checked_out = out.entries;
        if (out.entries > 0) log.warn("  [hot-cache] {d} entries ({d} MB) are still checked out with no request alive\n", .{ out.entries, out.bytes >> 20 });
    }

    /// Additional host/readback scratch before the next module slice, beyond stagedHostBytes.
    pub fn nextModuleStagingBytes(self: *const HotPrefixCache) u64 {
        const d = if (self.disk) |*dd| dd else return 0;
        if (d.pending_module != null) return 0;
        if (self.finishing_disk) |p| if (p.module) |m| {
            return d.modulePartStagingBytes(m.disk_id orelse return 0);
        };
        if (self.owedEntryIndex(false, true)) |idx| if (self.entries.items[idx].module) |m| {
            return d.modulePartStagingBytes(m.disk_id orelse return 0);
        };
        if (self.pending_disk) |p| if (p.module) |m| {
            return d.modulePartStagingBytes(m.disk_id orelse return 0);
        };
        return 0;
    }

    /// What surely comes back when all entries that can leave do: of those that may share buffers only the largest counts,
    /// and none marked. `all`: as if no request had taken one over.
    pub fn leavingBytes(self: *const HotPrefixCache, all: bool) u64 {
        var bytes: u64 = 0;
        next: for (self.entries.items, 0..) |*e, i| {
            if (e.hold != .none or (!all and e.stays())) continue;
            const own = e.start();
            for (self.entries.items, 0..) |*o, j| {
                const larger = o.kv_bytes > e.kv_bytes or (o.kv_bytes == e.kv_bytes and j < i);
                if (larger and own.mayShare(o.start())) continue :next;
            }
            bytes +|= e.kv_bytes;
        }
        return bytes;
    }

    /// The entry that leaves next for any model's work and when it was last used; an awaited one after all others.
    pub fn leavesNext(self: *const HotPrefixCache) ?struct { idx: usize, used: i64 } {
        const idx = self.lruIndexWithFilter(null, null, false, false, null) orelse self.lastAwaited(null) orelse return null;
        const e = &self.entries.items[idx];
        return .{ .idx = idx, .used = if (e.awaited > 0) std.math.maxInt(i64) - @as(i64, e.awaited) else e.touched_ms };
    }

    /// Only `evictForAdmission`, for this model's own prompt, gives up an SSD write that is owed: the state would be lost.
    pub fn markOwed(self: *HotPrefixCache) void {
        for (self.entries.items) |*e| if (self.entryExportOwed(e)) self.markStays(e.id);
        for ([_]?PendingDiskFlush{ self.finishing_disk, self.pending_disk }) |parked| if (parked) |p| self.markShared(.{ .ids = p.tokens });
    }

    /// Marks what something else that goes on from `o` may hold too.
    pub fn markShared(self: *HotPrefixCache, o: Start) void {
        for (self.entries.items) |*e| if (e.hold == .none and o.mayShare(e.start())) {
            e.hold = .shared;
        };
    }

    pub fn markStays(self: *HotPrefixCache, entry_id: u64) void {
        for (self.entries.items) |*e| if (e.id == entry_id) {
            self.markShared(e.start());
            e.hold = .stays;
        };
    }

    /// Marks what a waiting request would restore, when it shares what the guard goes by (`prefixFingerprint`).
    pub fn markWaiting(self: *HotPrefixCache, l: Lookup) void {
        for (self.waitingMatches(l)) |match| if (match) |m| if (m.shared >= DIGEST_PREFIX_TOKENS) {
            self.markStays(self.entries.items[m.idx].id);
        };
    }

    pub fn clearHolds(self: *HotPrefixCache) void {
        for (self.entries.items) |*e| e.hold = .none;
    }

    /// Bytes an eviction pass can prove it will get back: the residency minus the largest
    /// single entry (a restore pins at most one, and the guard cannot know which).
    pub fn reclaimableBytes(self: *const HotPrefixCache) u64 {
        var largest: u64 = 0;
        // A checked-out entry is neither restorable nor evictable; it comes off the base.
        var checked_out: u64 = 0;
        for (self.entries.items) |*e| {
            if (e.checked_out_by != null) {
                checked_out += e.kv_bytes;
                continue;
            }
            largest = @max(largest, e.kv_bytes);
        }
        return self.residentBytes() -| checked_out -| largest;
    }

    /// One resident entry, reduced to what a connection thread may know about it (it may never
    /// dereference `hot_prefix_cache`). `fingerprint` hashes the first `DIGEST_PREFIX_TOKENS`
    /// ids, the restore floor; a shorter entry can never be pinned and gets no digest.
    pub const EntryDigest = @import("../../../host/gpu_thread/scheduler.zig").HotCacheDigest;

    pub const DIGEST_PREFIX_TOKENS: usize = MIN_CANCELLED_COMMIT_TOKENS;

    /// FNV-1a over the first `DIGEST_PREFIX_TOKENS` ids; null under the restore floor.
    pub fn prefixFingerprint(tokens: []const u32) ?u64 {
        if (tokens.len < DIGEST_PREFIX_TOKENS) return null;
        var h: u64 = 0xcbf29ce484222325;
        for (tokens[0..DIGEST_PREFIX_TOKENS]) |t| {
            h ^= t;
            h *%= 0x100000001b3;
        }
        return h;
    }

    /// Wyhash over a restorable prefix slice so connection threads can verify a digest match.
    pub fn prefixContentHash(tokens: []const u32) u64 {
        return std.hash.Wyhash.hash(0x7072_6566_6978_3634, std.mem.sliceAsBytes(tokens));
    }

    /// Snapshot the resident entries for publication. Caller owns the slice.
    /// `hash_prefixes` is only true when a remote tier is armed, and each entry's hash is memoized by restorable length.
    pub fn digestsAlloc(self: *HotPrefixCache, allocator: std.mem.Allocator, hash_prefixes: bool) ![]EntryDigest {
        var out = std.ArrayList(EntryDigest).empty;
        errdefer out.deinit(allocator);
        for (self.entries.items) |*e| {
            if (e.checked_out_by != null) continue;
            const fp = prefixFingerprint(e.tokens) orelse continue;
            var capped_restorable: u32 = 0;
            var content_hash: u64 = 0;
            if (hash_prefixes) {
                var restorable_n: usize = 0;
                if (e.media.len == 0) {
                    if (e.module) |m| {
                        if (m.tail_from == 0 and m.n <= e.tokens.len) restorable_n = m.n;
                    } else if (self.hybrid) {
                        if (e.ssm_checkpoints) |cps| {
                            for (cps) |cp| {
                                if (cp.layers.len > 0 and cp.pos <= e.tokens.len) {
                                    restorable_n = @max(restorable_n, cp.pos);
                                }
                            }
                        }
                    } else {
                        restorable_n = e.tokens.len;
                    }
                }
                capped_restorable = @intCast(@min(restorable_n, std.math.maxInt(u32)));
                if (capped_restorable >= DIGEST_PREFIX_TOKENS) {
                    if (e.digest_hash_len != capped_restorable) {
                        e.digest_prefix_hash = prefixContentHash(e.tokens[0..capped_restorable]);
                        e.digest_hash_len = capped_restorable;
                    }
                    content_hash = e.digest_prefix_hash;
                }
            }
            try out.append(allocator, .{
                .fingerprint = fp,
                .len = @intCast(@min(e.tokens.len, std.math.maxInt(u32))),
                .kv_bytes = e.kv_bytes,
                .restorable_len = capped_restorable,
                .prefix_hash = content_hash,
                .cache = self,
                .variant = if (e.module) |m| m.binding.variant else 0,
                .has_tools = e.has_tools,
                .quant = e.quant_config,
            });
        }
        return out.toOwnedSlice(allocator);
    }

    /// The connection thread's half of the rule: residency minus the largest entry this prompt
    /// could restore from. The pin condition is the fingerprint match alone (a longer record
    /// still restores, clamped); over-crediting is the unsafe direction.
    pub fn reclaimableFromDigests(
        digests: []const EntryDigest,
        residency: u64,
        prompt_fingerprint: ?u64,
    ) u64 {
        const fp = prompt_fingerprint orelse return residency;
        var pinned: u64 = 0;
        for (digests) |d| {
            if (d.fingerprint == fp) pinned = @max(pinned, d.kv_bytes);
        }
        return residency -| pinned;
    }

    /// `reclaimableBytes` with the prompt in hand: only an entry this prompt could restore from
    /// is unevictable. Conservative on both counts (key filters not applied, the LARGEST match
    /// withheld), so never larger than the truth and never smaller than `reclaimableBytes()`.
    pub fn reclaimableBytesFor(self: *const HotPrefixCache, prompt_tokens: []const u32) u64 {
        var pinned: u64 = 0;
        var checked_out: u64 = 0;
        for (self.entries.items) |*e| {
            if (e.checked_out_by != null) {
                checked_out += e.kv_bytes;
                continue;
            }
            const max_shared = @min(e.tokens.len, prompt_tokens.len);
            const shared = token_scan.commonPrefixLen(u32, e.tokens[0..max_shared], prompt_tokens);
            if (shared < MIN_CANCELLED_COMMIT_TOKENS) continue;
            pinned = @max(pinned, e.kv_bytes);
        }
        return self.residentBytes() -| checked_out -| pinned;
    }

    /// Evict least-recently-used entries until `fits()` says the request fits (#353): a cached
    /// prefix is an optimization, the request is the work. Never evicts the entry this request
    /// restored from; `fits` is re-asked after every eviction.
    /// Smallest eviction whose live/billed ratio is meaningful.
    pub const SHARED_RATIO_MIN_BYTES: u64 = 1 << 20;

    /// An eviction returning less than 1/Nth of what the entry was billed gave the allocator
    /// nothing (refcount-shared with a live cache). A ratio, not a floor: a small exclusive
    /// entry also returns little.
    pub const SHARED_RETURN_DIVISOR: u64 = 4;

    /// A restore is a lien on the whole entry: `KVCache.restore` shares the entire allocation
    /// and `truncate` frees nothing, so a slot that matched 11 tokens of a 524k entry held all
    /// 11.5 GB and the admission pass could not touch it. A restore may not pin an entry that
    /// hands back less than 1/`RESTORE_PIN_RATIO` of what it pins; small entries never reach the test.
    pub const RESTORE_PIN_MIN_BYTES: u64 = 1 << 30;
    pub const RESTORE_PIN_RATIO: usize = 64;

    /// Would restoring `shared` rows from this entry be a lien rather than a hit?
    pub fn restoreWouldPinEntry(kv_bytes: u64, min_bytes: u64, entry_tokens: usize, shared: usize) bool {
        if (kv_bytes < min_bytes) return false;
        if (shared == 0) return true;
        return entry_tokens > shared *| RESTORE_PIN_RATIO;
    }

    pub fn evictLruToAdmit(
        self: *HotPrefixCache,
        seq_tokens: u64,
        ctx: ?*anyopaque,
        fits: *const fn (?*anyopaque) bool,
        protect_restored: bool,
    ) EvictionReport {
        var report = EvictionReport{};
        while (!fits(ctx)) {
            // Accounting bytes are what the entry was billed; live bytes are what the allocator got back.
            const live_before = system.memoryNow().active;
            const acct_before = self.residentBytes();
            const protect = if (protect_restored) self.last_restored_used else null;
            if (!(if (report.shared_stop) self.evictAwaited(protect) else self.evictForAdmission(protect))) break;
            const freed_live: u64 = live_before -| system.memoryNow().active;
            report.entries += 1;
            report.bytes += freed_live;
            const acct_delta = acct_before -| self.residentBytes();
            report.accounted_bytes += acct_delta;
            // Judge only entries big enough for the ratio to mean something.
            if (acct_delta >= SHARED_RATIO_MIN_BYTES and
                freed_live * SHARED_RETURN_DIVISOR < acct_delta)
            {
                // The awaited entries come after this one, and may hold what the request needs.
                report.shared_stop = true;
            }
        }
        report.admitted = fits(ctx);
        if (report.entries > 0) {
            log.info("  [hot-cache] evicted {d} entries ({d} MB live, {d} MB billed) to admit a {d}-token prefill{s}\n", .{
                report.entries,
                report.bytes / (1024 * 1024),
                report.accounted_bytes / (1024 * 1024),
                seq_tokens,
                if (report.shared_stop and !report.admitted) " — stopped: the next entry is shared with a live request" else "",
            });
        }
        return report;
    }

    fn evictForAdmission(self: *HotPrefixCache, protect: ?u64) bool {
        if (self.finishing_disk) |p| if (p.module != null) {
            self.cancelPendingModule(&self.finishing_disk, .memory_pressure);
            return true;
        };
        if (self.pending_disk) |p| if (p.module != null) {
            self.cancelPendingModule(&self.pending_disk, .memory_pressure);
            return true;
        };
        const idx = self.lruIndexWithFilter(protect, null, true, false, null) orelse
            self.lruIndexWithFilter(protect, null, false, false, null) orelse return self.evictAwaited(protect);
        self.evictAtWithCancellation(idx, "admitting a long prefill", .memory_pressure);
        return true;
    }

    fn evictAwaited(self: *HotPrefixCache, protect: ?u64) bool {
        const idx = self.lastAwaited(protect) orelse return false;
        self.evictAtWithCancellation(idx, "admitting a long prefill, a waiting request goes on from it", .memory_pressure);
        return true;
    }

    /// Prefer capacity victims without an active SSD module export.
    fn lruIndexExcluding(self: *const HotPrefixCache, protect: ?u64, incoming_key: ?u64, arc_incoming: ?ArcList) ?usize {
        return self.lruIndexWithFilter(protect, incoming_key, true, true, arc_incoming) orelse
            self.lruIndexWithFilter(protect, incoming_key, false, true, arc_incoming) orelse self.lastAwaited(protect);
    }

    /// The awaited entry to give up once nothing else can go: its request is the last in line.
    fn lastAwaited(self: *const HotPrefixCache, protect: ?u64) ?usize {
        var best: ?usize = null;
        for (self.entries.items, 0..) |*e, i| {
            if (e.awaited == 0 or e.stays() or e.last_used == protect) continue;
            if (best == null or e.awaited > self.entries.items[best.?].awaited) best = i;
        }
        return best;
    }

    /// Select an eviction victim, skipping the protected entry and optionally active SSD exports.
    /// Workload-fair: only entries of the `cache_key` holding the most eligible entries
    /// (`incoming_key` counts as one more) are candidates, so a sweep evicts its own
    /// documents before another workload's conversation. Entries idle past `stale_after_ms` go first, an awaited one never.
    fn lruIndexWithFilter(self: *const HotPrefixCache, protect: ?u64, incoming_key: ?u64, skip_exporting: bool, allow_arc: bool, arc_incoming: ?ArcList) ?usize {
        const i = self.lruVictim(protect, incoming_key, skip_exporting, allow_arc, arc_incoming) orelse return null;
        return self.ownTail(i, protect) orelse i;
    }

    /// The decode-end entry that goes on from prompt boundary `i` and leaves before it: the next turn needs the prompt
    /// when its template renders the answer differently.
    fn ownTail(self: *const HotPrefixCache, i: usize, protect: ?u64) ?usize {
        const boundary = &self.entries.items[i];
        if (boundary.module == null or boundary.module.?.tail_from > 0) return null;
        var best: ?usize = null;
        for (self.entries.items, 0..) |*e, j| {
            const m = e.module orelse continue;
            if (m.tail_from == 0 or e.stays() or e.awaited > 0 or e.last_used == protect) continue;
            if (self.ownBoundary(m.binding, e.tokens, e.media, e.has_tools, e.quant_config, m.tail_from) != boundary.last_used) continue;
            if (best == null or e.last_used < self.entries.items[best.?].last_used) best = j;
        }
        return best;
    }

    fn lruVictim(self: *const HotPrefixCache, protect: ?u64, incoming_key: ?u64, skip_exporting: bool, allow_arc: bool, arc_incoming: ?ArcList) ?usize {
        var best: ?usize = null;
        var best_used: u64 = std.math.maxInt(u64);
        var max_count: usize = 0;
        if (self.stale_after_ms > 0) {
            const now = crt.monotonicMs();
            for (self.entries.items, 0..) |*e, i| {
                if (e.stays() or e.awaited > 0) continue;
                if (skip_exporting and self.entryExportOwed(e)) continue;
                if (protect) |p| if (e.last_used == p) continue;
                if (now - e.touched_ms > self.stale_after_ms and e.last_used < best_used) {
                    best_used = e.last_used;
                    best = i;
                }
            }
            if (best != null) return best;
        }
        // A rung goes before any conversation's tip, so every live conversation keeps its newest
        // checkpoint while rungs remain.
        for (self.entries.items, 0..) |*e, i| {
            if (e.stays() or e.awaited > 0) continue;
            if (skip_exporting and self.entryExportOwed(e)) continue;
            if (protect) |p| if (e.last_used == p) continue;
            if (e.last_used >= best_used or !self.isModuleRung(i)) continue;
            if (e.last_used < best_used) {
                best_used = e.last_used;
                best = i;
            }
        }
        if (best != null) return best;
        const use_arc = allow_arc and !self.ssd_first and arcEnabled();
        var listed = [_]u64{ 0, 0 };
        var arc_best = [_]?usize{ null, null };
        for (self.entries.items, 0..) |*e, i| {
            if (use_arc) listed[@backingInt(e.arc_list)] +|= self.arcCost(e.kv_bytes);
            // Held by a live slot that owns its buffers: evicting it frees nothing.
            if (e.stays() or e.awaited > 0) continue;
            if (skip_exporting and self.entryExportOwed(e)) continue;
            if (protect) |p| {
                if (e.last_used == p) continue;
            }
            var count: usize = if (incoming_key != null and incoming_key.? == e.cache_key) 1 else 0;
            for (self.entries.items) |*o| {
                if (o.stays() or o.awaited > 0 or o.cache_key != e.cache_key) continue;
                if (skip_exporting and self.entryExportOwed(o)) continue;
                if (protect) |p| {
                    if (o.last_used == p) continue;
                }
                count += 1;
            }
            if (count < max_count) continue;
            if (count > max_count) arc_best = .{ null, null };
            if (count > max_count or e.last_used < best_used) {
                max_count = count;
                best_used = e.last_used;
                best = i;
            }
            if (!use_arc or self.evictionOwesDisk(e) or isSharedStart(e)) continue;
            const candidate = &arc_best[@backingInt(e.arc_list)];
            if (candidate.* == null or e.last_used < self.entries.items[candidate.*.?].last_used) candidate.* = i;
        }
        const lru = best orelse return null;
        if (!use_arc or self.evictionOwesDisk(&self.entries.items[lru]) or isSharedStart(&self.entries.items[lru])) return lru;
        const recent = listed[@backingInt(ArcList.recent)];
        const cold_floor = if (self.arc_cold_floor) |floor|
            @min(@max(floor, listed[@backingInt(ArcList.frequent)]), self.arcCapacity())
        else
            0;
        const prefer_recent = recent >= cold_floor and (recent > self.arc_recent_target or
            (recent == self.arc_recent_target and arc_incoming == .frequent));
        const preferred: ArcList = if (prefer_recent) .recent else .frequent;
        const arc = arc_best[@backingInt(preferred)] orelse return lru;
        if (arc == lru) return lru;
        if (self.evictionUncoversNativeDebt(&self.entries.items[lru]) or
            self.evictionUncoversNativeDebt(&self.entries.items[arc])) return lru;
        return arc;
    }

    fn evictionOwesDisk(self: *const HotPrefixCache, e: *const Entry) bool {
        return self.disk != null and e.disk_dirty and e.tokens.len >= kv_disk_cache.MIN_PERSIST_TOKENS;
    }

    // A clean entry can still be the reason another session is skipped by the native quiet flush.
    fn evictionUncoversNativeDebt(self: *const HotPrefixCache, e: *const Entry) bool {
        if (self.native_quiet_ms == 0 or e.module != null) return false;
        const tier = if (self.disk) |*d| d else return false;
        for (self.entries.items) |*older| {
            if (older.module != null or older.media.len != 0 or !self.evictionOwesDisk(older)) continue;
            if (nativeSupersedes(e, older, tier.chunk_tokens)) return true;
        }
        return false;
    }

    fn logResident(self: *const HotPrefixCache) void {
        const mb = @as(f64, @floatFromInt(self.current_kv_bytes)) / (1024.0 * 1024.0);
        if (self.max_kv_bytes == 0) {
            log.info("  [hot-cache] resident={d:.2} MB ({d}/{d} entries)\n", .{ mb, self.entries.items.len, self.max_entries });
        } else {
            const cap_mb = @as(f64, @floatFromInt(self.max_kv_bytes)) / (1024.0 * 1024.0);
            log.info("  [hot-cache] resident={d:.2} / {d:.2} MB ({d}/{d} entries)\n", .{ mb, cap_mb, self.entries.items.len, self.max_entries });
        }
    }

    /// Drop all entries. Called when the cache is suspect (pad-only generation, image-bearing
    /// prompt, tools toggle change).
    pub fn invalidateAll(self: *HotPrefixCache, reason: []const u8) void {
        // Suspect state must die on both tiers.
        self.cancelModuleExports(.invalidation);
        if (self.disk) |*d| d.invalidateAll();
        self.syncModuleLosses();
        self.disk_dirty = false;
        self.arc_recent_target = self.arcStartTarget();
        self.arc_cold_floor = 0;
        self.arc_ghosts.clearRetainingCapacity();
        self.arc_served.clearRetainingCapacity();
        self.dropPendingSnapshots();
        if (self.entries.items.len == 0) return;
        log.info("  [hot-cache] invalidating all {d} entries: {s}\n", .{ self.entries.items.len, reason });
        for (self.entries.items) |*e| {
            freeEntryOwnedState(self.allocator, e);
        }
        self.entries.clearRetainingCapacity();
        self.current_kv_bytes = 0;
    }

    pub fn entryCount(self: *const HotPrefixCache) usize {
        return self.entries.items.len;
    }
};

// ── Tests ──

const testing = std.testing;

/// Token spellings for the respell tests: 7 is a special token, which has none.
const TestSpelling = struct {
    const words = [_]?[]const u8{ "A", " ----", "--------", "--", " ", "------", "B", null, "C" };
    pub fn tokenSpelling(_: TestSpelling, id: u32) ?[]const u8 {
        return if (id < words.len) words[id] else null;
    }
};

fn freeRespelled(r: Respelled) void {
    testing.allocator.free(r.ids);
    testing.allocator.free(r.media);
    if (r.mrope) |m| testing.allocator.free(m);
}

test "respell: a prompt takes the entry's spelling of the bytes they share, to the entry's end" {
    // " ----" "--------" "--" and " " "--------" "------" are the same 15 bytes.
    const entry = [_]u32{ 0, 1, 2, 3, 6 };
    const prompt = [_]u32{ 0, 4, 2, 5, 6, 8 };
    const got = (try respell(testing.allocator, &entry, &prompt, &.{}, null, TestSpelling{})).?;
    defer freeRespelled(got);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 6, 8 }, got.ids);
}

test "respell: two respelled runs in one answer, with plain tokens between them" {
    const entry = [_]u32{ 0, 1, 2, 3, 6, 0, 1, 2, 3, 6 };
    const prompt = [_]u32{ 0, 4, 2, 5, 6, 0, 4, 2, 5, 6, 8 };
    const got = (try respell(testing.allocator, &entry, &prompt, &.{}, null, TestSpelling{})).?;
    defer freeRespelled(got);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 6, 0, 1, 2, 3, 6, 8 }, got.ids);
}

test "respell: an image after a respelled answer moves by the tokens the respelling saved" {
    // 7 7 is an image's placeholder run. The answer " " "------" "------" "--" is " ----" "--------" "--", one token less.
    const entry = [_]u32{ 0, 7, 7, 0, 1, 2, 3, 6 };
    const prompt = [_]u32{ 0, 7, 7, 0, 4, 5, 5, 3, 6, 0, 7, 7, 8 };
    const media = [_]MediaSpan{ .{ .start = 1, .key = 9 }, .{ .start = 10, .key = 11 } };
    const got = (try respell(testing.allocator, &entry, &prompt, &media, null, TestSpelling{})).?;
    defer freeRespelled(got);
    try testing.expectEqualSlices(u32, &.{ 0, 7, 7, 0, 1, 2, 3, 6, 0, 7, 7, 8 }, got.ids);
    try testing.expectEqualSlices(MediaSpan, &.{ .{ .start = 1, .key = 9 }, .{ .start = 9, .key = 11 } }, got.media);
}

test "respell: an M-RoPE prompt's positions are those of the respelled ids" {
    const mrope = @import("../../../sdk/vision/mrope.zig");
    const a = testing.allocator;
    // 9 7 7 7 7 10 is an image; the answer starts where its positions jump, and a second image follows.
    const entry = [_]u32{ 0, 9, 7, 7, 7, 7, 10, 1, 2, 3, 6 };
    const prompt = [_]u32{ 0, 9, 7, 7, 7, 7, 10, 4, 5, 5, 3, 6, 9, 7, 7, 7, 7, 10, 8 };
    const media = [_]MediaSpan{ .{ .start = 2, .key = 9 }, .{ .start = 13, .key = 11 } };
    const grids: [2]mrope.ImageGrid = @splat(.{ .t = 1, .h = 4, .w = 4 });
    var sent = try mrope.getRopeIndex(a, &prompt, &grids, &.{}, 7, 11, 9, 2);
    defer sent.deinit();
    const table = try std.mem.concat(a, i32, &sent.pos);
    defer a.free(table);

    const got = (try respell(a, &entry, &prompt, &media, table, TestSpelling{})).?;
    defer freeRespelled(got);
    var want = try mrope.getRopeIndex(a, got.ids, &grids, &.{}, 7, 11, 9, 2);
    defer want.deinit();
    const n = got.ids.len;
    for (want.pos, 0..) |row, axis| try testing.expectEqualSlices(i32, row, got.mrope.?[axis * n ..][0..n]);
    // The server keeps the decode offset it computed for the prompt as sent.
    try testing.expectEqual(want.delta, sent.delta);
}

test "respell: different bytes, a special token, an identical prompt or an item inside the run leave the prompt" {
    const entry = [_]u32{ 0, 1, 2, 3, 6 };
    try testing.expectEqual(null, try respell(testing.allocator, &entry, &.{ 0, 4, 2, 6 }, &.{}, null, TestSpelling{}));
    try testing.expectEqual(null, try respell(testing.allocator, &.{ 0, 7, 6 }, &.{ 0, 4, 6 }, &.{}, null, TestSpelling{}));
    try testing.expectEqual(null, try respell(testing.allocator, &entry, &.{ 0, 1, 2, 3, 6, 8 }, &.{}, null, TestSpelling{}));
    const inside = [_]MediaSpan{.{ .start = 2, .key = 9 }};
    try testing.expectEqual(null, try respell(testing.allocator, &entry, &.{ 0, 4, 2, 5, 6 }, &inside, null, TestSpelling{}));
}

test "HotPrefixCache: shouldUse gates hybrid by enable_ssm_checkpoints" {
    var cfg = model_mod.ModelConfig{};
    // Plain attention: always allowed.
    try testing.expect(HotPrefixCache.shouldUse(&cfg, false));
    try testing.expect(HotPrefixCache.shouldUse(&cfg, true));
    // Hybrid (lfm2/nemotron_h-style): only with checkpoints enabled.
    cfg.has_hybrid_layers = true;
    try testing.expect(!HotPrefixCache.shouldUse(&cfg, false));
    try testing.expect(HotPrefixCache.shouldUse(&cfg, true));
    // Qwen3.5-style full_attention_interval-marks-hybrid: same gate.
    cfg.has_hybrid_layers = false;
    cfg.full_attention_interval = 4;
    try testing.expect(!HotPrefixCache.shouldUse(&cfg, false));
    try testing.expect(HotPrefixCache.shouldUse(&cfg, true));
}

test "HotPrefixCache: shouldUse rejects a streamed pack's module-owned decode state" {
    // The state lives on the module, NOT in the 0-entry KVCache shell: a snapshot restore would set cache.step
    // without rebuilding it. A served DeepSeek pack says so in its caps (`plugins/deepseek_v4/served_test.zig`).
    var cfg = try model_mod.parseConfigFromJson(testing.allocator, model_mod.dsv41_release_config);
    defer cfg.deinit(testing.allocator);
    try testing.expect(!HotPrefixCache.shouldUse(&cfg, true));
}

test "HotPrefixCache: a RAM twin keeps the retention rules and neither the entries nor the disk tier" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const n = try tmp.dir.realPathFile(io, ".", &buf);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 6, 4096);
    defer hc.deinit();
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..n], "fp-twin", 0, 128);
    hc.ssm_checkpoint_max = 12;
    hc.ssm_low_anchors = 2;
    hc.qsa_history_required = true;
    hc.hybrid = true;
    hc.cp_thin = .min_span_recency;

    var twin = hc.ramTwin();
    defer twin.deinit();
    try testing.expect(twin.disk == null);
    try testing.expect(!twin.ssd_first);
    try testing.expectEqual(@as(usize, 0), twin.entryCount());
    try testing.expectEqual(@as(u32, 6), twin.max_entries);
    try testing.expectEqual(@as(u64, 4096), twin.max_kv_bytes);
    try testing.expectEqual(@as(u32, 12), twin.ssm_checkpoint_max);
    try testing.expectEqual(@as(usize, 2), twin.ssm_low_anchors);
    try testing.expect(twin.qsa_history_required and twin.hybrid);
    try testing.expectEqual(transformer_mod.ThinPolicy.min_span_recency, twin.cp_thin);
    // A cache that keeps nothing in RAM has a twin that keeps nothing either.
    var off = HotPrefixCache.initWithMem(testing.allocator, 0, 0);
    defer off.deinit();
    var off_twin = off.ramTwin();
    defer off_twin.deinit();
    try testing.expect(!off_twin.ram_enabled);
}

test "HotPrefixCache: zero capacity disables RAM retention" {
    var cache = HotPrefixCache.init(testing.allocator, 0);
    defer cache.deinit();
    try testing.expectEqual(@as(u32, 0), cache.max_entries);
    try testing.expect(!cache.ram_enabled);
    try testing.expectEqual(@as(usize, 0), cache.entryCount());
}

test "HotPrefixCache: findBestMatch returns longest shared prefix" {
    var cache = HotPrefixCache.init(testing.allocator, 4);
    defer cache.deinit();

    // Two synthetic entries (snapshots are no-ops on freshly-zero KVCache; we
    // never restore in this unit test, so no GPU work).
    const ids_a = try testing.allocator.dupe(u32, &[_]u32{ 1, 2, 3, 4, 5 });
    const ids_b = try testing.allocator.dupe(u32, &[_]u32{ 1, 2, 3, 9, 9, 9 });
    try cache.entries.append(testing.allocator, .{
        .tokens = ids_a,
        .has_tools = false,
        .snapshot = .{ .entries = try testing.allocator.alloc(transformer_mod.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = transformer_mod.KVQuantConfig.dense },
        .last_used = 1,
        .quant_config = kv_quant.KVQuantConfig.dense,
        .kv_bytes = 0,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });
    try cache.entries.append(testing.allocator, .{
        .tokens = ids_b,
        .has_tools = false,
        .snapshot = .{ .entries = try testing.allocator.alloc(transformer_mod.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = transformer_mod.KVQuantConfig.dense },
        .last_used = 2,
        .quant_config = kv_quant.KVQuantConfig.dense,
        .kv_bytes = 0,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });

    // Looking up [1,2,3,4,5,6] should match entry A (5 shared tokens).
    const lookup_ids = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const m = cache.findBestMatch(&lookup_ids, false, &.{}, kv_quant.KVQuantConfig.dense).?;
    try testing.expectEqual(@as(usize, 0), m.idx);
    try testing.expectEqual(@as(usize, 5), m.shared);

    // Looking up [1,2,3,9,9,9,7] should match entry B (6 shared).
    const lookup_ids2 = [_]u32{ 1, 2, 3, 9, 9, 9, 7 };
    const m2 = cache.findBestMatch(&lookup_ids2, false, &.{}, kv_quant.KVQuantConfig.dense).?;
    try testing.expectEqual(@as(usize, 1), m2.idx);
    try testing.expectEqual(@as(usize, 6), m2.shared);

    // has_tools mismatch returns null.
    try testing.expectEqual(@as(?@TypeOf(m), null), cache.findBestMatch(&lookup_ids, true, &.{}, kv_quant.KVQuantConfig.dense));
    // A media item at row 0 matches only the same pixels, both ways.
    var k7 = [_]MediaSpan{.{ .start = 0, .key = 7 }};
    try testing.expectEqual(@as(?@TypeOf(m), null), cache.findBestMatch(&lookup_ids, false, &k7, kv_quant.KVQuantConfig.dense));
    cache.entries.items[0].media = &k7;
    // Text lookup falls through to entry B (3 shared); the keyed lookup gets A.
    try testing.expectEqual(@as(usize, 1), cache.findBestMatch(&lookup_ids, false, &.{}, kv_quant.KVQuantConfig.dense).?.idx);
    try testing.expectEqual(@as(usize, 0), cache.findBestMatch(&lookup_ids, false, &k7, kv_quant.KVQuantConfig.dense).?.idx);
    cache.entries.items[0].media = &.{};
    // Scheme mismatch returns null — entries are dense, a query for affine
    // 4-bit cannot match (Wave 1.A: cross-scheme cache hits never happen).
    try testing.expectEqual(@as(?@TypeOf(m), null), cache.findBestMatch(&lookup_ids, false, &.{}, kv_quant.KVQuantConfig.affine(4)));
}

test "HotPrefixCache: restore clamps an inflated snapshot to the matched length (gemma mask crash)" {
    // Root cause of the live gemma-4-26B-A4B crash (broadcast_shapes
    // mask 16890 vs KV 16892 at ~16K ctx): a snapshot committed with a KV buffer
    // LONGER than its logical token count — PLD/speculative decode leaves stale
    // draft positions in the buffer past the committed step. When the NEXT prompt
    // matches the entry's ENTIRE token sequence but is longer (a partial hit,
    // effective_matched == e.tokens.len < prompt_ids.len), the old truncate guard
    // `final_len < e.tokens.len` was FALSE, so the restored cache offset kept the
    // inflated snapshot length — drifting ahead of the matched length generation
    // tracks. That drift corrupts RoPE and crashes the sliding-window prefill mask.
    const s = mlx.gpuStream();

    var toks: [67]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 11);
    const logical_len: usize = 64;

    // Source cache: 64 logical tokens, then 2 STALE tokens (offset 66) — the
    // shape a PLD round leaves behind before commit.
    var src = try KVCache.init(testing.allocator, 2);
    defer src.deinit();
    try testFillCache(&src, s, 2, @intCast(logical_len));
    try testFillCache(&src, s, 2, 2); // stale draft tail → offset 66
    try testing.expectEqual(@as(usize, 66), src.step);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    // Commit with the LOGICAL token count (64) — but the snapshot carries 66.
    _ = try hc.commit(&src, toks[0..logical_len], false);

    // Reuse with a prompt that matches all 64 entry tokens but is LONGER (67):
    // effective_matched == e.tokens.len == 64 < prompt_ids.len — the crash path.
    var dst = try KVCache.init(testing.allocator, 2);
    defer dst.deinit();
    var moe_off: usize = 0;
    const res = try hc.lookupAndRestore(&dst, &moe_off, null, s, &toks, false, &.{}, null, null);

    try testing.expect(!res.full_match);
    try testing.expectEqual(@as(usize, 64), res.matched);
    // The invariant: restored cache offset == matched length, NOT the inflated 66.
    try testing.expectEqual(@as(usize, 64), moe_off);
    try testing.expectEqual(@as(usize, 64), dst.step);
    for (dst.entries) |*e| {
        try testing.expect(e.initialized);
        try testing.expectEqual(@as(usize, 64), e.offset); // clamped, not 66
    }
}

test "prefix cache: a sliding ring restores only where it still holds the window behind the match" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var toks: [301]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 11);
    var src = try KVCache.init(testing.allocator, 1);
    defer src.deinit();
    for (0..6) |_| {
        var k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k);
        try mlx.check(mlx.mlx_zeros(&k, &[_]c_int{ 1, 2, 50, 4 }, 4, .bfloat16, s));
        var view = try src.updateSliding(0, k, k, s, 8 + 50 - 1, 8, 24);
        view.deinit();
    }
    try testing.expect(src.entries[0].base > 0);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    _ = try hc.commit(&src, toks[0..300], false);

    // A prompt that leaves the entry early would need rows the ring dropped: a clean miss.
    var early: [120]u32 = undefined;
    @memcpy(early[0..100], toks[0..100]);
    for (early[100..]) |*t| t.* = 7;
    var dst = try KVCache.init(testing.allocator, 1);
    defer dst.deinit();
    var off: usize = 0;
    const miss = try hc.lookupAndRestore(&dst, &off, null, s, &early, false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 0), miss.matched);
    try testing.expect(!dst.entries[0].initialized);

    // A prompt that extends the entry restores it, positions absolute.
    toks[300] = 7;
    const hit = try hc.lookupAndRestore(&dst, &off, null, s, &toks, false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 300), hit.matched);
    try testing.expectEqual(@as(usize, 300), dst.entries[0].offset);
}

test "prefix cache: DFlash assistant context round-trips, clamped to the trunk's matched length" {
    const s = mlx.gpuStream();
    var toks: [64]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 5);

    // Trunk KV for 64 tokens; the assistant context covers the same span but
    // starts at 10 (the committing request was itself a partial cache hit).
    var trunk = try KVCache.init(testing.allocator, 2);
    defer trunk.deinit();
    try testFillCache(&trunk, s, 2, 64);
    var assist = try KVCache.init(testing.allocator, 2);
    defer assist.deinit();
    try testFillCache(&assist, s, 2, 54);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    _ = try hc.commitWithSsm(&trunk, &toks, false, null, .{ .cache = &assist, .base_pos = 10 }, null);
    // The assistant context is billed like SSM state, so the memory cap sees it.
    try testing.expect(hc.entries.items[0].dflash_bytes > 0);
    try testing.expect(hc.entries.items[0].kv_bytes > hc.entries.items[0].dflash_bytes);

    // A shorter prompt that the entry fully covers: the full-match path
    // re-forwards the last token, so the trunk lands at 31 and the assistant
    // context must be clamped to 31-10 = 21 — absLen == matched, or the first
    // round's `dctx.absLen() == anchor_pos` assert fires.
    var dst = try KVCache.init(testing.allocator, 2);
    defer dst.deinit();
    var dfl = try KVCache.init(testing.allocator, 2);
    defer dfl.deinit();
    var moe_off: usize = 0;
    var base: usize = 0;
    const res = try hc.lookupAndRestore(
        &dst,
        &moe_off,
        null,
        s,
        toks[0..32],
        false,
        &.{},
        .{ .cache = &dfl, .base_pos = &base },
        null,
    );
    try testing.expect(res.full_match);
    try testing.expectEqual(@as(usize, 31), res.matched);
    try testing.expectEqual(@as(?usize, 10), res.dflash_base);
    try testing.expectEqual(@as(usize, 10), base);
    try testing.expectEqual(@as(usize, 21), dfl.step);
    try testing.expectEqual(base + dfl.step, res.matched);

    // An entry with no assistant payload leaves the target untouched, and the
    // caller is told so — a blind start is a valid outcome, never a wrong one.
    var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc2.deinit();
    _ = try hc2.commit(&trunk, &toks, false);
    var dst2 = try KVCache.init(testing.allocator, 2);
    defer dst2.deinit();
    var dfl2 = try KVCache.init(testing.allocator, 2);
    defer dfl2.deinit();
    var moe_off2: usize = 0;
    var base2: usize = 7;
    const res2 = try hc2.lookupAndRestore(
        &dst2,
        &moe_off2,
        null,
        s,
        toks[0..32],
        false,
        &.{},
        .{ .cache = &dfl2, .base_pos = &base2 },
        null,
    );
    try testing.expectEqual(@as(usize, 31), res2.matched);
    try testing.expectEqual(@as(?usize, null), res2.dflash_base);
    try testing.expectEqual(@as(usize, 0), dfl2.step);
    try testing.expectEqual(@as(usize, 7), base2); // untouched
}

test "prefix cache: MTP committed history round-trips, clamped; a history ending short is declined" {
    // Same DflashSnap machinery, second Entry field: the head's history is
    // built from trunk hiddens and a restore forwards nothing, so without
    // this every reused prefix drafts blind (~70 -> ~38 tok/s on warm echo,
    // Qwen3.6-27B). Unlike the trunk KV, a history that ends BEFORE the
    // matched cursor cannot be adopted — the missing tail's hiddens are
    // unrecoverable, and a gap right below the generation point is worse
    // than a blind start.
    const s = mlx.gpuStream();
    var toks: [64]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 5);

    var trunk = try KVCache.init(testing.allocator, 2);
    defer trunk.deinit();
    try testFillCache(&trunk, s, 2, 64);
    // Committed history covers 60 of the 64 tokens (the deferred-stash lag).
    var hist = try KVCache.init(testing.allocator, 1);
    defer hist.deinit();
    try testFillCache(&hist, s, 1, 60);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    _ = try hc.commitWithSsm(&trunk, &toks, false, null, null, .{ .cache = &hist, .base_pos = 0 });
    try testing.expect(hc.entries.items[0].mtp_bytes > 0);
    try testing.expect(hc.entries.items[0].kv_bytes > hc.entries.items[0].mtp_bytes);

    // Shorter prompt fully covered by the entry: full-match arm lands the
    // trunk at 31 and the history clamps to 31 (base 0).
    var dst = try KVCache.init(testing.allocator, 2);
    defer dst.deinit();
    var mtp_dst = try KVCache.init(testing.allocator, 1);
    defer mtp_dst.deinit();
    var moe_off: usize = 0;
    var base: usize = 99;
    const res = try hc.lookupAndRestore(&dst, &moe_off, null, s, toks[0..32], false, &.{}, null, .{ .cache = &mtp_dst, .base_pos = &base });
    try testing.expect(res.full_match);
    try testing.expectEqual(@as(usize, 31), res.matched);
    try testing.expectEqual(@as(?usize, 0), res.mtp_base);
    try testing.expectEqual(@as(usize, 0), base);
    try testing.expectEqual(@as(usize, 31), mtp_dst.step);
    try testing.expectEqual(base + mtp_dst.step, res.matched);

    // Full 64-token re-issue: matched 63 > the 60 the history covers →
    // declined, target untouched, caller starts blind.
    var dst2 = try KVCache.init(testing.allocator, 2);
    defer dst2.deinit();
    var mtp2 = try KVCache.init(testing.allocator, 1);
    defer mtp2.deinit();
    var moe2: usize = 0;
    var base2: usize = 7;
    const res2 = try hc.lookupAndRestore(&dst2, &moe2, null, s, &toks, false, &.{}, null, .{ .cache = &mtp2, .base_pos = &base2 });
    try testing.expectEqual(@as(usize, 63), res2.matched);
    try testing.expectEqual(@as(?usize, null), res2.mtp_base);
    try testing.expectEqual(@as(usize, 0), mtp2.step);
    try testing.expectEqual(@as(usize, 7), base2); // untouched
}

fn testWriteCacheLayer(cache: *KVCache, s: mlx.mlx_stream, layer: u32, written: u32, step: u32) !void {
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    const count: f64 = @floatFromInt(step * 8);
    const base: f64 = @floatFromInt(written * 8 + layer * 1_000_000);
    try mlx.check(mlx.mlx_arange(&flat, base, base + count, 1.0, .float32, s));
    var k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k);
    const shape = [_]c_int{ 1, 1, @intCast(step), 8 };
    try mlx.check(mlx.mlx_reshape(&k, flat, &shape, 4, s));
    var view = try cache.update(layer, k, k, s, 0);
    view.deinit();
}

fn testFillCache(cache: *KVCache, s: mlx.mlx_stream, n_layers: u32, tokens: u32) !void {
    var written: u32 = 0;
    while (written < tokens) {
        const step: u32 = @min(64, tokens - written);
        var li: u32 = 0;
        while (li < n_layers) : (li += 1) try testWriteCacheLayer(cache, s, li, written, step);
        written += step;
    }
}

/// Fill a head-shaped cache: one layer at `layer` (the qwen4_exp MTP head's layer is never 0),
/// driven through `qwen4MtpAdvance` as `qwen4MtpForward` drives it.
fn testFillHeadCache(cache: *KVCache, s: mlx.mlx_stream, layer: u32, tokens: u32, seq_offset: *usize) !void {
    var written: u32 = 0;
    while (written < tokens) {
        const step: u32 = @min(64, tokens - written);
        try testWriteCacheLayer(cache, s, layer, written, step);
        @import("../../../plugins/qwen4_exp/mtp.zig").qwen4MtpAdvance(cache, seq_offset, @intCast(step));
        written += step;
    }
}

test "HotPrefixCache: disk-only commit persists the full prefix and retains no RAM entry" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 0, 0);
        try testing.expectEqual(@as(u32, 0), hc.max_entries);
        try testing.expect(!hc.ram_enabled);
        hc.ssd_first = true;
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-disk-only", 0, 128);
        hc.disk.?.ssd_first = true;
        hc.disk.?.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        hc.disk.?.enableBackgroundWriter();
        try testing.expect(hc.disk.?.writer != null);
        defer hc.deinit();

        var cache = try KVCache.init(testing.allocator, 2);
        defer cache.deinit();
        try testFillCache(&cache, s, 2, tokens.len);
        const status = try hc.commit(&cache, &tokens, false);
        try testing.expectEqual(@as(usize, tokens.len), status.disk_only);
        try testing.expectEqual(@as(usize, 0), hc.entryCount());
        try testing.expectEqual(@as(u64, 0), hc.residentBytes());
        try testing.expect(hc.pending_disk != null);

        hc.flushPendingDisk(s);
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    }

    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 0, 0);
        try testing.expectEqual(@as(u32, 0), hc.max_entries);
        try testing.expect(!hc.ram_enabled);
        hc.ssd_first = true;
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-disk-only", 0, 128);
        hc.disk.?.ssd_first = true;
        hc.disk.?.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        hc.disk.?.enableBackgroundWriter();
        try testing.expect(hc.disk.?.writer != null);
        defer hc.deinit();

        var cache = try KVCache.init(testing.allocator, 2);
        defer cache.deinit();
        var moe_offset: usize = 0;
        const restored = try hc.lookupAndRestore(&cache, &moe_offset, null, s, &tokens, false, &.{}, null, null);
        try testing.expect(restored.slot_owned);
        try testing.expectEqual(@as(usize, tokens.len - 1), restored.matched);
        try testing.expectEqual(@as(usize, 0), hc.entryCount());
        try testing.expectEqual(@as(u64, 0), hc.residentBytes());
    }
}

test "HotPrefixCache: arming a disk tier trims other models' roots to its budget, never a held one" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var ids: [600]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(i + 7);
    for ([_][]const u8{ "fp-gone", "fp-loaded" }) |fp| {
        var other = HotPrefixCache.initWithMem(testing.allocator, 1, 0);
        defer other.deinit();
        other.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, fp, 0, 128);
        var cache = try KVCache.init(testing.allocator, 1);
        defer cache.deinit();
        try testFillCache(&cache, s, 1, 600);
        _ = try other.commit(&cache, &ids, false);
        other.flushPendingDisk(s);
    }
    const held = try kv_disk_cache.DiskTier.lockRoot(testing.allocator, io, base, "fp-loaded");
    defer held.close(io);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 1, 0);
    defer hc.deinit();
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-new", 1, 128);
    hc.armDiskTier(&.{ .model_type = "llama" });
    try testing.expect(!hc.ssd_first);
    try testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "fp-gone/e1/meta.json", .{}));
    _ = try tmp.dir.statFile(io, "fp-loaded/e1/meta.json", .{});
}

test "HotPrefixCache: SSD-only, another variant's commit keeps the pending record" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var hc = HotPrefixCache.initWithMem(testing.allocator, 0, 0);
    hc.ssd_first = true;
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-pending-variant", 0, 128);
    hc.disk.?.ssd_first = true;
    hc.disk.?.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    defer hc.deinit();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);
    var ids: [600]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(i + 7);

    _ = try hc.commit(&cache, &ids, false);
    cache.config.variant = 5;
    _ = try hc.commit(&cache, &ids, false);
    for (0..8) |_| hc.flushPendingDisk(s);
    try testing.expectEqual(@as(usize, 2), hc.disk.?.entryCount());
}

test "HotPrefixCache: SSD-only LFM2 conv state survives background flush and restart" {
    const a = testing.allocator;
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path: [512]u8 = undefined;
    const base = path[0..try tmp.dir.realPath(io, &path)];
    var config = model_mod.ModelConfig{ .model_type = "lfm2", .has_hybrid_layers = true };
    try testing.expect(HotPrefixCache.shouldUse(&config, true));
    try testing.expect(ssdFirstActive(&config, true, false));
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*token, i| token.* = @intCast(i + 7);
    for (0..2) |boot| {
        var hc = HotPrefixCache.initWithMem(a, 0, 0);
        hc.ssd_first = true;
        hc.disk = try kv_disk_cache.DiskTier.init(a, io, base, "lfm-conv", 0, 128);
        hc.disk.?.ssd_first = true;
        hc.disk.?.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        hc.disk.?.enableBackgroundWriter();
        defer hc.deinit();
        try testing.expect(hc.disk.?.writer != null);
        var cache = try KVCache.init(a, 3);
        defer cache.deinit();
        if (boot == 0) {
            var written: u32 = 0;
            while (written < tokens.len) : (written += 64) {
                try testWriteCacheLayer(&cache, s, 1, written, @intCast(@min(64, tokens.len - written)));
            }
            var source = pcEmptySsm();
            defer pcFreeHybrid(&source);
            _ = mlx.mlx_array_free(source[0].conv_state);
            source[0].conv_state = pcArange(s, &conv_shape_pc, 300);
            source[0].initialized = true;
            const cps = try a.alloc(SSMCheckpoint, 1);
            cps[0] = try transformer_mod.captureSsmCheckpoint(a, &source, 512, s);
            const status = try hc.commitWithSsm(&cache, &tokens, false, cps, null, null);
            try testing.expectEqual(@as(usize, tokens.len), status.disk_only);
            hc.flushPendingDisk(s);
            hc.disk.?.drainWriter();
            try testing.expectEqual(@as(u64, 0), hc.disk.?.writeErrors());
        } else {
            var restored = pcEmptySsm();
            defer pcFreeHybrid(&restored);
            var offset: usize = 0;
            const hit = try hc.lookupAndRestore(&cache, &offset, &restored, s, &tokens, false, &.{}, null, null);
            try testing.expectEqual(@as(usize, 512), hit.matched);
            try testing.expectEqual(@as(usize, 512), offset);
            try testing.expect(!cache.entries[0].initialized);
            try testing.expect(cache.entries[1].initialized);
            try testing.expectEqual(@as(usize, 512), cache.entries[1].offset);
            try testing.expect(restored[0].initialized);
            try testing.expectEqual(@as(f32, 300), pcSsmVal(restored[0].conv_state, 0, s));
            try testing.expect(restored[0].ssm_state.ctx == null);
        }
        try testing.expectEqual(@as(usize, 0), hc.entryCount());
        try testing.expectEqual(@as(u64, 0), hc.residentBytes());
    }
}

test "HotPrefixCache: disk tier restores across a fresh cache instance (restart shape)" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Session 1: commit through the NORMAL RAM path, then flush to disk
    // (the post-markFinished call the scheduler makes).
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-hc", 0, 128);
        defer hc.deinit();

        var cache = try KVCache.init(testing.allocator, 2);
        defer cache.deinit();
        try testFillCache(&cache, s, 2, 600);
        _ = try hc.commit(&cache, &tokens, false);
        try testing.expect(hc.disk_dirty);
        hc.flushPendingDisk(s);
        try testing.expect(!hc.disk_dirty);
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    }

    // Session 2 ("server restart"): fresh RAM cache, fresh tier over the same
    // root. The lookup must land on the SSD tier and restore the prefix.
    {
        var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-hc", 0, 128);
        defer hc2.deinit();
        try testing.expectEqual(@as(usize, 0), hc2.entryCount()); // RAM empty
        try testing.expectEqual(@as(usize, 1), hc2.disk.?.entryCount());

        var cache2 = try KVCache.init(testing.allocator, 2);
        defer cache2.deinit();
        var moe_off: usize = 0;
        const res = try hc2.lookupAndRestore(&cache2, &moe_off, null, s, &tokens, false, &.{}, null, null);
        // Full match: identical re-issue semantics — truncate to len-1 and
        // re-forward the last token, exactly like a RAM full-match hit.
        try testing.expect(res.full_match);
        try testing.expect(res.slot_owned); // a disk restore's rows are the slot's own
        try testing.expectEqual(@as(usize, 599), res.matched);
        try testing.expectEqual(@as(usize, 599), cache2.step);
        try testing.expectEqual(@as(usize, 599), moe_off);
        for (cache2.entries) |*e| {
            try testing.expect(e.initialized);
            try testing.expectEqual(@as(usize, 599), e.offset);
        }

        // Diverged-tail shape: shares the first 400 tokens, then differs.
        // Restore must land at 400 and leave the tail to prefill.
        var tokens_div: [700]u32 = undefined;
        for (&tokens_div, 0..) |*t, i| t.* = if (i < 400) tokens[i] else @intCast(i + 500_000);
        var cache3 = try KVCache.init(testing.allocator, 2);
        defer cache3.deinit();
        var moe_off3: usize = 0;
        const res3 = try hc2.lookupAndRestore(&cache3, &moe_off3, null, s, &tokens_div, false, &.{}, null, null);
        try testing.expect(!res3.full_match);
        try testing.expect(res3.slot_owned); // a disk restore's rows are the slot's own
        try testing.expectEqual(@as(usize, 400), res3.matched);
        try testing.expectEqual(@as(usize, 400), cache3.step);
        // A diverged short prefix must read ONLY the chunks covering the
        // usable 400 positions (ceil(400/128) = 4), NOT the whole 600-token
        // stored entry (5 chunks). Loading the full entry to serve a short
        // shared prefix makes a diverged "hit" slower than a cold prefill.
        try testing.expectEqual(@as(u32, 4), hc2.disk.?.chunks_loaded_last);
    }
}

test "HotPrefixCache: a native record is written once its conversation goes quiet or leaves RAM, not after every turn" {
    // Bar: inside the quiet period neither the finish nor the idle flush writes; past it the idle flush lands the
    // latest of a conversation's records only; a conversation evicted inside it is written on its way out of RAM.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var hc = HotPrefixCache.initWithMem(testing.allocator, 2, 0);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-hc", 0, 128);
    defer hc.deinit();
    hc.native_quiet_ms = 60_000;
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);
    var a: [600]u32 = undefined;
    var b: [600]u32 = undefined;
    for (&a, &b, 0..) |*x, *y, i| {
        x.* = @intCast(i + 7);
        y.* = @intCast(i + 900_000);
    }

    // Two turns of one conversation: the second re-renders the first's answer (its last 10 tokens differ), so only the
    // second is owed.
    var a2: [600]u32 = undefined;
    for (&a2, 0..) |*x, i| x.* = if (i < 590) a[i] else @intCast(i + 400_000);
    _ = try hc.commit(&cache, &a, false);
    _ = try hc.commit(&cache, &a2, false);
    try testing.expectEqual(@as(usize, 2), hc.entries.items.len);
    hc.flushPendingDisk(s);
    try testing.expectEqual(FlushResult.quiet, hc.flushOwedSlice(s));
    try testing.expectEqual(@as(usize, 0), hc.disk.?.entryCount());

    for (hc.entries.items) |*e| e.touched_ms -= 60_001;
    if (hc.pending_disk) |*p| p.captured_ms -= 60_001;
    var n: usize = 0;
    while (hc.disk_dirty and n < 16) : (n += 1) _ = hc.flushOwedSlice(s);
    try testing.expect(!hc.disk_dirty);
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());

    // Two more conversations push the written one out; a third, still fresh, is written as it leaves RAM.
    _ = try hc.commit(&cache, &b, false);
    var c = b;
    c[0] = 5;
    _ = try hc.commit(&cache, &c, false);
    try testing.expectEqual(FlushResult.quiet, hc.flushOwedSlice(s));
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    var d = b;
    d[0] = 6;
    _ = try hc.commit(&cache, &d, false);
    try testing.expectEqual(@as(usize, 2), hc.disk.?.entryCount());
}

test "HotPrefixCache: a newer record of another variant leaves an owed one its SSD write" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var hc = HotPrefixCache.initWithMem(testing.allocator, 2, 0);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-variant", 0, 128);
    defer hc.deinit();
    hc.native_quiet_ms = 60_000;
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);
    var ids: [600]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(i + 7);

    _ = try hc.commit(&cache, &ids, false);
    cache.config.variant = 5;
    _ = try hc.commit(&cache, &ids, false);
    hc.flushPendingDisk(s);
    for (hc.entries.items) |*e| e.touched_ms -= 60_001;
    if (hc.pending_disk) |*p| p.captured_ms -= 60_001;
    var n: usize = 0;
    while (hc.disk_dirty and n < 16) : (n += 1) _ = hc.flushOwedSlice(s);
    try testing.expectEqual(@as(usize, 2), hc.disk.?.entryCount());
}

test "HotPrefixCache: a disk restore leaves room for the token it re-forwards" {
    // A grow is not in place: an exact-size restore made the first append copy the whole
    // cache, and the prefill guard refused a restored 38k prompt on a 16 GB Mac for it.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    const Grows = &transformer_mod.KVCache.kv_cap_buf_grows;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-room", 0, 128);
        defer hc.deinit();
        var cache = try KVCache.init(testing.allocator, 2);
        defer cache.deinit();
        try testFillCache(&cache, s, 2, 600);
        _ = try hc.commit(&cache, &tokens, false);
        hc.flushPendingDisk(s);
    }
    var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-room", 0, 128);
    defer hc2.deinit();
    var slot = try KVCache.init(testing.allocator, 2);
    defer slot.deinit();
    var moe_off: usize = 0;
    const res = try hc2.lookupAndRestore(&slot, &moe_off, null, s, &tokens, false, &.{}, null, null);
    try testing.expect(res.full_match and res.slot_owned);
    try testing.expect(slot.residentCapacityTokens() > res.matched);
    const g = Grows.*;
    try testFillCache(&slot, s, 2, 1); // the re-forwarded last token
    try testing.expectEqual(@as(usize, 0), Grows.* - g);
}

test "HotPrefixCache: budget decline reports a status, not a silent success" {
    // Every oversized decline from a cancelled prefill
    // logged "[hot-cache] committed N/M" at the scheduler because the
    // decline exits commitWithMediaState via plain return — a 122k agent
    // session looked cached while it cold-prefilled ~95k tokens per retry.
    // The commit contract must be observable: ok / kept_resident / declined.
    const s = mlx.gpuStream();
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 16 * 1024);
    defer hc.deinit();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // 16 KB budget against ~128 B/token rows: even the 256-token commit
    // floor cannot fit, so the candidate must be DECLINED — and the caller
    // must be able to SEE that instead of mistaking it for a commit.
    const st = try hc.commit(&cache, &tokens, false);
    try testing.expect(st == .declined);
    try testing.expectEqual(@as(usize, 0), hc.entryCount());

    // A candidate that fits commits with its effective token length.
    var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc2.deinit();
    var cache2 = try KVCache.init(testing.allocator, 2);
    defer cache2.deinit();
    try testFillCache(&cache2, s, 2, 600);
    const st2 = try hc2.commit(&cache2, &tokens, false);
    try testing.expect(st2 == .ok);
    try testing.expectEqual(@as(usize, 600), st2.ok);
}

test "HotPrefixCache: media spans bound the reusable prefix at the first differing item" {
    const s = mlx.gpuStream();
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    const a = MediaSpan{ .start = 100, .key = 0xA };
    const b = MediaSpan{ .start = 300, .key = 0xB };
    // An item past the committed rows (a cancelled prefill) is not the entry's.
    _ = try hc.commitWithMediaState(&cache, tokens[0..400], false, &.{ a, b, .{ .start = 450, .key = 0xC } }, 0, null, null, null, 400, null);
    try testing.expectEqualSlices(MediaSpan, &.{ a, b }, hc.entries.items[0].media);

    const Case = struct { media: []const MediaSpan, want: usize };
    const cases = [_]Case{
        .{ .media = &.{ a, b }, .want = 400 },
        .{ .media = &.{ a, b, .{ .start = 500, .key = 0xD } }, .want = 400 }, // new item past the entry
        .{ .media = &.{ a, .{ .start = 300, .key = 0xE } }, .want = 300 }, // later item changed
        .{ .media = &.{ .{ .start = 100, .key = 0xE }, b }, .want = 100 }, // earlier item changed
        .{ .media = &.{a}, .want = 300 }, // entry's second item missing
        .{ .media = &.{}, .want = 100 },
    };
    for (cases) |c| {
        var dst = try KVCache.init(testing.allocator, 2);
        defer dst.deinit();
        var moe: usize = 0;
        const res = try hc.lookupAndRestoreWithMedia(&dst, &moe, null, s, &tokens, false, c.media, null, null, null, false);
        try testing.expectEqual(c.want, res.matched);
    }

    // A budget trim keeps the items below the cut.
    var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 32 * 1024);
    defer hc2.deinit();
    var cache2 = try KVCache.init(testing.allocator, 2);
    defer cache2.deinit();
    try testFillCache(&cache2, s, 2, 600);
    const st2 = try hc2.commitWithMediaState(&cache2, &tokens, false, &.{ a, b }, 0, null, null, null, tokens.len, null);
    try testing.expectEqual(@as(usize, 256), st2.ok); // 32 KB / 128 B rows
    try testing.expectEqualSlices(MediaSpan, &.{a}, hc2.entries.items[0].media);
}

test "HotPrefixCache: media request restores the pre-media text prefix from SSD" {
    // The SSD-tier lookup skipped ANY request with a
    // non-zero vision_key (`vision_key != 0 → break :disk`) — a 122k agent
    // session whose LAST turn carries one screenshot never touched the
    // 40 GB of persisted text prefixes, though 99.8% of the prompt is
    // pixel-independent text. Disk entries are text-only by construction
    // (the flush refuses entries with media), so the restore caps at the
    // request's first media row.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Session 1: a text-only conversation commits + flushes to disk.
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-vision-disk", 0, 128);
        defer hc.deinit();
        var cache = try KVCache.init(testing.allocator, 2);
        defer cache.deinit();
        try testFillCache(&cache, s, 2, 600);
        _ = try hc.commit(&cache, &tokens, false);
        hc.flushPendingDisk(s);
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    }

    // Session 2 (RAM empty): an image-bearing request over the same text —
    // the disk tier must serve the shared text prefix, capped at the
    // request's media boundary (400), reading only the covering chunks.
    {
        var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-vision-disk", 0, 128);
        defer hc2.deinit();

        var cache2 = try KVCache.init(testing.allocator, 2);
        defer cache2.deinit();
        var moe: usize = 0;
        const res = try hc2.lookupAndRestoreWithMedia(&cache2, &moe, null, s, &tokens, false, &.{.{ .start = 400, .key = 0xDEAD }}, null, null, null, false);
        try testing.expect(!res.full_match);
        try testing.expectEqual(@as(usize, 400), res.matched);
        try testing.expectEqual(@as(usize, 400), cache2.step);
        try testing.expectEqual(@as(u32, 4), hc2.disk.?.chunks_loaded_last); // ceil(400/128)
    }
}

test "HotPrefixCache: dflash + mtp snapshots survive the SSD tier across a restart" {
    // A disk-tier restore forwards NO trunk layers, so state derived from
    // trunk hiddens (dflash context, MTP history) started EMPTY on every
    // disk hit — multi-turn across a restart drafted blind (the same
    // 92.6% → 66.5% acceptance class the RAM tier fixed). v4 persists both
    // in the entry's spec sidecar and restores them under the RAM tier's
    // exact clamp rule.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Session 1: commit with BOTH spec payloads through the normal RAM path,
    // then flush (the post-markFinished call the scheduler makes).
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-spec-hc", 0, 128);
        defer hc.deinit();

        var trunk = try KVCache.init(testing.allocator, 2);
        defer trunk.deinit();
        try testFillCache(&trunk, s, 2, 600);
        var assist = try KVCache.init(testing.allocator, 2);
        defer assist.deinit();
        try testFillCache(&assist, s, 2, 600);
        var hist = try KVCache.init(testing.allocator, 1);
        defer hist.deinit();
        try testFillCache(&hist, s, 1, 600);

        _ = try hc.commitWithSsm(&trunk, &tokens, false, null, .{ .cache = &assist, .base_pos = 0 }, .{ .cache = &hist, .base_pos = 0 });
        hc.flushPendingDisk(s);
        try testing.expect(!hc.disk_dirty);
        try testing.expect(hc.disk.?.entries.items[0].spec_dflash != null);
        try testing.expect(hc.disk.?.entries.items[0].spec_mtp != null);
    }

    // Session 2 ("server restart"): RAM empty, disk serves the prefix AND
    // both spec snapshots, clamped to the trunk's matched length.
    {
        var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-spec-hc", 0, 128);
        defer hc2.deinit();
        try testing.expectEqual(@as(usize, 0), hc2.entryCount());

        var trunk2 = try KVCache.init(testing.allocator, 2);
        defer trunk2.deinit();
        var dfl = try KVCache.init(testing.allocator, 2);
        defer dfl.deinit();
        var mtp_dst = try KVCache.init(testing.allocator, 1);
        defer mtp_dst.deinit();
        var moe_off: usize = 0;
        var dbase: usize = 99;
        var mbase: usize = 99;
        const res = try hc2.lookupAndRestore(
            &trunk2,
            &moe_off,
            null,
            s,
            &tokens,
            false,
            &.{},
            .{ .cache = &dfl, .base_pos = &dbase },
            .{ .cache = &mtp_dst, .base_pos = &mbase },
        );
        // Full match: identical re-issue → trunk lands at 599; both spec
        // caches clamp to base + step == matched.
        try testing.expect(res.full_match);
        try testing.expectEqual(@as(usize, 599), res.matched);
        try testing.expectEqual(@as(?usize, 0), res.dflash_base);
        try testing.expectEqual(@as(usize, 0), dbase);
        try testing.expectEqual(@as(usize, 599), dfl.step);
        try testing.expectEqual(@as(?usize, 0), res.mtp_base);
        try testing.expectEqual(@as(usize, 599), mtp_dst.step);

        // A geometry the persisted snap doesn't fit starts BLIND, never
        // wrong: a 3-layer dflash target declines.
        var trunk3 = try KVCache.init(testing.allocator, 2);
        defer trunk3.deinit();
        var dfl3 = try KVCache.init(testing.allocator, 3);
        defer dfl3.deinit();
        var moe3: usize = 0;
        var dbase3: usize = 42;
        const res3 = try hc2.lookupAndRestore(
            &trunk3,
            &moe3,
            null,
            s,
            &tokens,
            false,
            &.{},
            .{ .cache = &dfl3, .base_pos = &dbase3 },
            null,
        );
        try testing.expectEqual(@as(usize, 599), res3.matched);
        try testing.expectEqual(@as(?usize, null), res3.dflash_base);
        try testing.expectEqual(@as(usize, 0), dfl3.step);
        try testing.expectEqual(@as(usize, 42), dbase3); // untouched
    }
}

test "HotPrefixCache: an SSD entry that fails to restore is poisoned, not retried" {
    mlx.installErrorHandler();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-bad", 0, 128);
        defer hc.deinit();
        var cache = try KVCache.init(testing.allocator, 2);
        defer cache.deinit();
        try testFillCache(&cache, s, 2, 600);
        _ = try hc.commit(&cache, &tokens, false);
        hc.flushPendingDisk(s);
    }
    // A chunk whose bytes rotted at the same size: the scan's size check passes, the load fails.
    var path_buf: [64]u8 = undefined;
    const chunk = try std.fmt.bufPrint(&path_buf, "fp-bad/e1/c000000.safetensors", .{});
    const st = try tmp.dir.statFile(io, chunk, .{});
    const junk = try testing.allocator.alloc(u8, @intCast(st.size));
    defer testing.allocator.free(junk);
    @memset(junk, 0xff);
    try tmp.dir.writeFile(io, .{ .sub_path = chunk, .data = junk });

    var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-bad", 0, 128);
    defer hc2.deinit();
    const id = hc2.disk.?.entries.items[0].id;
    var cache2 = try KVCache.init(testing.allocator, 2);
    defer cache2.deinit();
    var moe_off: usize = 0;
    const res = try hc2.lookupAndRestore(&cache2, &moe_off, null, s, &tokens, false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 0), res.matched);
    try testing.expect(hc2.disk.?.entryPoisoned(id));
    mlx.dropLatchedErrorUnless(false);
}

test "HotPrefixCache: an SSD restore that runs out of memory keeps the entry" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    for ([_]bool{ false, true }) |hybrid| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = buf[0..try tmp.dir.realPath(io, &buf)];
        {
            var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
            hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-starved", 0, 128);
            defer hc.deinit();
            var cache = try KVCache.init(testing.allocator, 3);
            defer cache.deinit();
            try testFillCache(&cache, s, 3, 600);
            if (hybrid) {
                var ssm = pcBuildHybrid(s, 100.0, 500.0);
                defer pcFreeHybrid(&ssm);
                const cps = try testing.allocator.alloc(SSMCheckpoint, 1);
                cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &ssm, 512, s);
                _ = try hc.commitWithSsm(&cache, &tokens, false, cps, null, null);
            } else _ = try hc.commit(&cache, &tokens, false);
            hc.flushPendingDisk(s);
        }
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-starved", 0, 128);
        defer hc.deinit();
        const id = hc.disk.?.entries.items[0].id;
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        var ssm = pcEmptySsm();
        defer pcFreeHybrid(&ssm);
        const states: ?[]SSMCacheEntry = if (hybrid) &ssm else null;
        var moe_off: usize = 0;
        mlx.armLatchingFaultWithForTest(1, "[metal::malloc] Unable to allocate 8589934592 bytes.");
        const starved = try hc.lookupAndRestore(&cache, &moe_off, states, s, &tokens, false, &.{}, null, null);
        try testing.expect(mlx.latchingFaultFiredForTest());
        try testing.expectEqual(@as(usize, 0), starved.matched);
        try testing.expect(!mlx.errorPending());
        try testing.expect(!hc.disk.?.entryPoisoned(id));
        const retry = try hc.lookupAndRestore(&cache, &moe_off, states, s, &tokens, false, &.{}, null, null);
        try testing.expectEqual(@as(usize, if (hybrid) 512 else 599), retry.matched);
    }
}

test "HotPrefixCache: RAM match at least as long as disk skips the SSD read" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-skip", 0, 128);
    defer hc.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 600);
    _ = try hc.commit(&cache, &tokens, false);
    hc.flushPendingDisk(s);
    const disk_uses_before = hc.disk.?.counter;

    // Same prompt again: the RAM entry covers it fully, so the disk tier's
    // LRU counter must not move (no restore happened).
    var cache2 = try KVCache.init(testing.allocator, 1);
    defer cache2.deinit();
    var moe_off: usize = 0;
    const res = try hc.lookupAndRestore(&cache2, &moe_off, null, s, &tokens, false, &.{}, null, null);
    try testing.expect(res.full_match);
    try testing.expectEqual(disk_uses_before, hc.disk.?.counter);
}

test "HotPrefixCache: invalidation propagates to the disk tier" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-inv", 0, 128);
    defer hc.deinit();

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 600);
    _ = try hc.commit(&cache, &tokens, false);
    hc.flushPendingDisk(s);
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());

    hc.invalidateAll("test poison");
    try testing.expectEqual(@as(usize, 0), hc.entryCount());
    try testing.expectEqual(@as(usize, 0), hc.disk.?.entryCount());
    try testing.expect(!hc.disk_dirty);
}

test "HotPrefixCache: findBestMatch isolates affine 4-bit from affine 8-bit" {
    // Regression for the cross-bit-width hit that crashed SDPA in
    // tests/test_kv_quant_per_request.sh. With Entry.scheme tracking only
    // the `Scheme` enum, `affine(4)` and `affine(8)` both matched as
    // `.affine` and a 4-bit snapshot would be restored into an 8-bit slot
    // → broadcast_shapes (1,H,1,64) vs (1,H,1,32) MLX abort. After moving
    // to a full-`KVQuantConfig` filter, the two are distinct keys and
    // can't alias.
    var cache = HotPrefixCache.init(testing.allocator, 4);
    defer cache.deinit();

    const ids = try testing.allocator.dupe(u32, &[_]u32{ 1, 2, 3, 4, 5 });
    try cache.entries.append(testing.allocator, .{
        .tokens = ids,
        .has_tools = false,
        .snapshot = .{ .entries = try testing.allocator.alloc(transformer_mod.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = kv_quant.KVQuantConfig.affine(4) },
        .last_used = 1,
        .quant_config = kv_quant.KVQuantConfig.affine(4),
        .kv_bytes = 0,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
    });

    const lookup_ids = [_]u32{ 1, 2, 3, 4, 5, 6 };
    // Matching config (affine 4) hits the entry.
    const hit = cache.findBestMatch(&lookup_ids, false, &.{}, kv_quant.KVQuantConfig.affine(4)).?;
    try testing.expectEqual(@as(usize, 0), hit.idx);
    try testing.expectEqual(@as(usize, 5), hit.shared);
    // Same Scheme (.affine) but different bits MUST NOT hit — that's the
    // cross-scheme buffer-layout crash this filter guards against.
    try testing.expectEqual(@as(?@TypeOf(hit), null), cache.findBestMatch(&lookup_ids, false, &.{}, kv_quant.KVQuantConfig.affine(8)));
    // sym_i8 query against an affine entry: also null.
    try testing.expectEqual(@as(?@TypeOf(hit), null), cache.findBestMatch(&lookup_ids, false, &.{}, kv_quant.KVQuantConfig.symI8()));
    // Dense query against an affine entry: also null (existing guarantee).
    try testing.expectEqual(@as(?@TypeOf(hit), null), cache.findBestMatch(&lookup_ids, false, &.{}, kv_quant.KVQuantConfig.dense));
}

// ── Phase 3: two-tier hybrid restore (Qwen 3.5/3.6 GatedDeltaNet) ──

const conv_shape_pc = [_]c_int{ 1, 3, 8 };
const ssm_shape_pc = [_]c_int{ 1, 2, 4, 4 };

fn pcArange(s: mlx.mlx_stream, shape: []const c_int, base: f64) mlx.mlx_array {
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

fn pcSsmVal(arr: mlx.mlx_array, idx: usize, s: mlx.mlx_stream) f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    _ = mlx.mlx_astype(&f, arr, .float32, s);
    _ = mlx.mlx_array_eval(f);
    return mlx.mlx_array_data_float32(f).?[idx];
}

fn pcBuildHybrid(s: mlx.mlx_stream, conv_base: f64, ssm_base: f64) [3]SSMCacheEntry {
    return .{
        .{ .conv_state = pcArange(s, &conv_shape_pc, conv_base), .ssm_state = pcArange(s, &ssm_shape_pc, ssm_base), .initialized = true },
        .{ .conv_state = pcArange(s, &conv_shape_pc, conv_base + 10_000), .ssm_state = mlx.mlx_array_new(), .initialized = true },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
}

fn pcFreeHybrid(e: *[3]SSMCacheEntry) void {
    for (e) |*x| {
        _ = mlx.mlx_array_free(x.conv_state);
        _ = mlx.mlx_array_free(x.ssm_state);
    }
}

fn pcEmptySsm() [3]SSMCacheEntry {
    return .{
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
}

// A new image changes the KV only when its dynamic placeholder rows are
// forwarded. The text prefix before that boundary remains valid even though
// the media hash changes. Hybrid models must restore the last checkpoint at
// or before the boundary, never a later checkpoint whose SSM state has seen
// the old pixels.
test "HotPrefixCache: hybrid lookup reuses only the prefix before changed media" {
    const s = mlx.gpuStream();
    const media_start: usize = 8;
    const cached_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 900, 900, 20, 21 };
    const lookup_tokens = cached_tokens;

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();

    var source_cache = try KVCache.init(testing.allocator, 3);
    defer source_cache.deinit();
    try testFillCache(&source_cache, s, 3, cached_tokens.len);
    var source_ssm = pcBuildHybrid(s, 123.0, 456.0);
    defer pcFreeHybrid(&source_ssm);
    const checkpoints = try testing.allocator.alloc(SSMCheckpoint, 2);
    checkpoints[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &source_ssm, media_start, s);
    checkpoints[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &source_ssm, media_start + 2, s);
    _ = try hc.commitWithMediaState(
        &source_cache,
        &cached_tokens,
        false,
        &.{.{ .start = media_start, .key = 0x1111 }},
        0,
        checkpoints,
        null,
        null,
        cached_tokens.len,
        null,
    );

    var target_cache = try KVCache.init(testing.allocator, 3);
    defer target_cache.deinit();
    var target_ssm = pcEmptySsm();
    defer pcFreeHybrid(&target_ssm);
    var moe_off: usize = 0;
    const result = try hc.lookupAndRestoreWithMedia(
        &target_cache,
        &moe_off,
        &target_ssm,
        s,
        &lookup_tokens,
        false,
        &.{.{ .start = media_start, .key = 0x2222 }},
        null,
        null,
        null,
        false,
    );

    try testing.expectEqual(media_start, result.matched);
    try testing.expectEqual(media_start, target_cache.step);
    try testing.expectEqual(media_start, moe_off);
    try testing.expectEqual(@as(f32, 123.0), pcSsmVal(target_ssm[0].conv_state, 0, s));
}

// A vision turn can move the current image span when the same image becomes
// conversation history. The newest entry then has the longest raw token match
// (ending exactly at the old image boundary), but its first SSM checkpoint can
// sit just AFTER that boundary. An older entry for the same pixels may have a
// slightly shorter token match with a usable checkpoint. Picking by raw token
// match alone turns that recoverable case into a full cold prefill.
test "HotPrefixCache: peekMatchedTokens reads the match without touching the cache" {
    var cache = HotPrefixCache.init(testing.allocator, 4);
    defer cache.deinit();

    const ids_a = try testing.allocator.dupe(u32, &[_]u32{ 1, 2, 3, 4, 5 });
    const ids_b = try testing.allocator.dupe(u32, &[_]u32{ 1, 2, 3, 9, 9, 9 });
    for ([_][]u32{ ids_a, ids_b }, 1..) |ids, used| {
        try cache.entries.append(testing.allocator, .{
            .tokens = ids,
            .has_tools = false,
            .snapshot = .{ .entries = try testing.allocator.alloc(transformer_mod.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = transformer_mod.KVQuantConfig.dense },
            .last_used = @intCast(used),
            .quant_config = kv_quant.KVQuantConfig.dense,
            .kv_bytes = 0,
            .ssm_checkpoints = null,
            .ssm_bytes = 0,
        });
    }
    const dense = kv_quant.KVQuantConfig.dense;

    try testing.expectEqual(@as(usize, 5), cache.peekMatchedTokens(&[_]u32{ 1, 2, 3, 4, 5, 6 }, false, dense, false));
    try testing.expectEqual(@as(usize, 6), cache.peekMatchedTokens(&[_]u32{ 1, 2, 3, 9, 9, 9, 7 }, false, dense, false));
    try testing.expectEqual(@as(usize, 0), cache.peekMatchedTokens(&[_]u32{ 9, 9 }, false, dense, false));
    // A different tool context never restores.
    try testing.expectEqual(@as(usize, 0), cache.peekMatchedTokens(&[_]u32{ 1, 2, 3, 4, 5, 6 }, true, dense, false));
    // A checked-out entry belongs to another slot: it is invisible, and the peek leaves it checked out.
    cache.entries.items[0].checked_out_by = 7;
    try testing.expectEqual(@as(usize, 3), cache.peekMatchedTokens(&[_]u32{ 1, 2, 3, 4, 5, 6 }, false, dense, false));
    try testing.expectEqual(@as(?usize, 7), cache.entries.items[0].checked_out_by);
    try testing.expect(cache.last_restored_used == null);
}

test "HotPrefixCache: peekMatchedTokens agrees with the hybrid lookup on the restorable checkpoint" {
    const s = mlx.gpuStream();
    const older_tokens = [_]u32{ 1, 2, 3, 4, 5, 90, 91, 92, 93, 94 };
    const newer_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 80, 81, 82 };
    const lookup_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 70, 71, 72 };

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();

    var older_cache = try KVCache.init(testing.allocator, 3);
    defer older_cache.deinit();
    try testFillCache(&older_cache, s, 3, older_tokens.len);
    var older_ssm = pcBuildHybrid(s, 100.0, 500.0);
    defer pcFreeHybrid(&older_ssm);
    const older_cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    older_cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &older_ssm, 4, s);
    _ = try hc.commitWithState(&older_cache, &older_tokens, false, &.{}, older_cps, null, null);

    var newer_cache = try KVCache.init(testing.allocator, 3);
    defer newer_cache.deinit();
    try testFillCache(&newer_cache, s, 3, newer_tokens.len);
    var newer_ssm = pcBuildHybrid(s, 300.0, 700.0);
    defer pcFreeHybrid(&newer_ssm);
    const newer_cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    // The raw match with this entry is 7, so a checkpoint at 8 cannot restore it.
    newer_cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &newer_ssm, 8, s);
    _ = try hc.commitWithState(&newer_cache, &newer_tokens, false, &.{}, newer_cps, null, null);

    // The raw match is 7 but only the older entry's checkpoint at 4 can restore: the peek says 4.
    try testing.expectEqual(@as(usize, 4), hc.peekMatchedTokens(&lookup_tokens, false, older_cache.config, true));
}

test "HotPrefixCache: hybrid lookup falls back to the best restorable RAM entry" {
    const s = mlx.gpuStream();
    const media = [_]MediaSpan{.{ .start = 0, .key = 0xdecaf }};
    const older_tokens = [_]u32{ 1, 2, 3, 4, 5, 90, 91, 92, 93, 94 };
    const newer_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 80, 81, 82 };
    const lookup_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 70, 71, 72 };

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();

    var older_cache = try KVCache.init(testing.allocator, 3);
    defer older_cache.deinit();
    try testFillCache(&older_cache, s, 3, older_tokens.len);
    var older_ssm = pcBuildHybrid(s, 100.0, 500.0);
    defer pcFreeHybrid(&older_ssm);
    const older_cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    older_cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &older_ssm, 4, s);
    _ = try hc.commitWithState(&older_cache, &older_tokens, false, &media, older_cps, null, null);

    var newer_cache = try KVCache.init(testing.allocator, 3);
    defer newer_cache.deinit();
    try testFillCache(&newer_cache, s, 3, newer_tokens.len);
    var newer_ssm = pcBuildHybrid(s, 300.0, 700.0);
    defer pcFreeHybrid(&newer_ssm);
    const newer_cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    // The raw match with this entry is 7, so this checkpoint cannot restore it.
    newer_cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &newer_ssm, 8, s);
    _ = try hc.commitWithState(&newer_cache, &newer_tokens, false, &media, newer_cps, null, null);

    var target_cache = try KVCache.init(testing.allocator, 3);
    defer target_cache.deinit();
    var target_ssm = pcEmptySsm();
    defer pcFreeHybrid(&target_ssm);
    var moe_off: usize = 0;
    const result = try hc.lookupAndRestore(
        &target_cache,
        &moe_off,
        &target_ssm,
        s,
        &lookup_tokens,
        false,
        &media,
        null,
        null,
    );

    // The newer 7-token raw match is unusable; the older checkpoint at 4 is
    // still vastly better than a cold prefill and must win the hybrid lookup.
    try testing.expectEqual(@as(usize, 4), result.matched);
    try testing.expectEqual(@as(usize, 4), target_cache.step);
    try testing.expectEqual(@as(usize, 4), moe_off);
    try testing.expectEqual(@as(f32, 100.0), pcSsmVal(target_ssm[0].conv_state, 0, s));
}

// Bar: an image turn commits under the PIXEL key, so the pre-media checkpoints
// it can only get from the text entry must survive that entry's eviction.
test "HotPrefixCache: a text turn after image turns restores the pre-media prefix" {
    const s = mlx.gpuStream();
    const media_start: usize = 12;
    const image_media = [_]MediaSpan{.{ .start = media_start, .key = 0xF00D }};

    // Turn N: the text conversation, with checkpoints spanning the prefix.
    const text_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    // Turn N+1: the same conversation plus an image at `media_start`.
    const image_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 900, 900, 900, 900, 61, 62, 63, 64 };
    // Turn N+2: the image is gone. The token stream still agrees far past the
    // boundary; only the missing item caps the reusable prefix at `media_start`.
    const later_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 900, 900, 900, 900, 61, 62, 71, 72 };

    var hc = HotPrefixCache.initWithMem(testing.allocator, 1, 0);
    defer hc.deinit();

    var text_cache = try KVCache.init(testing.allocator, 3);
    defer text_cache.deinit();
    try testFillCache(&text_cache, s, 3, text_tokens.len);
    var text_ssm = pcBuildHybrid(s, 100.0, 500.0);
    defer pcFreeHybrid(&text_ssm);
    const text_cps = try testing.allocator.alloc(SSMCheckpoint, 3);
    text_cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &text_ssm, 4, s);
    text_cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &text_ssm, 8, s);
    text_cps[2] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &text_ssm, 10, s);
    _ = try hc.commitWithMediaState(&text_cache, &text_tokens, false, &.{}, 0, text_cps, null, null, text_tokens.len, null);

    // The image turn restores the pre-media text prefix (cross-key, capped
    // at the boundary) and prefills the rest.
    var image_cache = try KVCache.init(testing.allocator, 3);
    defer image_cache.deinit();
    var image_ssm = pcEmptySsm();
    defer pcFreeHybrid(&image_ssm);
    var image_off: usize = 0;
    const restored = try hc.lookupAndRestoreWithMedia(
        &image_cache,
        &image_off,
        &image_ssm,
        s,
        &image_tokens,
        false,
        &image_media,
        null,
        null,
        null,
        false,
    );
    try testing.expectEqual(@as(usize, 10), restored.matched);

    // ... and commits under the pixel key. Its OWN prefill only reached
    // positions past the image, so its own checkpoints all sit above the
    // boundary; the count cap evicts the text entry.
    try testFillCache(&image_cache, s, 3, image_tokens.len);
    var image_state = pcBuildHybrid(s, 300.0, 700.0);
    defer pcFreeHybrid(&image_state);
    const image_cps = try testing.allocator.alloc(SSMCheckpoint, 2);
    image_cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &image_state, 16, s);
    image_cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &image_state, 18, s);
    _ = try hc.commitWithMediaState(&image_cache, &image_tokens, false, &image_media, 0, image_cps, null, null, image_tokens.len, null);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());

    // The next text-only turn must still restore the pre-media prefix: the
    // rows below `media_start` are pure text and pixel-independent.
    var later_cache = try KVCache.init(testing.allocator, 3);
    defer later_cache.deinit();
    var later_ssm = pcEmptySsm();
    defer pcFreeHybrid(&later_ssm);
    var later_off: usize = 0;
    const result = try hc.lookupAndRestoreWithMedia(
        &later_cache,
        &later_off,
        &later_ssm,
        s,
        &later_tokens,
        false,
        &.{},
        null,
        null,
        null,
        false,
    );
    try testing.expectEqual(@as(usize, 10), result.matched);
    try testing.expectEqual(@as(usize, 10), later_cache.step);
    try testing.expectEqual(@as(usize, 10), later_off);
    try testing.expectEqual(@as(f32, 100.0), pcSsmVal(later_ssm[0].conv_state, 0, s));
}

// Class guard: no retention policy may thin away the highest checkpoint at or
// below an entry's media boundary.
test "HotPrefixCache: thinning keeps the highest checkpoint below the media boundary" {
    const s = mlx.gpuStream();
    const media_start: usize = 8;

    var tokens: [24]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 1);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 2, 0);
    hc.ssm_checkpoint_max = 3;
    defer hc.deinit();

    var ssm = pcBuildHybrid(s, 100.0, 500.0);
    defer pcFreeHybrid(&ssm);

    var c1 = try KVCache.init(testing.allocator, 3);
    defer c1.deinit();
    try testFillCache(&c1, s, 3, 16);
    const first = try testing.allocator.alloc(SSMCheckpoint, 3);
    for (first, 0..) |*c, i| c.* = try transformer_mod.captureSsmCheckpoint(testing.allocator, &ssm, 2 + i * 2, s);
    _ = try hc.commitWithMediaState(&c1, tokens[0..16], false, &.{.{ .start = media_start, .key = 0xF00D }}, 0, first, null, null, 16, null);

    // The next turn extends the same conversation, so the commit replaces the
    // entry and merges: seven checkpoints thinned down to the cap of three.
    var c2 = try KVCache.init(testing.allocator, 3);
    defer c2.deinit();
    try testFillCache(&c2, s, 3, 24);
    const second = try testing.allocator.alloc(SSMCheckpoint, 4);
    for (second, 0..) |*c, i| c.* = try transformer_mod.captureSsmCheckpoint(testing.allocator, &ssm, 12 + i * 2, s);
    _ = try hc.commitWithMediaState(&c2, &tokens, false, &.{.{ .start = media_start, .key = 0xF00D }}, 0, second, null, null, tokens.len, null);

    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    const kept = hc.entries.items[0].ssm_checkpoints.?;
    try testing.expectEqual(@as(usize, 3), kept.len);
    const boundary_cp = HotPrefixCache.highestCheckpointAtOrBelow(kept, media_start) orelse
        return error.BoundaryCheckpointDropped;
    try testing.expectEqual(@as(usize, 6), boundary_cp.pos);
}

test "HotPrefixCache: hybrid SSM state restores from the SSD tier across a restart" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Session 1: hybrid commit (KV + two SSM checkpoints) through the RAM
    // path, then the post-markFinished flush the scheduler makes.
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-hyb", 0, 128);
        defer hc.deinit();

        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try testFillCache(&cache, s, 3, 600);

        var src256 = pcBuildHybrid(s, 100.0, 500.0);
        defer pcFreeHybrid(&src256);
        var src512 = pcBuildHybrid(s, 300.0, 700.0);
        defer pcFreeHybrid(&src512);
        const cps = try testing.allocator.alloc(SSMCheckpoint, 2);
        cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src256, 256, s);
        cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src512, 512, s);
        // commitWithSsm takes ownership of `cps`.
        _ = try hc.commitWithSsm(&cache, &tokens, false, cps, null, null);
        try testing.expect(hc.disk_dirty);
        hc.flushPendingDisk(s);
        try testing.expect(!hc.disk_dirty);
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    }

    // Session 2 ("restart"): fresh RAM cache + fresh tier over the same root.
    // A hybrid lookup must restore BOTH KV and SSM state from disk at the
    // highest checkpoint ≤ the match.
    {
        var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-hyb", 0, 128);
        defer hc2.deinit();
        try testing.expectEqual(@as(usize, 0), hc2.entryCount());
        try testing.expectEqual(@as(usize, 1), hc2.disk.?.entryCount());

        var cache2 = try KVCache.init(testing.allocator, 3);
        defer cache2.deinit();
        var ssm2 = pcEmptySsm();
        defer pcFreeHybrid(&ssm2);
        var moe_off: usize = 0;
        const res = try hc2.lookupAndRestore(&cache2, &moe_off, &ssm2, s, &tokens, false, &.{}, null, null);
        // Highest checkpoint ≤ 600 is 512 — never a full match on hybrid.
        try testing.expect(!res.full_match);
        try testing.expectEqual(@as(usize, 512), res.matched);
        try testing.expectEqual(@as(usize, 512), cache2.step);
        try testing.expectEqual(@as(usize, 512), moe_off);
        // SSM state at pos 512 installed (conv base 300 / ssm base 700).
        try testing.expect(ssm2[0].initialized);
        try testing.expectEqual(@as(f32, 300.0), pcSsmVal(ssm2[0].conv_state, 0, s));
        try testing.expectEqual(@as(f32, 700.0), pcSsmVal(ssm2[0].ssm_state, 0, s));
        try testing.expect(ssm2[1].ssm_state.ctx == null);
        try testing.expect(!ssm2[2].initialized);

        // Diverged tail: shares the first 400 tokens → clamps to the largest
        // checkpoint ≤ 400, which is 256.
        var tokens_div: [700]u32 = undefined;
        for (&tokens_div, 0..) |*t, i| t.* = if (i < 400) tokens[i] else @intCast(i + 500_000);
        var cache3 = try KVCache.init(testing.allocator, 3);
        defer cache3.deinit();
        var ssm3 = pcEmptySsm();
        defer pcFreeHybrid(&ssm3);
        var moe_off3: usize = 0;
        const res3 = try hc2.lookupAndRestore(&cache3, &moe_off3, &ssm3, s, &tokens_div, false, &.{}, null, null);
        try testing.expect(!res3.full_match);
        try testing.expectEqual(@as(usize, 256), res3.matched);
        try testing.expectEqual(@as(usize, 256), cache3.step);
        try testing.expectEqual(@as(f32, 100.0), pcSsmVal(ssm3[0].conv_state, 0, s));
        try testing.expectEqual(@as(f32, 500.0), pcSsmVal(ssm3[0].ssm_state, 0, s));
    }
}

test "HotPrefixCache: chunk-heavy hybrid flush still lands its SSM checkpoints" {
    // Checkpoints were written AFTER the chunks from the
    // REMAINING per-flush budget — a turn appending ≥ the cap in chunks
    // (cancel-salvage retries: +16 chunks ≈ 544 MB vs a 512 MB cap) left
    // ZERO checkpoint budget every time, and the same-token catch-up path
    // never fires for a growing conversation. Every entry of the Sep-4
    // disk wave landed KV-only: unrestorable, gigabytes of dead chunks.
    // Checkpoints must come off the TOP of the budget, not the bottom.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Session 1: hybrid commit + a flush budget tight enough that the KV
    // chunks alone would consume it (5 chunks ≈ 24 KB each vs a 2-chunk
    // cap) — the exact starvation shape, scaled down.
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-cp-starve", 0, 128);
        defer hc.deinit();
        hc.disk.?.max_flush_bytes = 2 * 128 * 3 * 2 * 8 * 4; // two KV chunks

        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try testFillCache(&cache, s, 3, 600);
        var src = pcBuildHybrid(s, 100.0, 500.0);
        defer pcFreeHybrid(&src);
        const cps = try testing.allocator.alloc(SSMCheckpoint, 2);
        cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s);
        cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 512, s);
        _ = try hc.commitWithSsm(&cache, &tokens, false, cps, null, null);
        hc.flushPendingDisk(s);
    }

    // Session 2 (RAM empty): the hybrid lookup must restore from the disk
    // entry's highest checkpoint ≤ its flushed kv_len (256 of 5 chunks) —
    // not cold-miss on a checkpoint-less entry.
    {
        var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-cp-starve", 0, 128);
        defer hc2.deinit();
        try testing.expectEqual(@as(usize, 1), hc2.disk.?.entryCount());

        var cache2 = try KVCache.init(testing.allocator, 3);
        defer cache2.deinit();
        var ssm2 = pcEmptySsm();
        defer pcFreeHybrid(&ssm2);
        var moe_off: usize = 0;
        const res = try hc2.lookupAndRestore(&cache2, &moe_off, &ssm2, s, &tokens, false, &.{}, null, null);
        try testing.expect(!res.full_match);
        try testing.expectEqual(@as(usize, 256), res.matched);
        try testing.expectEqual(@as(usize, 256), cache2.step);
        try testing.expectEqual(@as(f32, 100.0), pcSsmVal(ssm2[0].conv_state, 0, s));
    }
}

test "HotPrefixCache: under SSD-first a decline rides pending_disk, never a second synchronous spill" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 16 * 1024);
    hc.ssd_first = true;
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-spill-ssdfirst", 0, 128);
    defer hc.deinit();
    const cap_before = hc.disk.?.max_flush_bytes;

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    const st = try hc.commit(&cache, &tokens, false);
    try testing.expect(st == .declined);
    // The capture at commit time is the one record; nothing lands until the flush.
    try testing.expect(hc.pending_disk != null);
    try testing.expectEqual(@as(usize, 0), hc.disk.?.entryCount());
    try testing.expectEqual(cap_before, hc.disk.?.max_flush_bytes);
    hc.flushPendingDisk(s);
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
}

test "HotPrefixCache: a budget-declined candidate spills to the SSD tier" {
    // An oversized decline discarded the cancelled
    // prefill's work entirely — under a 1 GB hot budget a 122k session's
    // 76-82k-token forwarded prefixes were thrown away on every retry
    // while a 40 GB SSD tier sat idle. The decline must OFFER the
    // candidate to the disk tier instead of discarding it.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // A RAM budget too small for even the commit floor forces the decline.
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 16 * 1024);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-spill", 0, 128);
        defer hc.deinit();

        var cache = try KVCache.init(testing.allocator, 2);
        defer cache.deinit();
        try testFillCache(&cache, s, 2, 600);
        const st = try hc.commit(&cache, &tokens, false);
        try testing.expect(st == .declined);
        try testing.expectEqual(@as(usize, 0), hc.entryCount()); // RAM keeps nothing
        // The candidate's work must live on the SSD tier.
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    }

    // The next request (fresh RAM, generous budget) restores from SSD
    // instead of cold-prefilling the whole prefix.
    {
        var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-spill", 0, 128);
        defer hc2.deinit();
        try testing.expectEqual(@as(usize, 0), hc2.entryCount());

        var cache2 = try KVCache.init(testing.allocator, 2);
        defer cache2.deinit();
        var moe: usize = 0;
        const res = try hc2.lookupAndRestore(&cache2, &moe, null, s, &tokens, false, &.{}, null, null);
        try testing.expect(res.full_match);
        try testing.expectEqual(@as(usize, 599), res.matched);
    }
}

test "HotPrefixCache: a budget-declined candidate spills to the SSD tier with its dflash and mtp sidecars" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // A RAM budget below the commit floor declines the candidate, so only the spill writes it.
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 16 * 1024);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-spill-spec", 0, 128);
        defer hc.deinit();

        var trunk = try KVCache.init(testing.allocator, 2);
        defer trunk.deinit();
        try testFillCache(&trunk, s, 2, 600);
        var assist = try KVCache.init(testing.allocator, 2);
        defer assist.deinit();
        try testFillCache(&assist, s, 2, 600);
        var hist = try KVCache.init(testing.allocator, 1);
        defer hist.deinit();
        try testFillCache(&hist, s, 1, 600);

        const st = try hc.commitWithSsm(&trunk, &tokens, false, null, .{ .cache = &assist, .base_pos = 0 }, .{ .cache = &hist, .base_pos = 0 });
        try testing.expect(st == .declined);
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
        try testing.expect(hc.disk.?.entries.items[0].spec_dflash != null);
        try testing.expect(hc.disk.?.entries.items[0].spec_mtp != null);
    }

    // A fresh process restores the prefix and both spec caches from the SSD tier.
    {
        var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-spill-spec", 0, 128);
        defer hc2.deinit();

        var trunk2 = try KVCache.init(testing.allocator, 2);
        defer trunk2.deinit();
        var dfl = try KVCache.init(testing.allocator, 2);
        defer dfl.deinit();
        var mtp_dst = try KVCache.init(testing.allocator, 1);
        defer mtp_dst.deinit();
        var moe_off: usize = 0;
        var dbase: usize = 99;
        var mbase: usize = 99;
        const res = try hc2.lookupAndRestore(&trunk2, &moe_off, null, s, &tokens, false, &.{}, .{ .cache = &dfl, .base_pos = &dbase }, .{ .cache = &mtp_dst, .base_pos = &mbase });
        try testing.expect(res.full_match);
        try testing.expectEqual(@as(usize, 599), res.matched);
        try testing.expectEqual(@as(?usize, 0), res.dflash_base);
        try testing.expectEqual(@as(usize, 599), dfl.step);
        try testing.expectEqual(@as(?usize, 0), res.mtp_base);
        try testing.expectEqual(@as(usize, 599), mtp_dst.step);
    }
}

test "HotPrefixCache: a decline-spill is not bounded by the per-flush byte cap" {
    // The per-flush cap bounds the stall a LIVE next request pays after a
    // response. A decline-spill runs on a request whose client is already
    // gone — capping it (512 MB ≈ 13k tokens banked per
    // retry) stranded most of each retry's work while ~35k tokens were
    // recomputed every time. The spill owes no latency; the tier's byte
    // budget + LRU is the real bound.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 16 * 1024);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-spill-cap", 0, 128);
        defer hc.deinit();
        // A cap of two KV chunks — the exact starvation shape, scaled down.
        hc.disk.?.max_flush_bytes = 2 * 128 * 2 * 2 * 8 * 4;

        var cache = try KVCache.init(testing.allocator, 2);
        defer cache.deinit();
        try testFillCache(&cache, s, 2, 600);
        const st = try hc.commit(&cache, &tokens, false);
        try testing.expect(st == .declined);
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    }

    // The WHOLE candidate must be restorable, not just the cap's worth.
    {
        var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-spill-cap", 0, 128);
        defer hc2.deinit();
        var cache2 = try KVCache.init(testing.allocator, 2);
        defer cache2.deinit();
        var moe: usize = 0;
        const res = try hc2.lookupAndRestore(&cache2, &moe, null, s, &tokens, false, &.{}, null, null);
        try testing.expect(res.full_match);
        try testing.expectEqual(@as(usize, 599), res.matched);
    }
}

test "HotPrefixCache: hybrid disk restore ranks entries by restorable checkpoint, not raw length" {
    // The RAM tier learned this the hard way (#312): a longer raw match
    // whose checkpoints sit past the divergence restores nothing. The disk
    // tier's hybrid arm used bestMatch (ranked by usable length) and then
    // took that ONE entry's checkpoint — an entry with a high usable length
    // but low checkpoints shadowed a shorter entry with a higher
    // restorable position (the growing conversation entry
    // would have shadowed the old entry's cp@51200 with cp@49152).
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    // Entry A: shares 550 tokens with the prompt (longer) but its only
    // checkpoint is at 256. Diverges from the prompt at 550.
    var a_tokens: [600]u32 = undefined;
    for (&a_tokens, 0..) |*t, i| t.* = if (i < 550) @intCast(i + 7) else @intCast(i + 700);
    // Entry B: shares only 512 tokens (shorter) but carries a checkpoint
    // at 512. Diverges from the prompt at 512 — so neither entry is a
    // prefix of the other and the flush cannot merge them.
    var b_tokens: [520]u32 = undefined;
    for (&b_tokens, 0..) |*t, i| t.* = if (i < 512) @intCast(i + 7) else @intCast(i + 900);
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-hyb-rank", 0, 128);
        defer hc.deinit();
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try testFillCache(&cache, s, 3, 600);
        var src = pcBuildHybrid(s, 100.0, 500.0);
        defer pcFreeHybrid(&src);
        const cps_a = try testing.allocator.alloc(SSMCheckpoint, 1);
        cps_a[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s);
        _ = try hc.commitWithSsm(&cache, &a_tokens, false, cps_a, null, null);
        hc.flushPendingDisk(s);
        var cache_b = try KVCache.init(testing.allocator, 3);
        defer cache_b.deinit();
        try testFillCache(&cache_b, s, 3, 600);
        const cps_b = try testing.allocator.alloc(SSMCheckpoint, 1);
        cps_b[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 512, s);
        _ = try hc.commitWithSsm(&cache_b, &b_tokens, false, cps_b, null, null);
        hc.flushPendingDisk(s);
    }

    // RAM empty; the hybrid lookup must restore from B's cp@512, not A's
    // cp@256 — even though A's raw usable length (600) beats B's (512).
    {
        var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-hyb-rank", 0, 128);
        defer hc2.deinit();
        try testing.expectEqual(@as(usize, 2), hc2.disk.?.entryCount());

        var cache2 = try KVCache.init(testing.allocator, 3);
        defer cache2.deinit();
        var ssm2 = pcEmptySsm();
        defer pcFreeHybrid(&ssm2);
        var moe_off: usize = 0;
        const res = try hc2.lookupAndRestore(&cache2, &moe_off, &ssm2, s, &tokens, false, &.{}, null, null);
        try testing.expect(!res.full_match);
        try testing.expect(res.slot_owned); // a hybrid disk restore's rows are the slot's own
        try testing.expectEqual(@as(usize, 512), res.matched);
        try testing.expectEqual(@as(usize, 512), cache2.step);
    }
}

test "HotPrefixCache: a hybrid disk restore leaves a token to forward when a checkpoint sits at the prompt's end (#670)" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    // Stored from a longer prompt, with checkpoints at 256 and 512; the request is its first 512 tokens.
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-hyb-end", 0, 128);
        defer hc.deinit();
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try testFillCache(&cache, s, 3, 600);
        var src = pcBuildHybrid(s, 100.0, 500.0);
        defer pcFreeHybrid(&src);
        const cps = try testing.allocator.alloc(SSMCheckpoint, 2);
        cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s);
        cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 512, s);
        _ = try hc.commitWithSsm(&cache, &tokens, false, cps, null, null);
        hc.flushPendingDisk(s);
    }

    var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-hyb-end", 0, 128);
    defer hc2.deinit();
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var ssm2 = pcEmptySsm();
    defer pcFreeHybrid(&ssm2);
    var moe_off: usize = 0;
    const prompt = tokens[0..512];
    const res = try hc2.lookupAndRestore(&cache2, &moe_off, &ssm2, s, prompt, false, &.{}, null, null);
    try testing.expect(res.matched < prompt.len);
    try testing.expectEqual(@as(usize, 256), res.matched);
}

test "HotPrefixCache: a hybrid disk restore adopts the spec sidecar of the entry it restored" {
    // The trunk verifies, so no wrong token ships — but an MTP history describing another
    // entry's tokens collapses acceptance.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    // A wins the raw match (550) but checkpoints at 256; B matches 512 and checkpoints there.
    var a_tokens: [600]u32 = undefined;
    for (&a_tokens, 0..) |*t, i| t.* = if (i < 550) @intCast(i + 7) else @intCast(i + 700);
    var b_tokens: [520]u32 = undefined;
    for (&b_tokens, 0..) |*t, i| t.* = if (i < 512) @intCast(i + 7) else @intCast(i + 900);
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-hyb-spec", 0, 128);
        defer hc.deinit();
        var src = pcBuildHybrid(s, 100.0, 500.0);
        defer pcFreeHybrid(&src);

        var cache_a = try KVCache.init(testing.allocator, 3);
        defer cache_a.deinit();
        try testFillCache(&cache_a, s, 3, 600);
        var hist_a = try KVCache.init(testing.allocator, 1);
        defer hist_a.deinit();
        try testFillCache(&hist_a, s, 1, 600);
        const cps_a = try testing.allocator.alloc(SSMCheckpoint, 1);
        cps_a[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 256, s);
        _ = try hc.commitWithSsm(&cache_a, &a_tokens, false, cps_a, null, .{ .cache = &hist_a, .base_pos = 100 });
        hc.flushPendingDisk(s);

        var cache_b = try KVCache.init(testing.allocator, 3);
        defer cache_b.deinit();
        try testFillCache(&cache_b, s, 3, 600);
        var hist_b = try KVCache.init(testing.allocator, 1);
        defer hist_b.deinit();
        try testFillCache(&hist_b, s, 1, 520);
        const cps_b = try testing.allocator.alloc(SSMCheckpoint, 1);
        cps_b[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, 512, s);
        _ = try hc.commitWithSsm(&cache_b, &b_tokens, false, cps_b, null, .{ .cache = &hist_b, .base_pos = 0 });
        hc.flushPendingDisk(s);
    }

    var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-hyb-spec", 0, 128);
    defer hc2.deinit();
    try testing.expectEqual(@as(usize, 2), hc2.disk.?.entryCount());
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var ssm2 = pcEmptySsm();
    defer pcFreeHybrid(&ssm2);
    var mtp_dst = try KVCache.init(testing.allocator, 1);
    defer mtp_dst.deinit();
    var moe_off: usize = 0;
    var mbase: usize = 99;
    const res = try hc2.lookupAndRestore(&cache2, &moe_off, &ssm2, s, &tokens, false, &.{}, null, .{ .cache = &mtp_dst, .base_pos = &mbase });
    try testing.expectEqual(@as(usize, 512), res.matched);
    // B's history, not A's (which would adopt at base 100 for 412 rows).
    try testing.expectEqual(@as(?usize, 0), res.mtp_base);
    try testing.expectEqual(@as(usize, 0), mbase);
    try testing.expectEqual(@as(usize, 512), mtp_dst.step);
}

test "HotPrefixCache: hybrid RAM match at least as good as disk skips the SSD read" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-hybskip", 0, 128);
    defer hc.deinit();

    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try testFillCache(&cache, s, 3, 600);
    var src512 = pcBuildHybrid(s, 300.0, 700.0);
    defer pcFreeHybrid(&src512);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src512, 512, s);
    _ = try hc.commitWithSsm(&cache, &tokens, false, cps, null, null);
    hc.flushPendingDisk(s);
    const disk_uses_before = hc.disk.?.counter;

    // Same prompt again: the RAM entry's checkpoint at 512 ties the disk's, so
    // the disk advantage gate fails and the SSD read is skipped (counter
    // unchanged) — the RAM path serves the restore.
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var ssm2 = pcEmptySsm();
    defer pcFreeHybrid(&ssm2);
    var moe_off: usize = 0;
    const res = try hc.lookupAndRestore(&cache2, &moe_off, &ssm2, s, &tokens, false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 512), res.matched);
    try testing.expectEqual(disk_uses_before, hc.disk.?.counter);
    // RAM restore installed the SSM state just the same.
    try testing.expectEqual(@as(f32, 300.0), pcSsmVal(ssm2[0].conv_state, 0, s));
}

// Regression: an entry that is EXTENDED in place must not accumulate SSM
// checkpoints without bound, and bounding them must not collapse the survivors
// onto the end of the prompt. `generate.zig` caps what a single prefill
// captures, but the replace path merges the previous entry's checkpoints with
// this turn's, and nothing re-applied a cap to the merged list — so an agent
// conversation gained one checkpoint per turn forever. Observed on
// Qwen3.8-Flash-Next (36 GDN layers): 31237 MB of SSM state in ONE entry under
// `--ssm-checkpoint-max 8`, which starved the prompt-admission check.
//
// Capping oldest-first fixes the size but leaves every survivor near the end,
// and a request diverging earlier then pays a full cold prefill
// ("hybrid miss (no checkpoint <= 16382 of 178509)", 415 s). So the cap thins
// the interior and keeps a spread.
test "HotPrefixCache: replace path bounds SSM checkpoints and keeps them spread" {
    const s = mlx.gpuStream();

    var tokens: [900]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 3);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.ssm_checkpoint_max = 4;
    defer hc.deinit();

    var srcs: [8][3]SSMCacheEntry = undefined;
    for (&srcs, 0..) |*e, i| {
        const f: f64 = @floatFromInt(i + 1);
        e.* = pcBuildHybrid(s, 100.0 * f, 500.0 * f);
    }
    defer {
        for (&srcs) |*e| pcFreeHybrid(e);
    }

    // Turn 1: four checkpoints at 100..400 over a 450-token prefix.
    var c1 = try KVCache.init(testing.allocator, 3);
    defer c1.deinit();
    try testFillCache(&c1, s, 3, 450);
    const cps1 = try testing.allocator.alloc(SSMCheckpoint, 4);
    for (cps1, 0..) |*c, i| {
        c.* = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[i], (i + 1) * 100, s);
    }
    _ = try hc.commitWithSsm(&c1, tokens[0..450], false, cps1, null, null);
    try testing.expectEqual(@as(usize, 4), hc.entries.items[0].ssm_checkpoints.?.len);

    // Turn 2 extends that exact prefix and brings four more at 500..800.
    // Merged that is eight against a cap of four.
    var c2 = try KVCache.init(testing.allocator, 3);
    defer c2.deinit();
    try testFillCache(&c2, s, 3, 900);
    const cps2 = try testing.allocator.alloc(SSMCheckpoint, 4);
    for (cps2, 0..) |*c, i| {
        c.* = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[i + 4], (i + 5) * 100, s);
    }
    _ = try hc.commitWithSsm(&c2, tokens[0..900], false, cps2, null, null);

    // Extended, not appended: still one entry, and the cap holds.
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    const kept = hc.entries.items[0].ssm_checkpoints.?;
    try testing.expectEqual(@as(usize, 4), kept.len);

    // The first and the newest always survive, the interior is thinned to keep
    // coverage. Oldest-first would have left 500/600/700/800, and a request
    // matching at 150 would then have nothing at or below it to restore from.
    try testing.expectEqual(@as(usize, 100), kept[0].pos);
    try testing.expectEqual(@as(usize, 300), kept[1].pos);
    try testing.expectEqual(@as(usize, 500), kept[2].pos);
    try testing.expectEqual(@as(usize, 800), kept[3].pos);
}

// Bar: on a sliding ring the cap keeps the checkpoints the ring can still restore, so a turn that leaves the entry
// inside its last answer restores at that answer's prompt end instead of cold-prefilling the whole prompt.
test "HotPrefixCache: a sliding entry's checkpoint cap keeps what its ring can restore" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var toks: [400]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 11);
    var srcs: [6][3]SSMCacheEntry = undefined;
    for (&srcs, 0..) |*e, i| {
        const f: f64 = @floatFromInt(i + 1);
        e.* = pcBuildHybrid(s, 100.0 * f, 500.0 * f);
    }
    defer for (&srcs) |*e| pcFreeHybrid(e);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.ssm_checkpoint_max = 4;

    // An 8-row window over a ring that keeps 24 rows, written 50 rows at a time.
    const Fill = struct {
        fn blocks(c: *KVCache, st: mlx.mlx_stream, n: usize) !void {
            for (0..n) |_| {
                var k = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(k);
                try mlx.check(mlx.mlx_zeros(&k, &[_]c_int{ 1, 2, 50, 4 }, 4, .bfloat16, st));
                var view = try c.updateSliding(0, k, k, st, 8 + 50 - 1, 8, 24);
                view.deinit();
            }
        }
    };
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try Fill.blocks(&cache, s, 6);
    const cps1 = try testing.allocator.alloc(SSMCheckpoint, 3);
    for (cps1, 0..) |*c, i| c.* = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[i], 50 + i * 90, s);
    _ = try hc.commitWithSsm(&cache, toks[0..300], false, cps1, null, null);

    // The next turn extends it to 400, with checkpoints at its prompt's end and its answer's.
    try Fill.blocks(&cache, s, 2);
    var snap = try cache.snapshot();
    const floor = snap.ringFloor();
    snap.deinit();
    try testing.expect(floor > 230 and floor <= 390);
    const cps2 = try testing.allocator.alloc(SSMCheckpoint, 2);
    cps2[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[4], 390, s);
    cps2[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[5], 398, s);
    _ = try hc.commitWithSsm(&cache, toks[0..400], false, cps2, null, null);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());

    // A prompt that leaves the entry inside the answer restores at the answer's prompt end.
    var next = toks;
    for (next[395..]) |*t| t.* = 7;
    var target_cache = try KVCache.init(testing.allocator, 1);
    defer target_cache.deinit();
    var target_ssm = pcEmptySsm();
    defer pcFreeHybrid(&target_ssm);
    var moe_off: usize = 0;
    const r = try hc.lookupAndRestore(&target_cache, &moe_off, &target_ssm, s, &next, false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 390), r.matched);
}

/// An 8-row window over a ring that keeps 64 rows, written 50 rows at a time; a row holds its own position.
fn pcFillRing(c: *KVCache, st: mlx.mlx_stream, from: usize, n: usize) !void {
    for (0..n) |b| {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        const lo: f64 = @floatFromInt(from + b * 50);
        try mlx.check(mlx.mlx_arange(&flat, lo, lo + 50, 1.0, .float32, st));
        var k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k);
        try mlx.check(mlx.mlx_reshape(&k, flat, &[_]c_int{ 1, 1, 50, 1 }, 4, st));
        var view = try c.updateSliding(0, k, k, st, 8 + 50 - 1, 8, 64);
        view.deinit();
    }
}

/// The sum of the positions a restored ring holds, and its first row.
fn pcRingRows(ring: *const transformer_mod.KVCacheEntry, s: mlx.mlx_stream) !struct { sum: f32, base: usize } {
    var sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_sum(&sum, ring.keys, false, s));
    _ = mlx.mlx_array_eval(sum);
    var got: f32 = 0;
    _ = mlx.mlx_array_item_float32(&got, sum);
    return .{ .sum = got, .base = ring.base };
}

test "HotPrefixCache: a prompt that leaves a long answer early restores the rings' rows kept at its prompt end" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var toks: [1000]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 11);
    var srcs: [2][3]SSMCacheEntry = .{ pcBuildHybrid(s, 100.0, 500.0), pcBuildHybrid(s, 200.0, 900.0) };
    defer for (&srcs) |*e| pcFreeHybrid(e);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();

    // A 200-token prompt whose last checkpoint sits at 190, then an 800-token answer that moves the ring past it.
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try pcFillRing(&cache, s, 0, 4);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 2);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[0], 190, s);
    const tail = try cache.ringTail(190, s);
    try testing.expect(tail != null);
    try pcFillRing(&cache, s, 200, 16);
    cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[1], 998, s);
    var snap = try cache.snapshot();
    const floor = snap.ringFloor();
    snap.deinit();
    try testing.expect(floor > 250);
    _ = try hc.commitWithMediaState(&cache, &toks, false, &.{}, 0, cps, null, null, 200, tail);

    // The next prompt leaves the answer at 250, under the entry's ring floor: it resumes at the prompt's checkpoint.
    var next = toks;
    for (next[250..]) |*t| t.* = 7;
    var target_cache = try KVCache.init(testing.allocator, 1);
    defer target_cache.deinit();
    var target_ssm = pcEmptySsm();
    defer pcFreeHybrid(&target_ssm);
    var moe_off: usize = 0;
    const r = try hc.lookupAndRestore(&target_cache, &moe_off, &target_ssm, s, &next, false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 190), r.matched);
    try testing.expectEqual(@as(usize, 190), target_cache.entries[0].offset);
    // The window behind 190 is rows 128..189 (from a 32-row boundary, 32 rows of slack): their positions sum to 9827.
    const rows = try pcRingRows(&target_cache.entries[0], s);
    try testing.expectEqual(@as(usize, 128), rows.base);
    try testing.expectApproxEqAbs(@as(f32, 9827), rows.sum, 1e-3);
}

test "HotPrefixCache: a plain-attention ring restores at the prompt's end after a long answer moved it" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var toks: [1000]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 11);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();

    // A 200-token prompt, its rings' end kept, then an 800-token answer.
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try pcFillRing(&cache, s, 0, 4);
    const tail = try cache.ringTail(null, s);
    try pcFillRing(&cache, s, 200, 16);
    _ = try hc.commitWithMediaState(&cache, &toks, false, &.{}, 0, null, null, null, 200, tail);

    // The next prompt drops the answer (a template that drops the thought): it shares the prompt and resumes there.
    var next: [260]u32 = undefined;
    @memcpy(next[0..200], toks[0..200]);
    for (next[200..]) |*t| t.* = 7;
    var target_cache = try KVCache.init(testing.allocator, 1);
    defer target_cache.deinit();
    var moe_off: usize = 0;
    const r = try hc.lookupAndRestore(&target_cache, &moe_off, null, s, &next, false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 200), r.matched);
    const rows = try pcRingRows(&target_cache.entries[0], s);
    try testing.expectEqual(@as(usize, 160), rows.base);
    try testing.expectApproxEqAbs(@as(f32, 7180), rows.sum, 1e-3);
}

test "HotPrefixCache: a full match at the ring tail's floor falls to a shorter entry" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var toks: [1000]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 11);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try pcFillRing(&cache, s, 0, 4);
    const tail = try cache.ringTail(null, s);
    try pcFillRing(&cache, s, 200, 16);
    _ = try hc.commitWithMediaState(&cache, &toks, false, &.{}, 0, null, null, null, 200, tail);
    var other = toks;
    other[166] = 9;
    var short = try KVCache.init(testing.allocator, 1);
    defer short.deinit();
    try pcFillRing(&short, s, 0, 4);
    _ = try hc.commit(&short, other[0..200], false);

    // Bar: a full match on the tail's floor (168) cannot re-forward its last token, so the shorter entry serves 166.
    var dst = try KVCache.init(testing.allocator, 1);
    defer dst.deinit();
    var off: usize = 0;
    try testing.expectEqual(@as(usize, 166), (try hc.lookupAndRestore(&dst, &off, null, s, toks[0..168], false, &.{}, null, null)).matched);
    var partial = toks;
    partial[168] = 7;
    try testing.expectEqual(@as(usize, 168), (try hc.lookupAndRestore(&dst, &off, null, s, partial[0..169], false, &.{}, null, null)).matched);
}

test "HotPrefixCache: hybrid checkpoint at ring tail full-match floor does not shadow a shorter entry" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var toks: [1000]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 11);
    var prior = toks;
    prior[166] = 9;
    var srcs: [2][3]SSMCacheEntry = .{ pcBuildHybrid(s, 100.0, 500.0), pcBuildHybrid(s, 200.0, 900.0) };
    defer for (&srcs) |*e| pcFreeHybrid(e);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();

    // Long hybrid entry whose checkpoint sits at the tail floor (168).
    var long_cache = try KVCache.init(testing.allocator, 1);
    defer long_cache.deinit();
    try pcFillRing(&long_cache, s, 0, 4);
    const tail = blk: {
        var snap = (try long_cache.ringTail(null, s)) orelse return error.MissingTail;
        errdefer snap.deinit();
        try testing.expectEqual(@as(usize, 168), snap.ringFloor());
        try pcFillRing(&long_cache, s, 200, 16);
        break :blk snap;
    };
    const long_cps = blk: {
        errdefer {
            var owned_tail = tail;
            owned_tail.deinit();
        }
        const cps = try testing.allocator.alloc(SSMCheckpoint, 1);
        errdefer testing.allocator.free(cps);
        cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[0], 168, s);
        break :blk cps;
    };
    _ = try hc.commitWithMediaState(&long_cache, &toks, false, &.{}, 0, long_cps, null, null, 200, tail);

    // Shorter hybrid entry usable at 160.
    var short_cache = try KVCache.init(testing.allocator, 1);
    defer short_cache.deinit();
    try pcFillRing(&short_cache, s, 0, 4);
    const short_cps = blk: {
        const cps = try testing.allocator.alloc(SSMCheckpoint, 1);
        errdefer testing.allocator.free(cps);
        cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[1], 160, s);
        break :blk cps;
    };
    _ = try hc.commitWithMediaState(&short_cache, prior[0..200], false, &.{}, 0, short_cps, null, null, 0, null);

    // Bar: full match at 168 cannot replay from the 168 floor, so selection falls back to 160; partial 169 still restores 168.
    try testing.expectEqual(@as(usize, 160), hc.peekMatchedTokens(toks[0..168], false, kv_quant.KVQuantConfig.dense, true));
    var dst = try KVCache.init(testing.allocator, 1);
    defer dst.deinit();
    var dst_ssm = pcEmptySsm();
    defer pcFreeHybrid(&dst_ssm);
    var off: usize = 0;
    const hit_full = try hc.lookupAndRestore(&dst, &off, &dst_ssm, s, toks[0..168], false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 160), hit_full.matched);
    var partial = toks;
    partial[168] = 7;
    const hit_partial = try hc.lookupAndRestore(&dst, &off, &dst_ssm, s, partial[0..169], false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 168), hit_partial.matched);
}

fn pcBudgetFill(c: *KVCache, s: mlx.mlx_stream, ring: bool, with_tail: bool) !?KVCacheSnapshot {
    const k = pcArange(s, &.{ 1, 1, 1000, 1 }, 2000);
    defer _ = mlx.mlx_array_free(k);
    const v = pcArange(s, &.{ 1, 1, 1000, 1 }, 4000);
    defer _ = mlx.mlx_array_free(v);
    var tail: ?KVCacheSnapshot = null;
    errdefer if (tail) |*t| t.deinit();
    if (ring) {
        try pcFillRing(c, s, 0, 4);
        if (with_tail) tail = try c.ringTail(null, s);
        try pcFillRing(c, s, 200, 16);
    } else {
        var first = try c.update(0, k, v, s, 1000);
        first.deinit();
    }
    var global = try c.update(1, k, v, s, 1000);
    global.deinit();
    c.step = 1000;
    return tail;
}

fn pcBudgetCheck(hc: *HotPrefixCache, s: mlx.mlx_stream, tokens: []const u32, n: usize, base: usize) !void {
    var dst = try KVCache.init(testing.allocator, 2);
    defer dst.deinit();
    var off: usize = 0;
    const hit = try hc.lookupAndRestore(&dst, &off, null, s, tokens, false, &.{}, null, null);
    try testing.expectEqual(n, hit.matched);
    try testing.expectEqual(n, dst.step);
    try testing.expectEqual(n, off);
    for (dst.entries, 0..) |e, i| {
        try testing.expectEqual(n, e.offset);
        try testing.expectEqual(if (i == 0) base else 0, e.base);
        if (n == 0) {
            try testing.expect(!e.initialized);
            continue;
        }
        try testing.expect(e.initialized);
        for ([_]mlx.mlx_array{ e.keys, e.values }, 0..) |arr, which| {
            const start = if (i == 0 and e.window > 0) e.base else 2000 * (1 + which);
            const rows = n - e.base;
            const want = pcArange(s, &.{ 1, 1, @intCast(rows), 1 }, @floatFromInt(start));
            defer _ = mlx.mlx_array_free(want);
            try pcExpectRowsEqual(s, want, arr, rows);
        }
    }
}

test "HotPrefixCache: ring trim budget leaves full-attention and untrimmed mixed entries unchanged" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var tokens: [1001]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    // Bar: full attention trims at 625 and untrimmed mixed entries keep all 1000 rows.
    for ([_]bool{ false, true }) |ring| {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, if (ring) 10240 else 10000);
        defer hc.deinit();
        var c = try KVCache.init(testing.allocator, 2);
        defer c.deinit();
        _ = try pcBudgetFill(&c, s, ring, false);
        _ = try hc.commit(&c, tokens[0..1000], false);
        try testing.expectEqual(hc.max_kv_bytes, hc.current_kv_bytes);
        try pcBudgetCheck(&hc, s, &tokens, if (ring) 1000 else 625, if (ring) 768 else 0);
    }
}

test "HotPrefixCache: ring trim budget admits the longest safe compact prefix down to byte boundaries" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var tokens: [1001]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    // Bar: subtracting dropped ring rows admits exact prefixes at 6272/9840/9856 B and declines 1 B below the ring floor.
    for ([_]u64{ 6271, 6272, 9839, 9840, 9855, 9856, 10000 }, [_]usize{ 0, 776, 998, 999, 999, 1000, 1000 }) |limit, n| {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, limit);
        defer hc.deinit();
        var c = try KVCache.init(testing.allocator, 2);
        defer c.deinit();
        _ = try pcBudgetFill(&c, s, true, false);
        const status = try hc.commit(&c, tokens[0..1000], false);
        try testing.expectEqual(n, if (status == .ok) status.ok else @as(usize, 0));
        if (n == 0) try testing.expect(status == .declined);
        try testing.expectEqual(@as(u64, if (n == 0) 0 else n * 16 - 6144), hc.current_kv_bytes);
        try testing.expect(hc.current_kv_bytes <= limit);
        try pcBudgetCheck(&hc, s, &tokens, n, if (n > 0) 768 else 0);
    }
}

test "HotPrefixCache: ring trim budget retains prompt ring tail only when compact state plus tail fit" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var tokens: [1001]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    var early = tokens;
    early[200] = 9;
    // Bar: at 10176 B both compact state (9856 B) and tail (320 B) stay; 1 B less drops only the tail.
    for ([_]u64{ 10176, 10175 }) |limit| {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, limit);
        defer hc.deinit();
        var c = try KVCache.init(testing.allocator, 2);
        defer c.deinit();
        const tail = try pcBudgetFill(&c, s, true, true);
        const status = try hc.commitWithMediaState(&c, tokens[0..1000], false, &.{}, 0, null, null, null, 200, tail);
        try testing.expect(status == .ok);
        const keep = limit == 10176;
        try testing.expectEqual(@as(u64, if (keep) 10176 else 9856), hc.current_kv_bytes);
        try testing.expectEqual(keep, hc.entries.items[0].ring_tail != null);
        try pcBudgetCheck(&hc, s, &tokens, 1000, 768);
        try pcBudgetCheck(&hc, s, early[0..260], if (keep) 200 else 0, if (keep) 160 else 0);
    }
}

test "HotPrefixCache: ring trim copy reservation keeps room for an unrelated resident entry" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var tokens: [1001]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 10000);
    defer hc.deinit();
    hc.evict_before_copy = true;
    var c = try KVCache.init(testing.allocator, 2);
    defer c.deinit();
    _ = try pcBudgetFill(&c, s, false, false);
    var snap = try c.snapshot();
    defer snap.deinit();
    var small = try snap.trimmedCopy(8, s);
    defer small.deinit();
    try c.restore(&small);
    const prior: [9]u32 = @splat(9);
    _ = try hc.commit(&c, prior[0..8], false);
    try testing.expectEqual(@as(u64, 128), hc.current_kv_bytes);
    var big = try KVCache.init(testing.allocator, 2);
    defer big.deinit();
    _ = try pcBudgetFill(&big, s, true, false);
    // Bar: billing the net compacted bytes (9856 B) instead of full width keeps the 128 B resident unevicted.
    const status = try hc.commit(&big, tokens[0..1000], false);
    try testing.expect(status == .ok);
    try testing.expectEqual(@as(usize, 2), hc.entryCount());
    try testing.expectEqual(@as(u64, 9984), hc.current_kv_bytes);
    try pcBudgetCheck(&hc, s, &prior, 8, 0);
    try pcBudgetCheck(&hc, s, &tokens, 1000, 768);
}

test "HotPrefixCache: ring trim preserves an earlier fork below ringFloor when both states fit" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var tokens: [1001]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 11);
    var fork = tokens;
    fork[8] = 9;
    // Bar: a shorter prefix below ringFloor coexists with the compacted entry across repeated commits when both fit.
    for ([_]bool{ false, true, false, true }, [_]u64{ 9984, 9984, 10000, 10000 }) |capped, limit| {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, limit);
        defer hc.deinit();
        hc.evict_before_copy = capped;
        var small = try KVCache.init(testing.allocator, 2);
        defer small.deinit();
        const key = pcArange(s, &.{ 1, 1, 8, 1 }, 0);
        defer _ = mlx.mlx_array_free(key);
        const k = pcArange(s, &.{ 1, 1, 8, 1 }, 2000);
        defer _ = mlx.mlx_array_free(k);
        const v = pcArange(s, &.{ 1, 1, 8, 1 }, 4000);
        defer _ = mlx.mlx_array_free(v);
        var sliding = try small.updateSliding(0, key, key, s, 15, 8, 64);
        sliding.deinit();
        var global = try small.update(1, k, v, s, 8);
        global.deinit();
        small.step = 8;
        var snap = try small.snapshot();
        defer snap.deinit();
        var packed_snap = try snap.trimmedCopy(8, s);
        defer packed_snap.deinit();
        try small.restore(&packed_snap);
        _ = try hc.commit(&small, tokens[0..8], false);
        try pcBudgetCheck(&hc, s, fork[0..10], 8, 0);
        var big = try KVCache.init(testing.allocator, 2);
        defer big.deinit();
        _ = try pcBudgetFill(&big, s, true, false);
        for (0..2) |_| {
            _ = try hc.commit(&big, tokens[0..1000], false);
            try pcBudgetCheck(&hc, s, fork[0..10], 8, 0);
            try pcBudgetCheck(&hc, s, &tokens, 1000, 768);
            try testing.expectEqual(@as(u64, 9984), hc.current_kv_bytes);
        }
    }
}

test "HotPrefixCache: ring trim budget keeps hybrid policy unchanged without checkpoints" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 10000);
    defer hc.deinit();
    hc.hybrid = true;
    var c = try KVCache.init(testing.allocator, 2);
    defer c.deinit();
    _ = try pcBudgetFill(&c, s, true, false);
    const tokens: [1000]u32 = @splat(11);
    // Bar: hybrid caches keep their existing conservative budget policy.
    const status = try hc.commit(&c, &tokens, false);
    try testing.expect(status == .declined);
    try testing.expectEqual(@as(u64, 0), hc.current_kv_bytes);
}

test "HotPrefixCache: the cap thins the checkpoint the ring tail restores at last" {
    const a = testing.allocator;
    var hc = HotPrefixCache.initWithMem(a, 4, 0);
    defer hc.deinit();
    hc.ssm_checkpoint_max = 4;
    const old = try a.alloc(SSMCheckpoint, 3);
    for (old, [_]usize{ 100, 400, 700 }) |*c, p| c.* = .{ .pos = p, .layers = try a.alloc(transformer_mod.SSMCacheEntrySnapshot, 0) };
    const new = try a.alloc(SSMCheckpoint, 2);
    for (new, [_]usize{ 905, 910 }) |*c, p| c.* = .{ .pos = p, .layers = try a.alloc(transformer_mod.SSMCacheEntrySnapshot, 0) };
    var tail: KVCacheSnapshot = .{ .entries = try a.alloc(transformer_mod.KVCacheEntry, 0), .step = 905, .allocator = a, .config = transformer_mod.KVQuantConfig.dense };
    defer tail.deinit();
    // Bar: 905 sits closest to its neighbours, so a plain thin drops it first; the tail keeps it.
    const merged = (try hc.mergeCheckpointLists(old, new, null, 0, &tail)).?;
    defer {
        for (merged) |*c| c.deinit(a);
        a.free(merged);
    }
    try testing.expectEqual(@as(usize, 4), merged.len);
    var kept = false;
    for (merged) |c| kept = kept or c.pos == 905;
    try testing.expect(kept);
}

test "HotPrefixCache: a revised budget evicts down to fit and a raised one keeps everything" {
    const s = mlx.gpuStream();
    var a = try KVCache.init(testing.allocator, 2);
    defer a.deinit();
    try testFillCache(&a, s, 2, 600);
    var b = try KVCache.init(testing.allocator, 2);
    defer b.deinit();
    try testFillCache(&b, s, 2, 600);
    var toks_a: [600]u32 = undefined;
    for (&toks_a, 0..) |*t2, i| t2.* = @intCast(i + 1);
    var toks_b: [600]u32 = undefined;
    for (&toks_b, 0..) |*t2, i| t2.* = @intCast(i + 1000);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    _ = try hc.commit(&a, &toks_a, false);
    _ = try hc.commit(&b, &toks_b, false);
    try testing.expectEqual(@as(usize, 2), hc.entryCount());
    const one = hc.entries.items[0].kv_bytes;

    // Shrink to one entry's worth: the LRU (A) goes, B stays whole.
    hc.setBudget(one);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expect(hc.current_kv_bytes <= hc.max_kv_bytes);
    try testing.expectEqual(@as(u32, 1000), hc.entries.items[0].tokens[0]);
    // Raise (0 = uncapped): nothing moves.
    hc.setBudget(0);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expectEqual(@as(u64, 0), hc.max_kv_bytes);
}

test "HotPrefixCache: byte budget rejects an oversized sole entry and preserves a smaller prefix" {
    const s = mlx.gpuStream();

    var a = try KVCache.init(testing.allocator, 2);
    defer a.deinit();
    try testFillCache(&a, s, 2, 8);
    // KV buffers grow in 256-token chunks, so the sizes must straddle a chunk
    // boundary for the two entries' snapshot bytes to differ.
    var b = try KVCache.init(testing.allocator, 2);
    defer b.deinit();
    try testFillCache(&b, s, 2, 600);

    var toks_a: [8]u32 = undefined;
    for (&toks_a, 0..) |*t2, i| t2.* = @intCast(i + 1);
    var toks_b: [600]u32 = undefined;
    for (&toks_b, 0..) |*t2, i| t2.* = @intCast(i + 100);

    var a_snap = try a.snapshot();
    defer a_snap.deinit();
    var b_snap = try b.snapshot();
    defer b_snap.deinit();
    const small = HotPrefixCache.snapshotBytes(&a_snap);
    const big = HotPrefixCache.snapshotBytes(&b_snap);
    try testing.expect(big > small);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, small);
    defer hc.deinit();

    _ = try hc.commit(&a, &toks_a, false);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expect(hc.current_kv_bytes <= hc.max_kv_bytes);

    // B extends A, so this exercises the replacement path. It is too large
    // for the cap: the byte budget still holds — but as a TRIM (#330), not a
    // decline. The retained prefix is longer than A's, shorter than B's.
    @memcpy(toks_b[0..toks_a.len], &toks_a);
    _ = try hc.commit(&b, &toks_b, false);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    const kept_len = hc.entries.items[0].tokens.len;
    try testing.expect(kept_len >= MIN_CANCELLED_COMMIT_TOKENS);
    try testing.expect(kept_len < toks_b.len);
    try testing.expect(hc.current_kv_bytes <= hc.max_kv_bytes);

    // An empty cache retains the same trimmed prefix from the oversized
    // candidate rather than staying empty (#330: the pre-fix decline held the
    // cap by holding zero bytes).
    hc.invalidateAll("test");
    _ = try hc.commit(&b, &toks_b, false);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expectEqual(kept_len, hc.entries.items[0].tokens.len);
    try testing.expect(hc.current_kv_bytes <= hc.max_kv_bytes);
}

// ── Issue #330: the oversized-entry decline is a cliff, not a cap ──

/// Test-local: dense per-token KV bytes of a snapshot (k + v across layers).
fn pcRowBytes(snap: *const transformer_mod.KVCacheSnapshot) u64 {
    var total: u64 = 0;
    for (snap.entries) |e| {
        if (!e.initialized) continue;
        const rows: u64 = @intCast(mlx.mlx_array_shape(e.keys)[2]);
        if (rows == 0) continue;
        const kb = @as(u64, mlx.mlx_array_size(e.keys)) * @as(u64, mlx.mlx_array_itemsize(e.keys));
        const vb = @as(u64, mlx.mlx_array_size(e.values)) * @as(u64, mlx.mlx_array_itemsize(e.values));
        total += (kb + vb) / rows;
    }
    return total;
}

/// Test-local: assert rows [0:rows] of `a` and `b` (axis 2) are identical.
fn pcExpectRowsEqual(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array, rows: usize) !void {
    var sliced_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sliced_a);
    var sliced_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sliced_b);
    const sh_a = mlx.mlx_array_shape(a);
    const sh_b = mlx.mlx_array_shape(b);
    const start = [_]c_int{ 0, 0, 0, 0 };
    const strides = [_]c_int{ 1, 1, 1, 1 };
    const stop_a = [_]c_int{ sh_a[0], sh_a[1], @intCast(rows), sh_a[3] };
    const stop_b = [_]c_int{ sh_b[0], sh_b[1], @intCast(rows), sh_b[3] };
    try mlx.check(mlx.mlx_slice(&sliced_a, a, &start, 4, &stop_a, 4, &strides, 4, s));
    try mlx.check(mlx.mlx_slice(&sliced_b, b, &start, 4, &stop_b, 4, &strides, 4, s));
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_equal(&eq, sliced_a, sliced_b, s));
    var all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(all);
    try mlx.check(mlx.mlx_all(&all, eq, false, s));
    var ok: bool = false;
    try mlx.check(mlx.mlx_array_item_bool(&ok, all));
    try testing.expect(ok);
}

test "HotPrefixCache: oversized entry trims to the longest prefix that fits (#330)" {
    const s = mlx.gpuStream();

    var src = try KVCache.init(testing.allocator, 2);
    defer src.deinit();
    try testFillCache(&src, s, 2, 600);
    var toks: [600]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);

    var probe = try src.snapshot();
    defer probe.deinit();
    const row = pcRowBytes(&probe);
    // Room for exactly 400 tokens — over the 256-token commit floor, under
    // the 600-token candidate.
    const budget = row * 400;

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, budget);
    defer hc.deinit();
    _ = try hc.commit(&src, &toks, false);

    // The cliff: pre-fix this declines outright and the cache stays empty.
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expectEqual(@as(usize, 400), hc.entries.items[0].tokens.len);
    try testing.expect(hc.current_kv_bytes <= hc.max_kv_bytes);

    // The trimmed prefix restores: same prompt matches 400 tokens.
    var dst = try KVCache.init(testing.allocator, 2);
    defer dst.deinit();
    var moe_off: usize = 0;
    const res = try hc.lookupAndRestore(&dst, &moe_off, null, s, &toks, false, &.{}, null, null);
    try testing.expect(!res.full_match);
    try testing.expectEqual(@as(usize, 400), res.matched);
    try testing.expectEqual(@as(usize, 400), dst.step);
    for (dst.entries, src.entries) |*d, *e| {
        try testing.expectEqual(@as(usize, 400), d.offset);
        // Trimmed rows must be the SOURCE's rows — a slice-math bug here
        // serves a wrong prefix as a cache hit.
        try pcExpectRowsEqual(s, d.keys, e.keys, 400);
        try pcExpectRowsEqual(s, d.values, e.values, 400);
    }
}

/// Peak MLX bytes over one commit of `src` into `hc`, above what was live before it.
fn pcCommitPeakAbove(hc: *HotPrefixCache, src: *const KVCache, toks: []const u32) !u64 {
    _ = mlx.mlx_synchronize(mlx.gpuStream());
    var before: usize = 0;
    _ = mlx.mlx_get_active_memory(&before);
    _ = mlx.mlx_reset_peak_memory();
    _ = try hc.commit(src, toks, false);
    var peak: usize = 0;
    _ = mlx.mlx_get_peak_memory(&peak);
    return @as(u64, peak) -| @as(u64, before);
}

/// Two layers of `tokens` rows, 8 heads of 128 f32 (4 KiB a row per array), EVALUATED: a peak test measures against
/// live buffers, not a lazy graph that the commit's copy would materialize inside the window it measures.
fn pcFillWideEvaluated(cache: *KVCache, s: mlx.mlx_stream, tokens: u32) !void {
    var written: u32 = 0;
    while (written < tokens) {
        const step: u32 = @min(64, tokens - written);
        var li: u32 = 0;
        while (li < 2) : (li += 1) {
            var flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(flat);
            const base: f64 = @floatFromInt(written * 1024 + li * 1_000_000);
            try mlx.check(mlx.mlx_arange(&flat, base, base + @as(f64, @floatFromInt(step * 1024)), 1.0, .float32, s));
            var k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k);
            const shape = [_]c_int{ 1, 8, @intCast(step), 128 };
            try mlx.check(mlx.mlx_reshape(&k, flat, &shape, 4, s));
            var view = try cache.update(li, k, k, s, 0);
            view.deinit();
        }
        written += step;
    }
    for (cache.entries) |e| {
        if (!e.initialized) continue;
        try mlx.check(mlx.mlx_array_eval(e.keys));
        try mlx.check(mlx.mlx_array_eval(e.values));
    }
}

test "HotPrefixCache: a capped streamed bank's oversized commit evicts before it copies: the cache and the copy stay in the budget" {
    // Bar, from the commit's own allocations: r = one row across both layers' K and V (16 KiB), budget b = 400 r. The
    // commit shares the live cache (0 B), frees the resident entry first when capped (400 r, or 300 r for the replaced
    // prefix), then `trimmedCopy` adds four 400-row outputs (b) and four zero scalars. MLX rounds an allocation up to a
    // page and reuses a cached buffer up to two pages longer: 16 pages of slack. Capped: at most b - resident + slack
    // (0.04 b, or 0.29 b). Copy first, as every uncapped cache does: at least b.
    const s = mlx.gpuStream();
    var first = try KVCache.init(testing.allocator, 2);
    defer first.deinit();
    try pcFillWideEvaluated(&first, s, 600);
    var second = try KVCache.init(testing.allocator, 2);
    defer second.deinit();
    try pcFillWideEvaluated(&second, s, 600);
    var other: [600]u32 = undefined;
    for (&other, 0..) |*t, i| t.* = @intCast(i + 1);
    var toks: [600]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 5000);
    var probe = try first.snapshot();
    const row = pcRowBytes(&probe);
    probe.deinit();
    try testing.expectEqual(@as(u64, 16 << 10), row);
    const budget = row * 400;
    const slack: u64 = 16 * (16 << 10);

    const Case = struct { capped: bool, resident: []const u32 };
    for ([_]Case{
        .{ .capped = true, .resident = &other },
        .{ .capped = true, .resident = toks[0..300] },
        .{ .capped = false, .resident = &other },
    }) |c| {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, budget);
        defer hc.deinit();
        hc.evict_before_copy = c.capped;
        // The resident entry is its own trimmed copy, 400 or 300 rows.
        _ = try hc.commit(&first, c.resident, false);
        try testing.expectEqual(@as(usize, 1), hc.entryCount());
        const resident = hc.current_kv_bytes;
        try testing.expectEqual(@as(u64, @min(c.resident.len, 400)) * row, resident);
        const above = try pcCommitPeakAbove(&hc, &second, &toks);
        try testing.expectEqual(@as(usize, 1), hc.entryCount());
        try testing.expectEqual(@as(usize, 400), hc.entries.items[0].tokens.len);
        try testing.expectEqual(@as(u32, 5000), hc.entries.items[0].tokens[0]);
        const ok = if (c.capped) above <= budget - resident + slack else above >= budget;
        if (!ok) {
            std.debug.print("capped={} resident={d} B: {d} B above the live set, budget {d} B\n", .{ c.capped, resident, above, budget });
            return error.TestUnexpectedResult;
        }
    }
}

test "HotPrefixCache: trimmed entry is one-shot — a covered re-commit keeps the resident copy (#330)" {
    const s = mlx.gpuStream();

    var src = try KVCache.init(testing.allocator, 2);
    defer src.deinit();
    try testFillCache(&src, s, 2, 600);
    var toks: [700]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);

    var probe = try src.snapshot();
    defer probe.deinit();
    const budget = pcRowBytes(&probe) * 400;

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, budget);
    defer hc.deinit();
    _ = try hc.commit(&src, toks[0..600], false);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expectEqual(@as(usize, 400), hc.entries.items[0].tokens.len);
    const resident_keys_ctx = hc.entries.items[0].snapshot.entries[0].keys.ctx;

    // Next turn: the conversation grew, the trim target did not. Re-copying
    // an identical prefix every turn would be a per-turn multi-GB memcpy.
    var src2 = try KVCache.init(testing.allocator, 2);
    defer src2.deinit();
    try testFillCache(&src2, s, 2, 700);
    _ = try hc.commit(&src2, &toks, false);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expectEqual(@as(usize, 400), hc.entries.items[0].tokens.len);
    try testing.expectEqual(resident_keys_ctx, hc.entries.items[0].snapshot.entries[0].keys.ctx);
}

test "HotPrefixCache: oversized hybrid entry trims to the highest checkpoint that fits (#330)" {
    const s = mlx.gpuStream();

    var toks: [900]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 3);

    var srcs: [8][3]SSMCacheEntry = undefined;
    for (&srcs, 0..) |*e, i| {
        const f: f64 = @floatFromInt(i + 1);
        e.* = pcBuildHybrid(s, 100.0 * f, 500.0 * f);
    }
    defer {
        for (&srcs) |*e| pcFreeHybrid(e);
    }

    var c1 = try KVCache.init(testing.allocator, 3);
    defer c1.deinit();
    try testFillCache(&c1, s, 3, 900);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 8);
    for (cps, 0..) |*c, i| {
        c.* = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[i], (i + 1) * 100, s);
    }

    var probe = try c1.snapshot();
    defer probe.deinit();
    const row = pcRowBytes(&probe);
    var cps_at_or_below_500: u64 = 0;
    for (cps[0..5]) |*c| cps_at_or_below_500 += transformer_mod.ssmCheckpointBytes(c);
    // Exactly the cost of a 500-token prefix plus its five checkpoints: the
    // trim point must be a RESTORABLE position, so 500 is the answer even
    // though a few more raw tokens would fit.
    const budget = row * 500 + cps_at_or_below_500;

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, budget);
    hc.ssm_checkpoint_max = 8;
    defer hc.deinit();
    _ = try hc.commitWithSsm(&c1, &toks, false, cps, null, null);

    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    const e = &hc.entries.items[0];
    try testing.expectEqual(@as(usize, 500), e.tokens.len);
    try testing.expect(hc.current_kv_bytes <= hc.max_kv_bytes);
    // Checkpoints past the trim point are gone; the one AT it survives.
    const kept = e.ssm_checkpoints.?;
    try testing.expectEqual(@as(usize, 5), kept.len);
    try testing.expectEqual(@as(usize, 500), kept[kept.len - 1].pos);
}

/// A two-layer QSA hybrid: the layer counts differ from `pcBuildQsaHybrid`'s, which is how a
/// slice between two snaps of this list fails deterministically.
fn pcBuildQsaPair(s: mlx.mlx_stream, rows: c_int) [2]SSMCacheEntry {
    const aux_shape = [_]c_int{ 1, rows, 8 };
    const pooled_shape = [_]c_int{ 1, @divTrunc(rows, 4), 8 };
    return .{
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_state = pcArange(s, &aux_shape, 0.0), .qsa_pooled = pcArange(s, &pooled_shape, 1000.0), .qsa_ratio = 4 },
        .{ .conv_state = pcArange(s, &conv_shape_pc, 100.0), .ssm_state = mlx.mlx_array_new(), .initialized = true },
    };
}

fn pcFreeSsmSlice(entries: []SSMCacheEntry) void {
    for (entries) |*x| {
        if (x.conv_state.ctx != null) _ = mlx.mlx_array_free(x.conv_state);
        if (x.ssm_state.ctx != null) _ = mlx.mlx_array_free(x.ssm_state);
        if (x.aux_state.ctx != null) _ = mlx.mlx_array_free(x.aux_state);
        if (x.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(x.qsa_pooled);
    }
}

test "HotPrefixCache: a trim that cannot carry the QSA history over declines instead of committing" {
    // The bank lives only on the latest snap; a trim that drops it without slicing it onto the
    // last kept snap leaves an entry whose every restore is a silent miss.
    const s = mlx.gpuStream();

    var toks: [900]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 3);

    var wide = pcBuildQsaHybrid(s, 600, 100.0);
    defer pcFreeQsaHybrid(&wide);
    var narrow = pcBuildQsaPair(s, 600);
    defer pcFreeSsmSlice(&narrow);

    var c1 = try KVCache.init(testing.allocator, 3);
    defer c1.deinit();
    try testFillCache(&c1, s, 3, 900);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 2);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &wide, 300, s);
    cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &narrow, 600, s);
    try transformer_mod.attachQsaHistoryToLatest(cps, &narrow, s);
    try testing.expect(checkpointHasQsaPooled(&cps[1]));

    var probe = try c1.snapshot();
    defer probe.deinit();
    const budget = pcRowBytes(&probe) * 300 + transformer_mod.ssmCheckpointBytes(&cps[0]);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, budget);
    defer hc.deinit();
    const status = try hc.commitWithSsm(&c1, &toks, false, cps, null, null);
    try testing.expect(status == .declined);
    try testing.expectEqual(@as(usize, 0), hc.entryCount());
}

test "HotPrefixCache: oversized hybrid entry with no checkpoint under budget declines (#330)" {
    const s = mlx.gpuStream();

    var toks: [900]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 3);

    var hyb = pcBuildHybrid(s, 100.0, 500.0);
    defer pcFreeHybrid(&hyb);

    var c1 = try KVCache.init(testing.allocator, 3);
    defer c1.deinit();
    try testFillCache(&c1, s, 3, 900);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &hyb, 800, s);

    var probe = try c1.snapshot();
    defer probe.deinit();
    // Sole checkpoint sits at 800; a 100-token budget cannot retain a
    // restorable hybrid prefix, so the commit declines like before.
    const budget = pcRowBytes(&probe) * 100;

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, budget);
    defer hc.deinit();
    _ = try hc.commitWithSsm(&c1, &toks, false, cps, null, null);
    try testing.expectEqual(@as(usize, 0), hc.entryCount());
    try testing.expectEqual(@as(u64, 0), hc.current_kv_bytes);
}

/// qwen4-shaped hybrid: layer 0 is a QSA full-attention layer (no conv/ssm,
/// `aux_state` = `[1, rows, 8]` indexer key history), layer 1 GDN, layer 2 idle.
fn pcBuildQsaHybrid(s: mlx.mlx_stream, rows: c_int, conv_base: f64) [3]SSMCacheEntry {
    const aux_shape = [_]c_int{ 1, rows, 8 };
    const pooled_shape = [_]c_int{ 1, @divTrunc(rows, 4), 8 };
    return .{
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_state = pcArange(s, &aux_shape, 0.0), .qsa_pooled = pcArange(s, &pooled_shape, 1000.0), .qsa_ratio = 4 },
        .{ .conv_state = pcArange(s, &conv_shape_pc, conv_base), .ssm_state = mlx.mlx_array_new(), .initialized = true },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
}

fn pcFreeQsaHybrid(e: *[3]SSMCacheEntry) void {
    for (e) |*x| {
        if (x.conv_state.ctx != null) _ = mlx.mlx_array_free(x.conv_state);
        if (x.ssm_state.ctx != null) _ = mlx.mlx_array_free(x.ssm_state);
        if (x.aux_state.ctx != null) _ = mlx.mlx_array_free(x.aux_state);
        if (x.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(x.qsa_pooled);
    }
}

test "HotPrefixCache: restore dump writes named tensors and is a no-op when unset" {
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try testFillCache(&cache, s, 3, 8);
    var live = pcBuildQsaHybrid(s, 8, 100.0);
    defer pcFreeQsaHybrid(&live);

    restore_dump.dump_restore_override = null;
    try testing.expectEqual(@as(?u64, null), restore_dump.dumpRestoreIfEnabled(&cache, &live, s, .{
        .kind = "restore",
        .pos = 8,
    }));

    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const dir = buf[0..root_len];
    restore_dump.dump_restore_override = dir;
    defer restore_dump.dump_restore_override = null;
    const n = restore_dump.dumpRestoreIfEnabled(&cache, &live, s, .{
        .kind = "restore",
        .pos = 8,
        .cp = 8,
        .bank_from = 8,
        .source = "own",
        .entry_idx = 1,
        .entry_count = 1,
    }) orelse return error.TestExpectedEqual;

    const st_path = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/restore-{d}-pos8.safetensors", .{ dir, n }, 0);
    defer testing.allocator.free(st_path);
    const json_path = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/restore-{d}-pos8.json", .{ dir, n }, 0);
    defer testing.allocator.free(json_path);
    {
        const sf = std.c.fopen(st_path, "r") orelse return error.TestExpectedEqual;
        _ = std.c.fclose(sf);
        const jf = std.c.fopen(json_path, "r") orelse return error.TestExpectedEqual;
        _ = std.c.fclose(jf);
    }
    var tmap = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(tmap);
    var mmap = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(mmap);
    try mlx.check(mlx.mlx_load_safetensors(&tmap, &mmap, st_path, s));
    const names = [_][:0]const u8{
        "pos",
        "layers.0.aux_state",
        "layers.0.qsa_pooled",
        "layers.0.ple_prev",
        "layers.0.qsa_rows",
        "layers.0.qsa_key_rows",
        "layers.0.ring_start",
        "layers.1.conv_state",
        "kv.0.k_tail",
        "kv.0.v_tail",
    };
    for (names) |name| {
        var got = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_map_string_to_array_get(&got, tmap, name));
        try testing.expect(got.ctx != null);
    }
}

test "HotPrefixCache: a QSA arch restore with no indexer history is a miss, never a poisoned entry" {
    // A snap without QSA history (a cancel handoff whose attach failed, an
    // old on-disk entry) used to restore aux-less; the next prefill then died
    // in qsaMaskFromQk with QsaHistoryGap on EVERY turn on that prefix. A
    // QSA arch treats "no history after restore" like "no checkpoint".
    const s = mlx.gpuStream();
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const lookup_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 70, 71 };
    for ([_]bool{ false, true }) |with_history| {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        defer hc.deinit();
        hc.qsa_history_required = true;
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try testFillCache(&cache, s, 3, tokens.len);
        var live = pcBuildQsaHybrid(s, 10, 100.0);
        defer pcFreeQsaHybrid(&live);
        const cps = try testing.allocator.alloc(SSMCheckpoint, 1);
        cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 4, s);
        if (with_history) try transformer_mod.attachQsaHistoryToLatest(cps, &live, s);
        _ = try hc.commitWithState(&cache, &tokens, false, &.{}, cps, null, null);

        var target_cache = try KVCache.init(testing.allocator, 3);
        defer target_cache.deinit();
        var target = pcEmptySsm();
        defer pcFreeQsaHybrid(&target);
        var moe_off: usize = 0;
        const r = try hc.lookupAndRestore(&target_cache, &moe_off, &target, s, &lookup_tokens, false, &.{}, null, null);
        if (with_history) {
            try testing.expectEqual(@as(usize, 4), r.matched);
            try testing.expect(target[0].aux_state.ctx == null);
            try testing.expectEqual(@as(c_int, 4), target[0].qsa_hist_rows);
        } else {
            try testing.expectEqual(@as(usize, 0), r.matched);
            try testing.expectEqual(@as(usize, 0), moe_off);
            try testing.expect(target[0].aux_state.ctx == null);
        }
    }
}

test "HotPrefixCache: a history tensor shorter than the checkpoint is a miss, not a short hit" {
    const s = mlx.gpuStream();
    var tokens: [70]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 1);
    var lookup_latest: [70]u32 = tokens;
    lookup_latest[64] = 999;
    var lookup_interior: [70]u32 = tokens;
    lookup_interior[16] = 999;

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try testFillCache(&cache, s, 3, tokens.len);
    var live = pcBuildQsaHybrid(s, 8, 100.0);
    defer pcFreeQsaHybrid(&live);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 2);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 16, s);
    cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 64, s);
    try transformer_mod.attachQsaHistoryToLatest(cps, &live, s);
    try testing.expect(cps[1].layers[0].aux_state.ctx == null);
    try testing.expectEqual(@as(c_int, 64), cps[1].layers[0].qsa_rows);
    _ = try hc.commitWithState(&cache, &tokens, false, &.{}, cps, null, null);

    for ([_][]const u32{ &lookup_latest, &lookup_interior }) |lookup| {
        var target_cache = try KVCache.init(testing.allocator, 3);
        defer target_cache.deinit();
        var target = pcEmptySsm();
        defer pcFreeQsaHybrid(&target);
        var moe_off: usize = 0;
        try testing.expectError(error.QsaHistoryGap, hc.lookupAndRestore(&target_cache, &moe_off, &target, s, lookup, false, &.{}, null, null));
        try testing.expectEqual(@as(usize, 0), target_cache.step);
        try testing.expect(target[0].aux_state.ctx == null);
    }
}

/// Two QSA layers, the second holding a SHORTER pooled bank than the first.
fn pcBuildQsaHybridUneven(s: mlx.mlx_stream, rows: c_int, short_blocks: c_int) [3]SSMCacheEntry {
    const aux_shape = [_]c_int{ 1, rows, 8 };
    const pooled_shape = [_]c_int{ 1, @divTrunc(rows, 4), 8 };
    const short_shape = [_]c_int{ 1, short_blocks, 8 };
    return .{
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_state = pcArange(s, &aux_shape, 0.0), .qsa_pooled = pcArange(s, &pooled_shape, 1000.0), .qsa_ratio = 4 },
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .aux_state = pcArange(s, &aux_shape, 2000.0), .qsa_pooled = pcArange(s, &short_shape, 3000.0), .qsa_ratio = 4 },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
}

test "HotPrefixCache: a lookup that fails after binding the KV leaves nothing behind" {
    // The sole caller reads any lookup error as "no match" and cold-prefills the WHOLE prompt:
    // a half-restored cache would hold the prefix twice, at the wrong RoPE positions.
    const s = mlx.gpuStream();
    var tokens: [16]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 1);
    var lookup: [16]u32 = tokens;
    lookup[10] = 999;

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try testFillCache(&cache, s, 3, tokens.len);
    // The coverage pre-check maxes the pooled bank over layers; the apply is per layer.
    var live = pcBuildQsaHybridUneven(s, 16, 1);
    defer pcFreeQsaHybrid(&live);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 2);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 8, s);
    cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 12, s);
    try transformer_mod.attachQsaHistoryToLatest(cps, &live, s);
    _ = try hc.commitWithState(&cache, &tokens, false, &.{}, cps, null, null);

    var target_cache = try KVCache.init(testing.allocator, 3);
    defer target_cache.deinit();
    var target = pcEmptySsm();
    defer pcFreeQsaHybrid(&target);
    var moe_off: usize = 7;
    try testing.expectError(error.QsaHistoryGap, hc.lookupAndRestore(&target_cache, &moe_off, &target, s, &lookup, false, &.{}, null, null));
    try testing.expectEqual(@as(usize, 0), target_cache.step);
    try testing.expectEqual(@as(usize, 0), moe_off);
    for (&target) |*e| {
        try testing.expect(!e.initialized);
        try testing.expect(e.aux_state.ctx == null);
        try testing.expect(e.qsa_pooled.ctx == null);
    }
}

test "HotPrefixCache: prefix-extend keeps ONE QSA history across turns" {
    // The replace path inherits the old entry's checkpoints. Its latest snap
    // carried the full history and the new latest gets another one: one copy
    // per committed turn, the leak the stride fix closed by another door.
    const s = mlx.gpuStream();
    const t1 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const t2 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;

    var c1 = try KVCache.init(testing.allocator, 3);
    defer c1.deinit();
    try testFillCache(&c1, s, 3, t1.len);
    var l1 = pcBuildQsaHybrid(s, 10, 100.0);
    defer pcFreeQsaHybrid(&l1);
    const cps1 = try testing.allocator.alloc(SSMCheckpoint, 1);
    cps1[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &l1, 4, s);
    try transformer_mod.attachQsaHistoryToLatest(cps1, &l1, s);
    _ = try hc.commitWithState(&c1, &t1, false, &.{}, cps1, null, null);

    var c2 = try KVCache.init(testing.allocator, 3);
    defer c2.deinit();
    try testFillCache(&c2, s, 3, t2.len);
    var l2 = pcBuildQsaHybrid(s, 14, 200.0);
    defer pcFreeQsaHybrid(&l2);
    const cps2 = try testing.allocator.alloc(SSMCheckpoint, 1);
    cps2[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &l2, 8, s);
    try transformer_mod.attachQsaHistoryToLatest(cps2, &l2, s);
    _ = try hc.commitWithState(&c2, &t2, false, &.{}, cps2, null, null);

    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    const merged = hc.entries.items[0].ssm_checkpoints.?;
    try testing.expectEqual(@as(usize, 2), merged.len);
    try testing.expect(!transformer_mod.checkpointHasQsaHistory(&merged[0]));
    try testing.expect(transformer_mod.checkpointHasQsaHistory(&merged[1]));
    try testing.expect(merged[1].layers[0].aux_state.ctx == null);
    try testing.expect(merged[1].layers[0].qsa_pooled.ctx != null);
}

test "HotPrefixCache: a handed-off QSA history commits, restores and bills exactly like the prefill-end copy" {
    // The commit handoff gives the newest snap a view of the slot's live history; the entry must
    // be indistinguishable from the copy arm and outlive the slot.
    const s = mlx.gpuStream();
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const lookup_tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 70, 71 };
    var restored_val: [2]f32 = .{ -1.0, -2.0 };
    var billed: [2]u64 = .{ 0, 0 };
    for ([_]bool{ false, true }, 0..) |handoff, arm| {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        defer hc.deinit();
        hc.qsa_history_required = true;
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try testFillCache(&cache, s, 3, tokens.len);
        var live = pcBuildQsaHybrid(s, 10, 100.0);
        const cps = try testing.allocator.alloc(SSMCheckpoint, 1);
        cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 4, s);
        if (handoff) {
            try transformer_mod.handoffQsaHistoryToLatest(cps, &live, s);
        } else {
            try transformer_mod.attachQsaHistoryToLatest(cps, &live, s);
        }
        _ = try hc.commitWithState(&cache, &tokens, false, &.{}, cps, null, null);
        pcFreeQsaHybrid(&live);
        billed[arm] = hc.entries.items[0].ssm_bytes;

        var target_cache = try KVCache.init(testing.allocator, 3);
        defer target_cache.deinit();
        var target = pcEmptySsm();
        defer pcFreeQsaHybrid(&target);
        var moe_off: usize = 0;
        const r = try hc.lookupAndRestore(&target_cache, &moe_off, &target, s, &lookup_tokens, false, &.{}, null, null);
        try testing.expectEqual(@as(usize, 4), r.matched);
        try testing.expect(target[0].aux_state.ctx == null);
        try testing.expectEqual(@as(c_int, 4), target[0].qsa_hist_rows);
        try testing.expectEqual(@as(c_int, 1), target[0].qsa_pooled_blocks);
        restored_val[arm] = 0;
    }
    try testing.expectEqual(restored_val[0], restored_val[1]);
    try testing.expect(billed[0] > 0);
    try testing.expectEqual(billed[0], billed[1]);
}

test "prefix_cache ARC replacement evicts the neighbor before shedding inherited checkpoints (#330)" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();

    var toks: [900]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 3);

    var srcs: [8][3]SSMCacheEntry = undefined;
    for (&srcs, 0..) |*e, i| {
        const f: f64 = @floatFromInt(i + 1);
        e.* = pcBuildHybrid(s, 100.0 * f, 500.0 * f);
    }
    defer {
        for (&srcs) |*e| pcFreeHybrid(e);
    }

    // Turn 1: 450 tokens, checkpoints at 100..400.
    var c1 = try KVCache.init(testing.allocator, 3);
    defer c1.deinit();
    try testFillCache(&c1, s, 3, 450);
    const cps1 = try testing.allocator.alloc(SSMCheckpoint, 4);
    var cps1_bytes: u64 = 0;
    for (cps1, 0..) |*c, i| {
        c.* = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[i], (i + 1) * 100, s);
        cps1_bytes += transformer_mod.ssmCheckpointBytes(c);
    }

    // Turn 2 extends to 900 with checkpoints at 500..800.
    var c2 = try KVCache.init(testing.allocator, 3);
    defer c2.deinit();
    try testFillCache(&c2, s, 3, 900);
    const cps2 = try testing.allocator.alloc(SSMCheckpoint, 4);
    var c2_bytes: u64 = 0;
    for (cps2, 0..) |*c, i| {
        c.* = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[i + 4], (i + 5) * 100, s);
        c2_bytes += transformer_mod.ssmCheckpointBytes(c);
    }
    var c2_snap = try c2.snapshot();
    c2_bytes += HotPrefixCache.snapshotBytes(&c2_snap);
    c2_snap.deinit();

    // Turn 2 alone fits the budget; turn 2 plus the INHERITED turn-1
    // checkpoints does not. The pre-check cannot price the inheritance, so
    // pre-fix the post-merge loop evicted the sole, just-updated entry —
    // commit → evict everything → cold prefill, every turn.
    const budget = c2_bytes + cps1_bytes / 2;

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, budget);
    hc.ssm_checkpoint_max = 8;
    defer hc.deinit();
    _ = try hc.commitWithSsm(&c1, toks[0..450], false, cps1, null, null);
    var cold = try KVCache.init(testing.allocator, 3);
    defer cold.deinit();
    try testFillCache(&cold, s, 3, 16);
    const cold_ids: [16]u32 = @splat(50_000);
    _ = try hc.commit(&cold, &cold_ids, false);
    try testing.expectEqual(@as(usize, 2), hc.entryCount());
    hc.arc_recent_target = (try testEntryFor(&hc, &cold_ids)).kv_bytes;
    _ = try hc.commitWithSsm(&c2, &toks, false, cps2, null, null);

    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    const e = &hc.entries.items[0];
    try testing.expectEqual(@as(usize, 900), e.tokens.len);
    try testing.expect(hc.current_kv_bytes <= hc.max_kv_bytes);
    // Shedding trimmed the checkpoint list, it did not empty it.
    try testing.expect(e.ssm_checkpoints.?.len >= 1);
}

test "HotPrefixCache: a failed commit still frees the checkpoints it was handed (#330 adjacent)" {
    const s = mlx.gpuStream();

    var src = try KVCache.init(testing.allocator, 1);
    defer src.deinit();
    try testFillCache(&src, s, 1, 8);

    // fail_index 0: the first cache-side allocation (the tokens dupe) fails.
    // Ownership of the checkpoints transfers to the cache UNCONDITIONALLY —
    // the scheduler's catch arm frees nothing (scan-pinned in scheduler.zig;
    // pre-fix it freed too, a double free with a different allocator). The
    // cache's error paths therefore MUST free the slice; std.testing.allocator
    // flags both the leak and a double free.
    var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    var hc = HotPrefixCache.initWithMem(failing.allocator(), 1, 0);
    defer hc.deinit();

    const cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    cps[0] = .{ .pos = 4, .layers = try testing.allocator.alloc(transformer_mod.SSMCacheEntrySnapshot, 0) };
    var toks = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try testing.expectError(error.OutOfMemory, hc.commitWithMediaState(&src, &toks, false, &.{}, 0, cps, null, null, toks.len, null));
    // No frees here: the cache owns the checkpoints on every outcome.
}

test "HotPrefixCache: a commit from a restored prefix inherits the donor's checkpoints" {
    // The 64k-ladder miss. Each rung sends the same growing prompt twice: an
    // MTP arm cold-prefills and commits entry A (checkpoints at stride), then
    // a serial arm restores ~the whole prompt from A, prefills the ~31-token
    // tail and commits its OWN entry B. B's tokens are NOT a prefix-extension
    // of A's (the two arms generate different tails), so the replace path —
    // the only checkpoint inheritance there was — never runs, and B's own
    // prefill was too short to earn a checkpoint (a restored tail inside the
    // window forwards as one span, `ssmSnapshotBackoff`). Once the byte budget evicted A, the
    // next rung found only B, every candidate `continue`d in
    // findBestRestorableMatch, and a 393k-token prompt cold-prefilled for
    // 560 s with no `[hot-cache]` line at all.
    const s = mlx.gpuStream();

    // Shared prompt P, then two different generated tails.
    var prompt: [20]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(i + 1);
    const a_tokens = prompt ++ [_]u32{ 200, 201 };
    const b_tokens = prompt ++ [_]u32{ 210, 211 };

    var srcs: [4][3]SSMCacheEntry = undefined;
    for (&srcs, 0..) |*e, i| {
        const f: f64 = @floatFromInt(i + 1);
        e.* = pcBuildHybrid(s, 100.0 * f, 500.0 * f);
    }
    defer {
        for (&srcs) |*e| pcFreeHybrid(e);
    }

    var hc = HotPrefixCache.initWithMem(testing.allocator, 2, 0);
    hc.ssm_checkpoint_max = 8;
    defer hc.deinit();

    // Entry A: the MTP arm's cold prefill. Checkpoints at 8 and 16 (inside
    // the shared prompt) and one at 21 (inside its OWN generated tail, which
    // B never saw and must not inherit).
    var a_cache = try KVCache.init(testing.allocator, 3);
    defer a_cache.deinit();
    try testFillCache(&a_cache, s, 3, a_tokens.len);
    const a_cps = try testing.allocator.alloc(SSMCheckpoint, 3);
    a_cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[0], 8, s);
    a_cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[1], 16, s);
    a_cps[2] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[2], 21, s);
    _ = try hc.commitWithState(&a_cache, &a_tokens, false, &.{}, a_cps, null, null);

    // Entry B: the serial arm. It restored from A and prefilled a tail too
    // short for a backoff, so its only checkpoint sits at the prompt end.
    var b_cache = try KVCache.init(testing.allocator, 3);
    defer b_cache.deinit();
    try testFillCache(&b_cache, s, 3, b_tokens.len);
    const b_cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    b_cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[3], 20, s);
    _ = try hc.commitWithState(&b_cache, &b_tokens, false, &.{}, b_cps, null, null);

    try testing.expectEqual(@as(usize, 2), hc.entryCount());
    // B carries A's in-prompt checkpoints, and NOT the one at 21 (a position
    // only A's own generated tail ever reached).
    const b_idx: usize = if (hc.entries.items[0].tokens[20] == 210) 0 else 1;
    const b_merged = hc.entries.items[b_idx].ssm_checkpoints.?;
    try testing.expectEqual(@as(usize, 3), b_merged.len);
    try testing.expectEqual(@as(usize, 8), b_merged[0].pos);
    try testing.expectEqual(@as(usize, 16), b_merged[1].pos);
    try testing.expectEqual(@as(usize, 20), b_merged[2].pos);

    // The count cap evicts A (the byte budget is the same mechanism).
    var c_cache = try KVCache.init(testing.allocator, 3);
    defer c_cache.deinit();
    try testFillCache(&c_cache, s, 3, 4);
    const c_tokens = [_]u32{ 90, 91, 92, 93 };
    _ = try hc.commitWithState(&c_cache, &c_tokens, true, &.{}, null, null, null);
    try testing.expectEqual(@as(usize, 2), hc.entryCount());
    for (hc.entries.items) |*e| {
        try testing.expect(e.tokens.len != a_tokens.len or e.tokens[20] != 200);
    }

    // The next rung: shares the first 17 prompt tokens, then diverges (the
    // template's generation suffix renders differently once the turn enters
    // history). B's own checkpoint at 20 cannot serve it; A's at 16 can, and
    // B now carries it.
    const next = prompt[0..17].* ++ [_]u32{ 50, 51, 52 };
    var target_cache = try KVCache.init(testing.allocator, 3);
    defer target_cache.deinit();
    var target_ssm = pcEmptySsm();
    defer pcFreeHybrid(&target_ssm);
    var moe_off: usize = 0;
    const result = try hc.lookupAndRestore(&target_cache, &moe_off, &target_ssm, s, &next, false, &.{}, null, null);

    try testing.expectEqual(@as(usize, 16), result.matched);
    try testing.expectEqual(@as(usize, 16), target_cache.step);
    try testing.expectEqual(@as(usize, 16), moe_off);
    // The restored state is the checkpoint A captured at 16 (srcs[1]).
    try testing.expectEqual(@as(f32, 200.0), pcSsmVal(target_ssm[0].conv_state, 0, s));
}

test "HotPrefixCache: inheriting a 1-token-tail commit cannot restore a bank-less leftover" {
    const s = mlx.gpuStream();
    var donor_toks: [30]u32 = undefined;
    for (&donor_toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var heir_toks: [19]u32 = undefined;
    @memcpy(heir_toks[0..17], donor_toks[0..17]);
    heir_toks[17] = 900;
    heir_toks[18] = 901;

    var live = pcBuildQsaHybrid(s, 25, 100.0);
    defer pcFreeQsaHybrid(&live);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;

    var donor_cache = try KVCache.init(testing.allocator, 3);
    defer donor_cache.deinit();
    try testFillCache(&donor_cache, s, 3, donor_toks.len);
    const donor_cps = try testing.allocator.alloc(SSMCheckpoint, 3);
    donor_cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 8, s);
    donor_cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 17, s);
    donor_cps[2] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 25, s);
    try transformer_mod.attachQsaHistoryToLatest(donor_cps, &live, s);
    _ = try hc.commitWithState(&donor_cache, &donor_toks, false, &.{}, donor_cps, null, null);

    var heir_cache = try KVCache.init(testing.allocator, 3);
    defer heir_cache.deinit();
    try testFillCache(&heir_cache, s, 3, heir_toks.len);
    _ = try hc.commitWithState(&heir_cache, &heir_toks, false, &.{}, null, null, null);

    var lookup = heir_toks;
    var target_cache = try KVCache.init(testing.allocator, 3);
    defer target_cache.deinit();
    var target = pcEmptySsm();
    defer pcFreeQsaHybrid(&target);
    var moe_off: usize = 0;
    const r = try hc.lookupAndRestore(&target_cache, &moe_off, &target, s, &lookup, false, &.{}, null, null);
    const pos: c_int = @intCast(r.matched);
    const ratio: c_int = if (target[0].qsa_ratio > 0) target[0].qsa_ratio else 4;
    const blocks: c_int = if (target[0].qsa_pooled.ctx != null) mlx.getShape(target[0].qsa_pooled)[1] else 0;
    const held: c_int = if (target[0].aux_state.ctx != null) mlx.getShape(target[0].aux_state)[1] else 0;
    const backed = target[0].qsa_hist_rows == pos and blocks * ratio + held >= pos;
    try testing.expect(r.matched == 0 or backed);
}

test "HotPrefixCache: a 1-token-tail heir restores a bank that sits at prompt_end-1" {
    const s = mlx.gpuStream();
    var prefix: [18]u32 = undefined;
    for (&prefix, 0..) |*t, i| t.* = @intCast(i + 1);
    const donor_toks = prefix ++ [_]u32{ 90, 91 };
    const heir_toks = prefix ++ [_]u32{ 200, 201, 202, 203, 204, 205, 206, 207 };
    var live = pcBuildQsaHybrid(s, 18, 100.0);
    defer pcFreeQsaHybrid(&live);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;

    var donor_cache = try KVCache.init(testing.allocator, 3);
    defer donor_cache.deinit();
    try testFillCache(&donor_cache, s, 3, donor_toks.len);
    const donor_cps = try testing.allocator.alloc(SSMCheckpoint, 2);
    donor_cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 8, s);
    donor_cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 18, s);
    try transformer_mod.attachQsaHistoryToLatest(donor_cps, &live, s);
    _ = try hc.commitWithState(&donor_cache, &donor_toks, false, &.{}, donor_cps, null, null);

    var heir_live = pcBuildQsaHybrid(s, 21, 100.0);
    defer pcFreeQsaHybrid(&heir_live);
    var heir_cache = try KVCache.init(testing.allocator, 3);
    defer heir_cache.deinit();
    try testFillCache(&heir_cache, s, 3, heir_toks.len);
    const heir_own = try testing.allocator.alloc(SSMCheckpoint, 1);
    heir_own[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &heir_live, 21, s);
    _ = try hc.commitWithState(&heir_cache, &heir_toks, false, &.{}, heir_own, null, null);

    var lookup = heir_toks ++ [_]u32{ 300, 301 };
    var target_cache = try KVCache.init(testing.allocator, 3);
    defer target_cache.deinit();
    var target = pcEmptySsm();
    defer pcFreeQsaHybrid(&target);
    var moe_off: usize = 0;
    const r = try hc.lookupAndRestore(&target_cache, &moe_off, &target, s, &lookup, false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 18), r.matched);
    try testing.expectEqual(@as(c_int, 18), target[0].qsa_hist_rows);
    try testing.expect(target[0].qsa_pooled.ctx != null);
    const ratio: c_int = if (target[0].qsa_ratio > 0) target[0].qsa_ratio else 4;
    const blocks: c_int = mlx.getShape(target[0].qsa_pooled)[1];
    const held: c_int = if (target[0].aux_state.ctx != null) mlx.getShape(target[0].aux_state)[1] else 0;
    try testing.expect(blocks * ratio + held >= 18);
}

test "HotPrefixCache: a leftover-only checkpoint list is a lookup miss" {
    const s = mlx.gpuStream();
    var toks: [19]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var live = pcBuildQsaHybrid(s, 17, 100.0);
    defer pcFreeQsaHybrid(&live);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try testFillCache(&cache, s, 3, toks.len);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 2);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 8, s);
    cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 17, s);
    _ = try hc.commitWithState(&cache, &toks, false, &.{}, cps, null, null);

    var target_cache = try KVCache.init(testing.allocator, 3);
    defer target_cache.deinit();
    var target = pcEmptySsm();
    defer pcFreeQsaHybrid(&target);
    var moe_off: usize = 0;
    const r = hc.lookupAndRestore(&target_cache, &moe_off, &target, s, &toks, false, &.{}, null, null) catch |err| blk: {
        try testing.expectEqual(error.QsaHistoryGap, err);
        break :blk LookupResult{ .matched = 0, .full_match = false };
    };
    try testing.expectEqual(@as(usize, 0), r.matched);
}

test "HotPrefixCache: v3 heir full-reuse clamp satisfies QSA at the restored position, all four residues" {
    const s = mlx.gpuStream();
    var donor_toks: [30]u32 = undefined;
    for (&donor_toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var heir_toks: [28]u32 = undefined;
    @memcpy(heir_toks[0..21], donor_toks[0..21]);
    for (heir_toks[21..], 0..) |*t, i| t.* = @intCast(900 + i);

    var donor_live = pcBuildQsaHybrid(s, 25, 100.0);
    defer pcFreeQsaHybrid(&donor_live);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;

    var donor_cache = try KVCache.init(testing.allocator, 3);
    defer donor_cache.deinit();
    try testFillCache(&donor_cache, s, 3, donor_toks.len);
    const donor_cps = try testing.allocator.alloc(SSMCheckpoint, 3);
    donor_cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &donor_live, 8, s);
    donor_cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &donor_live, 16, s);
    donor_cps[2] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &donor_live, 25, s);
    try transformer_mod.attachQsaHistoryToLatest(donor_cps, &donor_live, s);
    _ = try hc.commitWithState(&donor_cache, &donor_toks, false, &.{}, donor_cps, null, null);

    var heir_live = pcBuildQsaHybrid(s, 21, 200.0);
    defer pcFreeQsaHybrid(&heir_live);
    var heir_cache = try KVCache.init(testing.allocator, 3);
    defer heir_cache.deinit();
    try testFillCache(&heir_cache, s, 3, heir_toks.len);
    const heir_own = try testing.allocator.alloc(SSMCheckpoint, 1);
    heir_own[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &heir_live, 20, s);
    try transformer_mod.attachQsaHistoryToLatest(heir_own, &heir_live, s);
    _ = try hc.commitWithState(&heir_cache, &heir_toks, false, &.{}, heir_own, null, null);

    var n: usize = 17;
    var hits: usize = 0;
    while (n <= 20) : (n += 1) {
        var target_cache = try KVCache.init(testing.allocator, 3);
        defer target_cache.deinit();
        var target = pcEmptySsm();
        defer pcFreeQsaHybrid(&target);
        var moe_off: usize = 0;
        const r = hc.lookupAndRestore(&target_cache, &moe_off, &target, s, heir_toks[0..n], false, &.{}, null, null) catch |err| blk: {
            try testing.expectEqual(error.QsaHistoryGap, err);
            break :blk LookupResult{ .matched = 0, .full_match = false };
        };
        try testing.expect(!r.full_match);
        if (r.matched > 0) {
            hits += 1;
            try testing.expect(transformer_mod.qsaRestoreSatisfiesForward(&target, r.matched));
            try testing.expectEqual(r.matched, moe_off);
        }
    }
    try testing.expect(hits == 4);
}

fn pcQsaArangeKeys(s: mlx.mlx_stream, rows: c_int, hd: c_int) !mlx.mlx_array {
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    mlx.check(mlx.mlx_arange(&flat, 0.0, @floatFromInt(rows * hd), 1.0, .float32, s)) catch return error.TestUnexpectedResult;
    var shaped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(shaped);
    mlx.check(mlx.mlx_reshape(&shaped, flat, &[_]c_int{ 1, rows, hd }, 3, s)) catch return error.TestUnexpectedResult;
    var out = mlx.mlx_array_new();
    mlx.check(mlx.mlx_astype(&out, shaped, .bfloat16, s)) catch return error.TestUnexpectedResult;
    _ = mlx.mlx_array_eval(out);
    return out;
}

fn pcQsaBf16Equal(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !void {
    try testing.expect(a.ctx != null);
    try testing.expect(b.ctx != null);
    _ = mlx.mlx_array_eval(a);
    _ = mlx.mlx_array_eval(b);
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, a, b, false, s));
    _ = mlx.mlx_array_eval(eq);
    var ok: bool = false;
    try mlx.check(mlx.mlx_array_item_bool(&ok, eq));
    try testing.expect(ok);
}

fn pcQsaSliceAxis1(s: mlx.mlx_stream, arr: mlx.mlx_array, from: c_int, to: c_int) !mlx.mlx_array {
    const sh = mlx.getShape(arr);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&out, arr, &[_]c_int{ 0, from, 0 }, 3, &[_]c_int{ sh[0], to, sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    return out;
}

fn pcQsaExpectViewEqual(s: mlx.mlx_stream, warm: *SSMCacheEntry, cold: *SSMCacheEntry, pos: c_int) !void {
    try testing.expectEqual(pos, warm.qsa_hist_rows);
    try testing.expectEqual(pos, cold.qsa_hist_rows);
    const ratio = @max(@max(warm.qsa_ratio, cold.qsa_ratio), 1);
    const need_blocks = @divTrunc(pos, ratio);
    const leftover_n = @mod(pos, ratio);
    if (need_blocks > 0) {
        try testing.expect(warm.qsa_pooled.ctx != null);
        try testing.expect(cold.qsa_pooled.ctx != null);
        const w = try pcQsaSliceAxis1(s, warm.qsa_pooled, 0, need_blocks);
        defer _ = mlx.mlx_array_free(w);
        const c = try pcQsaSliceAxis1(s, cold.qsa_pooled, 0, need_blocks);
        defer _ = mlx.mlx_array_free(c);
        pcQsaBf16Equal(s, w, c) catch {
            log.warn("qsa pooled mismatch at pos {d} need_blocks {d} warm_blocks {d} cold_blocks {d}\n", .{
                pos,
                need_blocks,
                mlx.getShape(warm.qsa_pooled)[1],
                mlx.getShape(cold.qsa_pooled)[1],
            });
            return error.TestExpectedEqual;
        };
    }
    if (leftover_n > 0) {
        try testing.expect(warm.aux_state.ctx != null);
        try testing.expect(cold.aux_state.ctx != null);
        const wh = mlx.getShape(warm.aux_state)[1];
        const ch = mlx.getShape(cold.aux_state)[1];
        try testing.expect(wh >= leftover_n);
        try testing.expect(ch >= leftover_n);
        const w = try pcQsaSliceAxis1(s, warm.aux_state, wh - leftover_n, wh);
        defer _ = mlx.mlx_array_free(w);
        const c = try pcQsaSliceAxis1(s, cold.aux_state, ch - leftover_n, ch);
        defer _ = mlx.mlx_array_free(c);
        pcQsaBf16Equal(s, w, c) catch {
            log.warn("qsa leftover mismatch at pos {d} leftover {d} warm_aux {d} cold_aux {d}\n", .{ pos, leftover_n, wh, ch });
            return error.TestExpectedEqual;
        };
    }
}

fn pcQsaFeed(xfm: *Qwen4Trunk, entry: *SSMCacheEntry, keys: mlx.mlx_array, n: c_int, s: mlx.mlx_stream) !void {
    const chunk = try pcQsaSliceAxis1(s, keys, 0, n);
    defer _ = mlx.mlx_array_free(chunk);
    try qsaTestAppendPool(xfm, entry, chunk, 0, s);
}

fn pcQsaSweep(hc: *HotPrefixCache, toks: []const u32, keys: mlx.mlx_array, lo: usize, hi: usize, s: mlx.mlx_stream) !void {
    var xfm: Qwen4Trunk = undefined;
    xfm.outside = null;
    xfm.s = s;
    xfm.allocator = testing.allocator;
    var r = lo;
    while (r <= hi) : (r += 1) {
        var target_cache = try KVCache.init(testing.allocator, 3);
        defer target_cache.deinit();
        var target = pcEmptySsm();
        defer pcFreeQsaHybrid(&target);
        var moe_off: usize = 0;
        const got = hc.lookupAndRestore(&target_cache, &moe_off, &target, s, toks[0..r], false, &.{}, null, null) catch |err| {
            log.warn("qsa value sweep lookup at r={d}: {s}\n", .{ r, @errorName(err) });
            return err;
        };
        try testing.expect(got.matched > 0);
        const pos: c_int = @intCast(got.matched);
        var cold = pcEmptySsm();
        defer pcFreeQsaHybrid(&cold);
        cold[0].qsa_ratio = 4;
        try pcQsaFeed(&xfm, &cold[0], keys, pos, s);
        pcQsaExpectViewEqual(s, &target[0], &cold[0], pos) catch {
            log.warn("qsa value sweep mismatch r={d} restored={d} full_match={}\n", .{ r, got.matched, got.full_match });
            return error.TestExpectedEqual;
        };
    }
}

test "HotPrefixCache: restored QSA history values match a cold feed at every position" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const hd: c_int = 8;
    const P: usize = 80;
    const keys = try pcQsaArangeKeys(s, @intCast(P), hd);
    defer _ = mlx.mlx_array_free(keys);
    var toks: [P]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);

    var xfm: Qwen4Trunk = undefined;
    xfm.outside = null;
    xfm.s = s;
    xfm.allocator = testing.allocator;

    // Plain entry: checkpoints at every r in [P-40, P], bank on latest.
    {
        var live: [3]SSMCacheEntry = .{
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = 4 },
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
        };
        defer pcFreeQsaHybrid(&live);
        const n_cps: usize = 41;
        const cps = try testing.allocator.alloc(SSMCheckpoint, n_cps);
        var i: usize = 0;
        while (i < n_cps) : (i += 1) {
            const pos: c_int = @intCast(P - 40 + i);
            const chunk = try pcQsaSliceAxis1(s, keys, 0, pos);
            defer _ = mlx.mlx_array_free(chunk);
            transformer_mod.ssmFreeQsaState(&live[0]);
            live[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = 4 };
            try qsaTestAppendPool(&xfm, &live[0], chunk, 0, s);
            cps[i] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, @intCast(pos), s);
        }
        try transformer_mod.attachQsaHistoryToLatest(cps, &live, s);
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        defer hc.deinit();
        hc.qsa_history_required = true;
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try testFillCache(&cache, s, 3, toks.len);
        _ = try hc.commitWithState(&cache, &toks, false, &.{}, cps, null, null);
        try pcQsaSweep(&hc, &toks, keys, P - 39, P, s);
    }

    // Inherited entry: donor bank sits above shared; heir is a short-tail commit.
    {
        const shared: usize = 48;
        const donor_len: usize = 64;
        const donor_keys = try pcQsaArangeKeys(s, @intCast(donor_len), hd);
        defer _ = mlx.mlx_array_free(donor_keys);
        var donor_toks: [64]u32 = undefined;
        for (&donor_toks, 0..) |*t, i| t.* = @intCast(i + 1);
        var heir_toks: [56]u32 = undefined;
        @memcpy(heir_toks[0..shared], donor_toks[0..shared]);
        for (heir_toks[shared..], 0..) |*t, i| t.* = @intCast(10_000 + i);

        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        defer hc.deinit();
        hc.qsa_history_required = true;

        var donor_live: [3]SSMCacheEntry = .{
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = 4 },
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
        };
        defer pcFreeQsaHybrid(&donor_live);
        const donor_cps = try testing.allocator.alloc(SSMCheckpoint, 5);
        for ([_]c_int{ 16, 32, 48, 56, 64 }, 0..) |pos, i| {
            const chunk = try pcQsaSliceAxis1(s, donor_keys, 0, pos);
            defer _ = mlx.mlx_array_free(chunk);
            transformer_mod.ssmFreeQsaState(&donor_live[0]);
            donor_live[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = 4 };
            try qsaTestAppendPool(&xfm, &donor_live[0], chunk, 0, s);
            donor_cps[i] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &donor_live, @intCast(pos), s);
        }
        try transformer_mod.attachQsaHistoryToLatest(donor_cps, &donor_live, s);
        var donor_cache = try KVCache.init(testing.allocator, 3);
        defer donor_cache.deinit();
        try testFillCache(&donor_cache, s, 3, donor_toks.len);
        _ = try hc.commitWithState(&donor_cache, &donor_toks, false, &.{}, donor_cps, null, null);

        var heir_live: [3]SSMCacheEntry = .{
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = 4 },
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
        };
        defer pcFreeQsaHybrid(&heir_live);
        {
            const chunk = try pcQsaSliceAxis1(s, donor_keys, 0, @intCast(shared));
            defer _ = mlx.mlx_array_free(chunk);
            try qsaTestAppendPool(&xfm, &heir_live[0], chunk, 0, s);
        }
        const heir_own = try testing.allocator.alloc(SSMCheckpoint, 1);
        heir_own[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &heir_live, shared, s);
        var heir_cache = try KVCache.init(testing.allocator, 3);
        defer heir_cache.deinit();
        try testFillCache(&heir_cache, s, 3, heir_toks.len);
        _ = try hc.commitWithState(&heir_cache, &heir_toks, false, &.{}, heir_own, null, null);

        try pcQsaSweep(&hc, heir_toks[0..shared], donor_keys, 17, shared, s);
    }
}

test "HotPrefixCache: QSA trim checkpoint bill matches materialized history" {
    const s = mlx.gpuStream();
    var live = pcBuildQsaHybrid(s, 1027, 100.0);
    defer pcFreeQsaHybrid(&live);
    var cps: [2]SSMCheckpoint = undefined;
    cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 1027, s);
    defer cps[1].deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(cps[1..], &live, s);
    for ([_]usize{ 256, 257, 258, 259, 512, 1024, 1027 }) |pos| {
        cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, pos, s);
        defer cps[0].deinit(testing.allocator);
        const predicted = HotPrefixCache.trimmedCheckpointBytes(&cps, 0);
        try sliceQsaHistoryOntoCheckpoint(&cps[0], &cps[1], pos, s);
        try testing.expectEqual(predicted, ssmCheckpointBytes(&cps[0]));
        // Pricing a checkpoint that already carries its bank must not double-bill it.
        try testing.expectEqual(predicted, HotPrefixCache.trimmedCheckpointBytes(&cps, 0));
    }
}

test "HotPrefixCache: oversized QSA trim bills the transferred bank and stays reusable" {
    const s = mlx.gpuStream();
    for ([_]transformer_mod.ThinPolicy{ .min_span_recency, .min_span }) |policy| {
        for ([_]bool{ false, true }) |replace| {
            var toks: [1024]u32 = undefined;
            for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
            var live = pcBuildQsaHybrid(s, 1024, 100.0);
            defer pcFreeQsaHybrid(&live);
            var cache = try KVCache.init(testing.allocator, 3);
            defer cache.deinit();
            try testFillCache(&cache, s, 3, toks.len);
            var snap = try cache.snapshot();
            defer snap.deinit();
            const cps = try testing.allocator.alloc(SSMCheckpoint, 4);
            for (cps, 0..) |*cp, i| cp.* = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, (i + 1) * 256, s);
            try transformer_mod.attachQsaHistoryToLatest(cps, &live, s);
            // 768 KV rows and all small checkpoints fit, but the 768-row bank does not.
            const budget = HotPrefixCache.snapshotRows(&snap).width * 768 + ssmCheckpointBytes(&cps[0]) * 4 + 1024;
            var hc = HotPrefixCache.initWithMem(testing.allocator, 1, budget);
            defer hc.deinit();
            hc.cp_thin = policy;
            hc.qsa_history_required = true;
            if (replace) {
                var seed = try KVCache.init(testing.allocator, 3);
                defer seed.deinit();
                try testFillCache(&seed, s, 3, 256);
                const seed_cps = try testing.allocator.alloc(SSMCheckpoint, 1);
                seed_cps[0] = try transformer_mod.shareSsmCheckpoint(testing.allocator, &cps[0]);
                try sliceQsaHistoryOntoCheckpoint(&seed_cps[0], &cps[3], 256, s);
                _ = try hc.commitWithState(&seed, toks[0..256], false, &.{}, seed_cps, null, null);
            }
            const chosen = hc.trimLenForBudget(budget, toks.len, HotPrefixCache.snapshotRows(&snap).width, cps);
            _ = try hc.commitWithState(&cache, &toks, false, &.{}, cps, null, null);
            try testing.expectEqual(@as(?usize, 512), chosen);
            try testing.expectEqual(@as(usize, 1), hc.entryCount());
            try testing.expect(hc.current_kv_bytes <= budget);
            try testing.expectEqual(@as(usize, 512), hc.entries.items[0].tokens.len);
            var restored = pcEmptySsm();
            defer pcFreeQsaHybrid(&restored);
            var target = try KVCache.init(testing.allocator, 3);
            defer target.deinit();
            var moe_off: usize = 0;
            const hit = try hc.lookupAndRestore(&target, &moe_off, &restored, s, &toks, false, &.{}, null, null);
            try testing.expectEqual(@as(usize, 512), hit.matched);
        }
    }
}

test "HotPrefixCache: shed rescues an interior QSA bank" {
    const s = mlx.gpuStream();
    var toks: [30]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var live = pcBuildQsaHybrid(s, 25, 100.0);
    defer pcFreeQsaHybrid(&live);
    var probe = try KVCache.init(testing.allocator, 3);
    defer probe.deinit();
    try testFillCache(&probe, s, 3, toks.len);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;
    hc.ssm_checkpoint_max = 8;
    const cps = try testing.allocator.alloc(SSMCheckpoint, 3);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 8, s);
    cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 17, s);
    cps[2] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 25, s);
    try transformer_mod.attachQsaHistoryToLatest(cps, &live, s);
    try transformer_mod.sliceQsaHistoryOntoCheckpoint(&cps[1], &cps[2], cps[1].pos, s);
    for (cps[2].layers) |*l| {
        if (l.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(l.qsa_pooled);
        l.qsa_pooled = .{ .ctx = null };
    }
    _ = try hc.commitWithState(&probe, &toks, false, &.{}, cps, null, null);
    const before = hc.current_kv_bytes;
    const listed = hc.entries.items[0].ssm_checkpoints.?;
    hc.max_kv_bytes = before - ssmCheckpointBytes(&listed[1]) + 1;
    hc.shedCheckpointsToFit();
    try testing.expect(hc.entryCount() == 1);
    const kept = hc.entries.items[0].ssm_checkpoints.?;
    try testing.expect(kept.len >= 1);
    try testing.expect(transformer_mod.checkpointListHasQsaPooled(kept));
}

test "HotPrefixCache: dropLastRestored removes the restored entry so the next lookup is cold" {
    const s = mlx.gpuStream();
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try testFillCache(&cache, s, 3, tokens.len);
    var live = pcBuildQsaHybrid(s, 10, 100.0);
    defer pcFreeQsaHybrid(&live);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 8, s);
    try transformer_mod.attachQsaHistoryToLatest(cps, &live, s);
    _ = try hc.commitWithState(&cache, &tokens, false, &.{}, cps, null, null);

    var target_cache = try KVCache.init(testing.allocator, 3);
    defer target_cache.deinit();
    var target = pcEmptySsm();
    defer pcFreeQsaHybrid(&target);
    var moe_off: usize = 0;
    const first = try hc.lookupAndRestore(&target_cache, &moe_off, &target, s, &tokens, false, &.{}, null, null);
    try testing.expect(first.matched > 0);
    try testing.expect(hc.dropLastRestored());
    try testing.expectEqual(@as(usize, 0), hc.entryCount());
    var target2 = pcEmptySsm();
    defer pcFreeQsaHybrid(&target2);
    var moe2: usize = 0;
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    const second = try hc.lookupAndRestore(&cache2, &moe2, &target2, s, &tokens, false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 0), second.matched);
}

test "HotPrefixCache: QSA self-heal drops the slot model cache and leaves a sibling cache" {
    const s = mlx.gpuStream();
    const tokens_a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const tokens_b = [_]u32{ 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };

    var last_loaded = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer last_loaded.deinit();
    last_loaded.qsa_history_required = true;
    var cache_a = try KVCache.init(testing.allocator, 3);
    defer cache_a.deinit();
    try testFillCache(&cache_a, s, 3, tokens_a.len);
    var live_a = pcBuildQsaHybrid(s, 10, 100.0);
    defer pcFreeQsaHybrid(&live_a);
    const cps_a = try testing.allocator.alloc(SSMCheckpoint, 1);
    cps_a[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live_a, 8, s);
    try transformer_mod.attachQsaHistoryToLatest(cps_a, &live_a, s);
    _ = try last_loaded.commitWithState(&cache_a, &tokens_a, false, &.{}, cps_a, null, null);

    var slot_hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer slot_hc.deinit();
    slot_hc.qsa_history_required = true;
    var cache_b = try KVCache.init(testing.allocator, 3);
    defer cache_b.deinit();
    try testFillCache(&cache_b, s, 3, tokens_b.len);
    var live_b = pcBuildQsaHybrid(s, 10, 200.0);
    defer pcFreeQsaHybrid(&live_b);
    const cps_b = try testing.allocator.alloc(SSMCheckpoint, 1);
    cps_b[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live_b, 8, s);
    try transformer_mod.attachQsaHistoryToLatest(cps_b, &live_b, s);
    _ = try slot_hc.commitWithState(&cache_b, &tokens_b, false, &.{}, cps_b, null, null);

    var tgt_a = try KVCache.init(testing.allocator, 3);
    defer tgt_a.deinit();
    var ssm_a = pcEmptySsm();
    defer pcFreeQsaHybrid(&ssm_a);
    var moe_a: usize = 0;
    const ra = try last_loaded.lookupAndRestore(&tgt_a, &moe_a, &ssm_a, s, &tokens_a, false, &.{}, null, null);
    try testing.expect(ra.matched > 0);

    var tgt_b = try KVCache.init(testing.allocator, 3);
    defer tgt_b.deinit();
    var ssm_b = pcEmptySsm();
    defer pcFreeQsaHybrid(&ssm_b);
    var moe_b: usize = 0;
    const rb = try slot_hc.lookupAndRestore(&tgt_b, &moe_b, &ssm_b, s, &tokens_b, false, &.{}, null, null);
    try testing.expect(rb.matched > 0);

    try testing.expect(HotPrefixCache.dropQsaGapEntry(&slot_hc));
    try testing.expectEqual(@as(usize, 0), slot_hc.entryCount());
    try testing.expectEqual(@as(usize, 1), last_loaded.entryCount());
}

test "HotPrefixCache: inherited checkpoints never exceed the shared prefix" {
    const s = mlx.gpuStream();
    var prefix: [18]u32 = undefined;
    for (&prefix, 0..) |*t, i| t.* = @intCast(i + 1);
    const donor_toks = prefix ++ [_]u32{ 90, 91 };
    const prompt_len: usize = 19;
    const heir_toks = prefix ++ [_]u32{200} ++ [_]u32{ 300, 301, 302, 303, 304, 305, 306, 307 };
    var live = pcBuildQsaHybrid(s, 18, 100.0);
    defer pcFreeQsaHybrid(&live);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;

    var donor_cache = try KVCache.init(testing.allocator, 3);
    defer donor_cache.deinit();
    try testFillCache(&donor_cache, s, 3, donor_toks.len);
    const donor_cps = try testing.allocator.alloc(SSMCheckpoint, 2);
    donor_cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 8, s);
    donor_cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 18, s);
    try transformer_mod.attachQsaHistoryToLatest(donor_cps, &live, s);
    _ = try hc.commitWithState(&donor_cache, &donor_toks, false, &.{}, donor_cps, null, null);

    var heir_cache = try KVCache.init(testing.allocator, 3);
    defer heir_cache.deinit();
    try testFillCache(&heir_cache, s, 3, heir_toks.len);
    _ = try hc.commitWithState(&heir_cache, &heir_toks, false, &.{}, null, null, null);

    var found = false;
    for (hc.entries.items) |*e| {
        if (e.tokens.len != heir_toks.len) continue;
        found = true;
        const cps = e.ssm_checkpoints orelse continue;
        for (cps) |*cp| try testing.expect(cp.pos <= prompt_len - 1);
    }
    try testing.expect(found);
}

fn pcArrEqual(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !void {
    if (a.ctx == null and b.ctx == null) return;
    try testing.expect(a.ctx != null);
    try testing.expect(b.ctx != null);
    _ = mlx.mlx_array_eval(a);
    _ = mlx.mlx_array_eval(b);
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, a, b, false, s));
    _ = mlx.mlx_array_eval(eq);
    var ok: bool = false;
    try mlx.check(mlx.mlx_array_item_bool(&ok, eq));
    try testing.expect(ok);
}

fn pcSsmDiffField(s: mlx.mlx_stream, a: []const SSMCacheEntry, b: []const SSMCacheEntry) ![]const u8 {
    if (a.len != b.len) return "layer_count";
    for (a, b, 0..) |*la, *lb, i| {
        _ = i;
        if (la.initialized != lb.initialized) return "initialized";
        if (la.ple_prev_valid != lb.ple_prev_valid) return "ple_prev_valid";
        if (!std.mem.eql(u32, &la.ple_prev, &lb.ple_prev)) return "ple_prev";
        if (la.qsa_ratio != lb.qsa_ratio) return "qsa_ratio";
        if (la.qsa_hist_rows != lb.qsa_hist_rows) return "qsa_hist_rows";
        if (la.qsa_key_rows != lb.qsa_key_rows) return "qsa_key_rows";
        if (la.qsa_pooled_blocks != lb.qsa_pooled_blocks) return "qsa_pooled_blocks";
        pcArrEqual(s, la.conv_state, lb.conv_state) catch return "conv_state";
        pcArrEqual(s, la.ssm_state, lb.ssm_state) catch return "ssm_state";
        pcArrEqual(s, la.qsa_pooled, lb.qsa_pooled) catch return "qsa_pooled";
        pcArrEqual(s, la.aux_state, lb.aux_state) catch return "aux_state";
    }
    return "";
}

fn pcCaptureFed(
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
    xfm: *Qwen4Trunk,
    keys: mlx.mlx_array,
    pos: c_int,
    conv_base: f64,
    ple0: u32,
) !SSMCheckpoint {
    var live: [3]SSMCacheEntry = .{
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = 4 },
        .{ .conv_state = pcArange(s, &conv_shape_pc, conv_base), .ssm_state = mlx.mlx_array_new(), .initialized = true, .ple_prev = .{ ple0, 0, 0, 0, 0, 0, 0, 0 }, .ple_prev_valid = true },
        .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false },
    };
    defer pcFreeQsaHybrid(&live);
    try pcQsaFeed(xfm, &live[0], keys, pos, s);
    return transformer_mod.captureSsmCheckpoint(allocator, &live, @intCast(pos), s);
}

test "HotPrefixCache: inherit does not clone checkpoints past donor.shared" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const P: usize = 20;
    const hd: c_int = 8;
    var xfm: Qwen4Trunk = undefined;
    xfm.outside = null;
    xfm.s = s;
    xfm.allocator = testing.allocator;
    const keys = try pcQsaArangeKeys(s, 40, hd);
    defer _ = mlx.mlx_array_free(keys);
    var donor_toks: [40]u32 = undefined;
    var heir_toks: [40]u32 = undefined;
    for (0..P) |i| {
        donor_toks[i] = @intCast(i + 1);
        heir_toks[i] = @intCast(i + 1);
    }
    for (P..40) |i| {
        donor_toks[i] = @intCast(1000 + i);
        heir_toks[i] = @intCast(2000 + i);
    }
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;

    var donor_cache = try KVCache.init(testing.allocator, 3);
    defer donor_cache.deinit();
    try testFillCache(&donor_cache, s, 3, donor_toks.len);
    const donor_cps = try testing.allocator.alloc(SSMCheckpoint, 4);
    donor_cps[0] = try pcCaptureFed(testing.allocator, s, &xfm, keys, 8, 100.0, 8);
    donor_cps[1] = try pcCaptureFed(testing.allocator, s, &xfm, keys, 16, 160.0, 16);
    donor_cps[2] = try pcCaptureFed(testing.allocator, s, &xfm, keys, 30, 300.0, 30);
    donor_cps[3] = try pcCaptureFed(testing.allocator, s, &xfm, keys, 40, 400.0, 40);
    {
        var live: [3]SSMCacheEntry = .{
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = 4 },
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
        };
        defer pcFreeQsaHybrid(&live);
        try pcQsaFeed(&xfm, &live[0], keys, 40, s);
        try transformer_mod.attachQsaHistoryToLatest(donor_cps, &live, s);
    }
    _ = try hc.commitWithState(&donor_cache, &donor_toks, false, &.{}, donor_cps, null, null);

    var heir_cache = try KVCache.init(testing.allocator, 3);
    defer heir_cache.deinit();
    try testFillCache(&heir_cache, s, 3, heir_toks.len);
    _ = try hc.commitWithState(&heir_cache, &heir_toks, false, &.{}, null, null, null);

    var found = false;
    for (hc.entries.items) |*e| {
        if (e.tokens.len != heir_toks.len or e.tokens[P] != heir_toks[P]) continue;
        found = true;
        const cps = e.ssm_checkpoints orelse return error.TestExpectedEqual;
        for (cps) |*cp| try testing.expect(cp.pos <= P);
    }
    try testing.expect(found);

    var rpos: usize = P - 4;
    while (rpos <= P) : (rpos += 1) {
        var target_cache = try KVCache.init(testing.allocator, 3);
        defer target_cache.deinit();
        var target = pcEmptySsm();
        defer pcFreeQsaHybrid(&target);
        var moe_off: usize = 0;
        const got = try hc.lookupAndRestore(&target_cache, &moe_off, &target, s, heir_toks[0..rpos], false, &.{}, null, null);
        try testing.expect(got.matched > 0);
        try testing.expect(got.matched <= P);
        var cold = pcEmptySsm();
        defer pcFreeQsaHybrid(&cold);
        cold[0].qsa_ratio = 4;
        try pcQsaFeed(&xfm, &cold[0], keys, @intCast(got.matched), s);
        pcQsaExpectViewEqual(s, &target[0], &cold[0], @intCast(got.matched)) catch {
            log.warn("inherit divergence restore mismatch pos={d} restored={d}\n", .{ rpos, got.matched });
            return error.TestExpectedEqual;
        };
    }
}

test "HotPrefixCache: inherit of a greedy continuation stops at the prompt" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const P: usize = 48;
    const prompt_len: usize = P - 1;
    const hd: c_int = 8;
    var xfm: Qwen4Trunk = undefined;
    xfm.outside = null;
    xfm.s = s;
    xfm.allocator = testing.allocator;
    const keys = try pcQsaArangeKeys(s, 80, hd);
    defer _ = mlx.mlx_array_free(keys);

    var donor_toks: [64]u32 = undefined;
    for (&donor_toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var heir_toks: [59]u32 = undefined;
    @memcpy(&heir_toks, donor_toks[0..59]);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;

    var donor_cache = try KVCache.init(testing.allocator, 3);
    defer donor_cache.deinit();
    try testFillCache(&donor_cache, s, 3, donor_toks.len);
    const donor_cps = try testing.allocator.alloc(SSMCheckpoint, 3);
    donor_cps[0] = try pcCaptureFed(testing.allocator, s, &xfm, keys, 19, 190.0, 19);
    donor_cps[1] = try pcCaptureFed(testing.allocator, s, &xfm, keys, @intCast(P), 480.0, 48);
    donor_cps[2] = try pcCaptureFed(testing.allocator, s, &xfm, keys, 64, 640.0, 64);
    {
        var live: [3]SSMCacheEntry = .{
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = 4 },
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
        };
        defer pcFreeQsaHybrid(&live);
        try pcQsaFeed(&xfm, &live[0], keys, 64, s);
        try transformer_mod.attachQsaHistoryToLatest(donor_cps, &live, s);
    }
    _ = try hc.commitWithState(&donor_cache, &donor_toks, false, &.{}, donor_cps, null, null);

    var heir_cache = try KVCache.init(testing.allocator, 3);
    defer heir_cache.deinit();
    try testFillCache(&heir_cache, s, 3, heir_toks.len);
    _ = try hc.commitWithMediaState(&heir_cache, &heir_toks, false, &.{}, 0, null, null, null, prompt_len, null);

    var found = false;
    for (hc.entries.items) |*e| {
        if (e.tokens.len != heir_toks.len) continue;
        found = true;
        const cps = e.ssm_checkpoints orelse return error.TestExpectedEqual;
        for (cps) |*cp| try testing.expect(cp.pos <= prompt_len);
    }
    try testing.expect(found);
}

test "HotPrefixCache: sliced qsa bank apply at backoff matches the full bank at every residue" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const hd: c_int = 8;
    const ratio: c_int = 4;
    const B: usize = 19;
    const H: usize = 80;
    var xfm: Qwen4Trunk = undefined;
    xfm.outside = null;
    xfm.s = s;
    xfm.allocator = testing.allocator;
    const keys = try pcQsaArangeKeys(s, @intCast(H), hd);
    defer _ = mlx.mlx_array_free(keys);

    var live: [3]SSMCacheEntry = .{
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = ratio },
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
    };
    defer pcFreeQsaHybrid(&live);
    try pcQsaFeed(&xfm, &live[0], keys, @intCast(B), s);
    var cps = [_]SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, B, s),
        undefined,
    };
    transformer_mod.ssmFreeQsaState(&live[0]);
    live[0] = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = ratio };
    try pcQsaFeed(&xfm, &live[0], keys, @intCast(H), s);
    cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, H, s);
    defer for (&cps) |*c| c.deinit(testing.allocator);
    try transformer_mod.attachQsaHistoryToLatest(&cps, &live, s);
    if (live[0].aux_state.ctx != null) {
        if (cps[1].layers[0].aux_state.ctx != null) _ = mlx.mlx_array_free(cps[1].layers[0].aux_state);
        cps[1].layers[0].aux_state = try transformer_mod.materializedOwnedCopy(s, live[0].aux_state);
        _ = mlx.mlx_array_eval(cps[1].layers[0].aux_state);
    }

    var cold = pcEmptySsm();
    defer pcFreeQsaHybrid(&cold);
    cold[0].qsa_ratio = ratio;
    try pcQsaFeed(&xfm, &cold[0], keys, @intCast(B), s);

    var from_full = pcEmptySsm();
    defer pcFreeQsaHybrid(&from_full);
    try transformer_mod.restoreSsmCheckpoint(&from_full, &cps[0]);
    transformer_mod.applyQsaHistoryAt(&from_full, &cps[1], B, s, false) catch |err| {
        std.debug.print("sliced-apply residue fail K=full field=apply {s}\n", .{@errorName(err)});
        return err;
    };
    pcQsaExpectViewEqual(s, &from_full[0], &cold[0], @intCast(B)) catch {
        std.debug.print("sliced-apply residue fail K=full field=cold_view hist={d}/{d} blocks={d}\n", .{
            from_full[0].qsa_hist_rows,
            from_full[0].qsa_key_rows,
            from_full[0].qsa_pooled_blocks,
        });
        return error.TestExpectedEqual;
    };

    var K: usize = B + 1;
    while (K < H) : (K += 1) {
        var sliced = try transformer_mod.shareSsmCheckpoint(testing.allocator, &cps[0]);
        defer sliced.deinit(testing.allocator);
        sliced.pos = K;
        try transformer_mod.sliceQsaHistoryOntoCheckpoint(&sliced, &cps[1], K, s);

        var from_sliced = pcEmptySsm();
        defer pcFreeQsaHybrid(&from_sliced);
        try transformer_mod.restoreSsmCheckpoint(&from_sliced, &cps[0]);
        transformer_mod.applyQsaHistoryAt(&from_sliced, &sliced, B, s, false) catch |err| {
            std.debug.print("sliced-apply residue fail K={d} field=apply {s}\n", .{ K, @errorName(err) });
            return err;
        };

        const field = try pcSsmDiffField(s, &from_full, &from_sliced);
        if (field.len != 0) {
            std.debug.print("sliced-apply residue fail K={d} field={s} full_hist={d}/{d} sliced_hist={d}/{d} full_blocks={d} sliced_blocks={d}\n", .{
                K,
                field,
                from_full[0].qsa_hist_rows,
                from_full[0].qsa_key_rows,
                from_sliced[0].qsa_hist_rows,
                from_sliced[0].qsa_key_rows,
                from_full[0].qsa_pooled_blocks,
                from_sliced[0].qsa_pooled_blocks,
            });
            return error.TestExpectedEqual;
        }
        pcQsaExpectViewEqual(s, &from_sliced[0], &cold[0], @intCast(B)) catch {
            std.debug.print("sliced-apply residue fail K={d} field=cold_view\n", .{K});
            return error.TestExpectedEqual;
        };
    }
}

test "HotPrefixCache: heir restore at backoff matches the donor bit for bit" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const hd: c_int = 8;
    const P: usize = 48;
    const backoff: usize = 19;
    const donor_gen: usize = 16;
    const heir_gen: usize = 12;
    const a2_extra: usize = 8;
    var xfm: Qwen4Trunk = undefined;
    xfm.outside = null;
    xfm.s = s;
    xfm.allocator = testing.allocator;

    const donor_len = P + donor_gen;
    const a2_len = donor_len + a2_extra;
    const heir_len = (P - 1) + heir_gen;
    const keys = try pcQsaArangeKeys(s, @intCast(a2_len), hd);
    defer _ = mlx.mlx_array_free(keys);

    var donor_toks: [P + donor_gen]u32 = undefined;
    for (&donor_toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var a2_toks: [P + donor_gen + a2_extra]u32 = undefined;
    @memcpy(a2_toks[0..donor_toks.len], &donor_toks);
    for (a2_toks[donor_toks.len..], 0..) |*t, i| t.* = @intCast(50_000 + i);
    var heir_toks: [(P - 1) + heir_gen]u32 = undefined;
    @memcpy(heir_toks[0 .. P - 1], donor_toks[0 .. P - 1]);
    for (heir_toks[P - 1 ..], 0..) |*t, i| t.* = @intCast(90_000 + i);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;

    var donor_cache = try KVCache.init(testing.allocator, 3);
    defer donor_cache.deinit();
    try testFillCache(&donor_cache, s, 3, donor_toks.len);
    const donor_cps = try testing.allocator.alloc(SSMCheckpoint, 3);
    donor_cps[0] = try pcCaptureFed(testing.allocator, s, &xfm, keys, @intCast(backoff), 190.0, 19);
    donor_cps[1] = try pcCaptureFed(testing.allocator, s, &xfm, keys, @intCast(P), 480.0, 48);
    donor_cps[2] = try pcCaptureFed(testing.allocator, s, &xfm, keys, @intCast(donor_len), 640.0, 64);
    {
        var live: [3]SSMCacheEntry = .{
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = 4 },
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
        };
        defer pcFreeQsaHybrid(&live);
        try pcQsaFeed(&xfm, &live[0], keys, @intCast(donor_len), s);
        try transformer_mod.attachQsaHistoryToLatest(donor_cps, &live, s);
    }
    _ = try hc.commitWithState(&donor_cache, &donor_toks, false, &.{}, donor_cps, null, null);

    var a2_cache = try KVCache.init(testing.allocator, 3);
    defer a2_cache.deinit();
    try testFillCache(&a2_cache, s, 3, a2_toks.len);
    const a2_own = try testing.allocator.alloc(SSMCheckpoint, 1);
    a2_own[0] = try pcCaptureFed(testing.allocator, s, &xfm, keys, @intCast(a2_len), 720.0, 72);
    {
        var live: [3]SSMCacheEntry = .{
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true, .qsa_ratio = 4 },
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
            .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
        };
        defer pcFreeQsaHybrid(&live);
        try pcQsaFeed(&xfm, &live[0], keys, @intCast(a2_len), s);
        try transformer_mod.attachQsaHistoryToLatest(a2_own, &live, s);
    }
    _ = try hc.commitWithState(&a2_cache, &a2_toks, false, &.{}, a2_own, null, null);

    var donor_restored = pcEmptySsm();
    defer pcFreeQsaHybrid(&donor_restored);
    var donor_kv = try KVCache.init(testing.allocator, 3);
    defer donor_kv.deinit();
    var donor_moe: usize = 0;
    const donor_hit = try hc.lookupAndRestore(&donor_kv, &donor_moe, &donor_restored, s, a2_toks[0..P], false, &.{}, null, null);
    try testing.expectEqual(backoff, donor_hit.matched);

    var heir_cache = try KVCache.init(testing.allocator, 3);
    defer heir_cache.deinit();
    try testFillCache(&heir_cache, s, 3, heir_toks.len);
    const heir_own = try testing.allocator.alloc(SSMCheckpoint, 1);
    heir_own[0] = try pcCaptureFed(testing.allocator, s, &xfm, keys, 44, 440.0, 44);
    _ = try hc.commitWithState(&heir_cache, &heir_toks, false, &.{}, heir_own, null, null);

    var heir_restored = pcEmptySsm();
    defer pcFreeQsaHybrid(&heir_restored);
    var heir_kv = try KVCache.init(testing.allocator, 3);
    defer heir_kv.deinit();
    var heir_moe: usize = 0;
    const heir_hit = try hc.lookupAndRestore(&heir_kv, &heir_moe, &heir_restored, s, &heir_toks, false, &.{}, null, null);
    try testing.expectEqual(backoff, heir_hit.matched);

    const field = try pcSsmDiffField(s, &donor_restored, &heir_restored);
    if (field.len != 0) {
        log.warn("heir vs donor restore differed in {s} (donor_pos={d} heir_pos={d} heir_hist={d}/{d} donor_hist={d}/{d})\n", .{
            field,
            donor_hit.matched,
            heir_hit.matched,
            heir_restored[0].qsa_hist_rows,
            heir_restored[0].qsa_key_rows,
            donor_restored[0].qsa_hist_rows,
            donor_restored[0].qsa_key_rows,
        });
        return error.TestExpectedEqual;
    }
    _ = heir_len;
}

test "HotPrefixCache: a verbatim re-send restores at prompt_len-1" {
    const s = mlx.gpuStream();
    var toks: [19]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var live = pcBuildQsaHybrid(s, 18, 100.0);
    defer pcFreeQsaHybrid(&live);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try testFillCache(&cache, s, 3, toks.len);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 2);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 8, s);
    cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, toks.len - 1, s);
    try transformer_mod.attachQsaHistoryToLatest(cps, &live, s);
    _ = try hc.commitWithState(&cache, &toks, false, &.{}, cps, null, null);

    var target_cache = try KVCache.init(testing.allocator, 3);
    defer target_cache.deinit();
    var target = pcEmptySsm();
    defer pcFreeQsaHybrid(&target);
    var moe_off: usize = 0;
    const r = try hc.lookupAndRestore(&target_cache, &moe_off, &target, s, &toks, false, &.{}, null, null);
    try testing.expectEqual(toks.len - 1, r.matched);
    try testing.expect(!r.full_match);
    try testing.expect(transformer_mod.qsaRestoreSatisfiesForward(&target, r.matched));
}

test "HotPrefixCache: a hybrid full-prefix extend checks out under SSD-first" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    restore_move_override = true;
    defer restore_move_override = null;
    var toks: [10]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var prompt: [12]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(i + 1);
    var live = pcBuildQsaHybrid(s, 8, 100.0);
    defer pcFreeQsaHybrid(&live);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.ssd_first = true;
    defer hc.deinit();
    hc.qsa_history_required = true;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try testFillCache(&cache, s, 3, toks.len);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 8, s);
    try transformer_mod.attachQsaHistoryToLatest(cps, &live, s);
    _ = try hc.commitWithState(&cache, &toks, false, &.{}, cps, null, null);

    var slot = try KVCache.init(testing.allocator, 3);
    defer slot.deinit();
    var target = pcEmptySsm();
    defer pcFreeQsaHybrid(&target);
    var moe_off: usize = 0;
    const r = try hc.lookupAndRestoreForSlot(&slot, &moe_off, &target, s, &prompt, false, &.{}, null, null, 0xA11CE);
    try testing.expect(r.matched > 0);
    try testing.expect(r.checked_out);
    try testing.expectEqual(@as(?usize, 0xA11CE), hc.entries.items[0].checked_out_by);
}

test "HotPrefixCache: walk-down restores the higher covering checkpoint, not a lower one" {
    const s = mlx.gpuStream();
    var toks: [20]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var live = pcBuildQsaHybrid(s, 16, 100.0);
    defer pcFreeQsaHybrid(&live);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try testFillCache(&cache, s, 3, toks.len);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 2);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 8, s);
    cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 16, s);
    try transformer_mod.attachQsaHistoryToLatest(cps, &live, s);
    _ = try hc.commitWithState(&cache, &toks, false, &.{}, cps, null, null);

    var target_cache = try KVCache.init(testing.allocator, 3);
    defer target_cache.deinit();
    var target = pcEmptySsm();
    defer pcFreeQsaHybrid(&target);
    var moe_off: usize = 0;
    const r = try hc.lookupAndRestore(&target_cache, &moe_off, &target, s, &toks, false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 16), r.matched);
    try testing.expect(target[0].qsa_pooled.ctx != null);
}

test "HotPrefixCache: skip set on the cache without a lookup does not poison the next request" {
    const s = mlx.gpuStream();
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try testFillCache(&cache, s, 3, tokens.len);
    var live = pcBuildQsaHybrid(s, 10, 100.0);
    defer pcFreeQsaHybrid(&live);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 8, s);
    try transformer_mod.attachQsaHistoryToLatest(cps, &live, s);
    _ = try hc.commitWithState(&cache, &tokens, false, &.{}, cps, null, null);

    var target_cache = try KVCache.init(testing.allocator, 3);
    defer target_cache.deinit();
    var target = pcEmptySsm();
    defer pcFreeQsaHybrid(&target);
    var moe_off: usize = 0;
    const skipped = try hc.lookupAndRestoreWithMedia(&target_cache, &moe_off, &target, s, &tokens, false, &.{}, null, null, null, true);
    try testing.expectEqual(@as(usize, 0), skipped.matched);
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var target2 = pcEmptySsm();
    defer pcFreeQsaHybrid(&target2);
    var moe2: usize = 0;
    const leaked = try hc.lookupAndRestoreWithMedia(&cache2, &moe2, &target2, s, &tokens, false, &.{}, null, null, null, false);
    try testing.expect(leaked.matched > 0);
}

test "HotPrefixCache: skip_prefix_cache lookup is cold even when a covering entry exists" {
    const s = mlx.gpuStream();
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try testFillCache(&cache, s, 3, tokens.len);
    var live = pcBuildQsaHybrid(s, 10, 100.0);
    defer pcFreeQsaHybrid(&live);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 8, s);
    try transformer_mod.attachQsaHistoryToLatest(cps, &live, s);
    _ = try hc.commitWithState(&cache, &tokens, false, &.{}, cps, null, null);

    var target_cache = try KVCache.init(testing.allocator, 3);
    defer target_cache.deinit();
    var target = pcEmptySsm();
    defer pcFreeQsaHybrid(&target);
    var moe_off: usize = 0;
    const skipped = try hc.lookupAndRestoreWithMedia(&target_cache, &moe_off, &target, s, &tokens, false, &.{}, null, null, null, true);
    try testing.expectEqual(@as(usize, 0), skipped.matched);

    var target2 = pcEmptySsm();
    defer pcFreeQsaHybrid(&target2);
    var moe2: usize = 0;
    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    const second = try hc.lookupAndRestore(&cache2, &moe2, &target2, s, &tokens, false, &.{}, null, null);
    try testing.expect(second.matched > 0);
}

test "HotPrefixCache: a skipped lookup of a covering prompt matches a cold cache" {
    const s = mlx.gpuStream();
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try testFillCache(&cache, s, 3, tokens.len);
    var live = pcBuildQsaHybrid(s, 10, 100.0);
    defer pcFreeQsaHybrid(&live);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 8, s);
    try transformer_mod.attachQsaHistoryToLatest(cps, &live, s);
    _ = try hc.commitWithState(&cache, &tokens, false, &.{}, cps, null, null);

    var skipped_cache = try KVCache.init(testing.allocator, 3);
    defer skipped_cache.deinit();
    var skipped_ssm = pcEmptySsm();
    defer pcFreeQsaHybrid(&skipped_ssm);
    var skip_off: usize = 7;
    const skipped = try hc.lookupAndRestoreWithMedia(&skipped_cache, &skip_off, &skipped_ssm, s, &tokens, false, &.{}, null, null, null, true);

    var cold = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer cold.deinit();
    cold.qsa_history_required = true;
    var cold_cache = try KVCache.init(testing.allocator, 3);
    defer cold_cache.deinit();
    var cold_ssm = pcEmptySsm();
    defer pcFreeQsaHybrid(&cold_ssm);
    var cold_off: usize = 7;
    const cold_r = try cold.lookupAndRestore(&cold_cache, &cold_off, &cold_ssm, s, &tokens, false, &.{}, null, null);
    try testing.expectEqual(cold_r.matched, skipped.matched);
    try testing.expectEqual(cold_off, skip_off);
    try testing.expectEqual(@as(usize, 0), skipped.matched);
}

test "HotPrefixCache: dropping a disk hybrid restore poisons that disk entry" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-qsa-poison", 0, 128);
        defer hc.deinit();
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try testFillCache(&cache, s, 3, 600);
        var src256 = pcBuildHybrid(s, 100.0, 500.0);
        defer pcFreeHybrid(&src256);
        var src512 = pcBuildHybrid(s, 300.0, 700.0);
        defer pcFreeHybrid(&src512);
        const cps = try testing.allocator.alloc(SSMCheckpoint, 2);
        cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src256, 256, s);
        cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src512, 512, s);
        _ = try hc.commitWithSsm(&cache, &tokens, false, cps, null, null);
        hc.flushPendingDisk(s);
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    }

    var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-qsa-poison", 0, 128);
    defer hc2.deinit();
    try testing.expectEqual(@as(usize, 0), hc2.entryCount());
    try testing.expectEqual(@as(usize, 1), hc2.disk.?.entryCount());
    const disk_id = hc2.disk.?.entries.items[0].id;

    var cache2 = try KVCache.init(testing.allocator, 3);
    defer cache2.deinit();
    var ssm2 = pcEmptySsm();
    defer pcFreeHybrid(&ssm2);
    var moe_off: usize = 0;
    const res = try hc2.lookupAndRestore(&cache2, &moe_off, &ssm2, s, &tokens, false, &.{}, null, null);
    try testing.expect(res.matched > 0);
    try testing.expect(hc2.dropLastRestored());
    try testing.expect(hc2.disk.?.entryPoisoned(disk_id));

    var cache3 = try KVCache.init(testing.allocator, 3);
    defer cache3.deinit();
    var ssm3 = pcEmptySsm();
    defer pcFreeHybrid(&ssm3);
    var moe3: usize = 0;
    const res3 = try hc2.lookupAndRestore(&cache3, &moe3, &ssm3, s, &tokens, false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 0), res3.matched);
}

test "HotPrefixCache: inherit-branch QSA invariant drop unbills the dropped SSM bytes" {
    const s = mlx.gpuStream();
    var donor_toks: [30]u32 = undefined;
    for (&donor_toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var heir_toks: [19]u32 = undefined;
    @memcpy(heir_toks[0..17], donor_toks[0..17]);
    heir_toks[17] = 900;
    heir_toks[18] = 901;

    var live = pcBuildQsaHybrid(s, 17, 100.0);
    defer pcFreeQsaHybrid(&live);
    var ctrl = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer ctrl.deinit();
    var ctrl_cache = try KVCache.init(testing.allocator, 3);
    defer ctrl_cache.deinit();
    try testFillCache(&ctrl_cache, s, 3, heir_toks.len);
    _ = try ctrl.commitWithState(&ctrl_cache, &heir_toks, false, &.{}, null, null, null);
    const snap_only = ctrl.entries.items[0].kv_bytes;

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    var donor_cache = try KVCache.init(testing.allocator, 3);
    defer donor_cache.deinit();
    try testFillCache(&donor_cache, s, 3, donor_toks.len);
    const donor_cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    donor_cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 17, s);
    for (donor_cps[0].layers) |*l| {
        if (l.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(l.qsa_pooled);
        l.qsa_pooled = .{ .ctx = null };
    }
    _ = try hc.commitWithState(&donor_cache, &donor_toks, false, &.{}, donor_cps, null, null);

    hc.qsa_history_required = true;
    var heir_live = pcBuildQsaHybrid(s, 19, 100.0);
    defer pcFreeQsaHybrid(&heir_live);
    var heir_cache = try KVCache.init(testing.allocator, 3);
    defer heir_cache.deinit();
    try testFillCache(&heir_cache, s, 3, heir_toks.len);
    const heir_own = try testing.allocator.alloc(SSMCheckpoint, 1);
    heir_own[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &heir_live, 18, s);
    for (heir_own[0].layers) |*l| {
        if (l.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(l.qsa_pooled);
        l.qsa_pooled = .{ .ctx = null };
    }
    _ = try hc.commitWithState(&heir_cache, &heir_toks, false, &.{}, heir_own, null, null);

    var found = false;
    for (hc.entries.items) |*e| {
        if (e.tokens.len != heir_toks.len) continue;
        found = true;
        try testing.expect(e.ssm_checkpoints == null);
        try testing.expectEqual(@as(u64, 0), e.ssm_bytes);
        try testing.expectEqual(snap_only, e.kv_bytes);
    }
    try testing.expect(found);
}

test "HotPrefixCache: shedding the oldest QSA bank with no lower destination drops the list" {
    const s = mlx.gpuStream();
    var toks: [30]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(i + 1);
    var live = pcBuildQsaHybrid(s, 8, 100.0);
    defer pcFreeQsaHybrid(&live);
    var live2 = pcBuildQsaHybrid(s, 25, 200.0);
    defer pcFreeQsaHybrid(&live2);
    var probe = try KVCache.init(testing.allocator, 3);
    defer probe.deinit();
    try testFillCache(&probe, s, 3, toks.len);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.qsa_history_required = true;
    hc.ssm_checkpoint_max = 8;
    const cps = try testing.allocator.alloc(SSMCheckpoint, 2);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 8, s);
    cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live2, 25, s);
    try transformer_mod.attachQsaHistoryToLatest(cps[0..1], &live, s);
    for (cps[1].layers) |*l| {
        if (l.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(l.qsa_pooled);
        l.qsa_pooled = .{ .ctx = null };
    }
    _ = try hc.commitWithState(&probe, &toks, false, &.{}, cps, null, null);
    hc.max_kv_bytes = 1;
    hc.shedCheckpointsToFit();
    try testing.expect(hc.entryCount() == 1);
    try testing.expect(hc.entries.items[0].ssm_checkpoints == null);
}

test "HotPrefixCache: a QSA-required restore without indexer history is a miss even when forward-satisfy is vacuous" {
    const s = mlx.gpuStream();
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    var cache = try KVCache.init(testing.allocator, 3);
    defer cache.deinit();
    try testFillCache(&cache, s, 3, tokens.len);
    var live = pcBuildHybrid(s, 123.0, 456.0);
    defer pcFreeHybrid(&live);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 8, s);
    _ = try hc.commitWithState(&cache, &tokens, false, &.{}, cps, null, null);
    hc.qsa_history_required = true;

    var target_cache = try KVCache.init(testing.allocator, 3);
    defer target_cache.deinit();
    var target = pcEmptySsm();
    defer pcFreeHybrid(&target);
    var moe_off: usize = 0;
    const r = try hc.lookupAndRestore(&target_cache, &moe_off, &target, s, &tokens, false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 0), r.matched);
}

test "prefix cache: a hybrid miss with a raw token match names itself" {
    // The silent null: `findBestRestorableMatch` rejects every candidate that
    // has no SSM checkpoint at or below its shared prefix, so the lookup can
    // return null with a LONG raw match behind it — and the `match == null`
    // arm logged nothing at all. `missKind` is the seam: a genuinely cold
    // cache stays quiet, an expensive miss gets a line.
    try testing.expectEqual(MissKind.cold, missKind(0, 0));
    try testing.expectEqual(MissKind.cold, missKind(0, 100_000));
    try testing.expectEqual(MissKind.cold, missKind(3, 0));
    // Below the commit floor there was never a prefix worth restoring.
    try testing.expectEqual(MissKind.cold, missKind(3, MIN_CANCELLED_COMMIT_TOKENS - 1));
    // At and above it, a cold prefill of that many tokens owes an explanation.
    try testing.expectEqual(MissKind.no_checkpoint, missKind(1, MIN_CANCELLED_COMMIT_TOKENS));
    try testing.expectEqual(MissKind.no_checkpoint, missKind(4, 393_000));
}

test "prefix cache: an inherited checkpoint SHARES the donor's buffers and is budget-bounded" {
    // The two claims inheritance rests on. (1) Sharing: a clone must outlive
    // the donor — the ladder's whole point is that evicting the entry we
    // inherited from frees nothing the inheritor still needs. (2) Bounding:
    // the per-entry accounting bills shared bytes again, so an unbounded
    // inherit could book an entry past a hard cap; the clone takes the
    // HIGHEST positions that fit and stops.
    const s = mlx.gpuStream();

    var srcs: [3][3]SSMCacheEntry = undefined;
    for (&srcs, 0..) |*e, i| {
        const f: f64 = @floatFromInt(i + 1);
        e.* = pcBuildHybrid(s, 100.0 * f, 500.0 * f);
    }
    defer {
        for (&srcs) |*e| pcFreeHybrid(e);
    }

    const donor = try testing.allocator.alloc(SSMCheckpoint, 3);
    for (donor, 0..) |*c, i| {
        c.* = try transformer_mod.captureSsmCheckpoint(testing.allocator, &srcs[i], (i + 1) * 8, s);
    }
    const one = transformer_mod.ssmCheckpointBytes(&donor[0]);

    // Unbounded, limit past everything: all three, ascending.
    {
        const all = (try HotPrefixCache.cloneCheckpointsUpTo(testing.allocator, donor, 100, null)).?;
        defer {
            for (all) |*c| c.deinit(testing.allocator);
            testing.allocator.free(all);
        }
        try testing.expectEqual(@as(usize, 3), all.len);
        try testing.expectEqual(@as(usize, 8), all[0].pos);
        try testing.expectEqual(@as(usize, 24), all[2].pos);
    }

    // A position past the shared prefix describes state this prompt never
    // reached and must not be inherited.
    {
        const two = (try HotPrefixCache.cloneCheckpointsUpTo(testing.allocator, donor, 16, null)).?;
        defer {
            for (two) |*c| c.deinit(testing.allocator);
            testing.allocator.free(two);
        }
        try testing.expectEqual(@as(usize, 2), two.len);
        try testing.expectEqual(@as(usize, 16), two[1].pos);
    }

    // Budget for one and a half: the HIGHEST reachable position wins.
    {
        const one_only = (try HotPrefixCache.cloneCheckpointsUpTo(testing.allocator, donor, 100, one + one / 2)).?;
        defer {
            for (one_only) |*c| c.deinit(testing.allocator);
            testing.allocator.free(one_only);
        }
        try testing.expectEqual(@as(usize, 1), one_only.len);
        try testing.expectEqual(@as(usize, 24), one_only[0].pos);
    }
    // Nothing fits: null, never an empty slice the caller must special-case.
    try testing.expectEqual(@as(?[]SSMCheckpoint, null), try HotPrefixCache.cloneCheckpointsUpTo(testing.allocator, donor, 100, 0));

    // (1) The clone outlives the donor. Free the donor list entirely, then
    // read the shared state back — a copy would be fine here too, but a
    // DANGLING handle would not, and the restore below is what the ladder's
    // next rung actually does.
    const kept = (try HotPrefixCache.cloneCheckpointsUpTo(testing.allocator, donor, 100, null)).?;
    defer {
        for (kept) |*c| c.deinit(testing.allocator);
        testing.allocator.free(kept);
    }
    for (donor) |*c| c.deinit(testing.allocator);
    testing.allocator.free(donor);

    var dst = pcEmptySsm();
    defer pcFreeHybrid(&dst);
    try transformer_mod.restoreSsmCheckpoint(&dst, &kept[1]);
    try testing.expectEqual(@as(f32, 200.0), pcSsmVal(dst[0].conv_state, 0, s));
    try testing.expectEqual(@as(f32, 1000.0), pcSsmVal(dst[0].ssm_state, 0, s));
}

test "evictLruToAdmit: oldest first, never the entry THIS request restored, and shared bytes are not counted as freed" {
    // "Most recently used" is not "the entry this request restored", and a restored entry's
    // shared buffers return nothing to the allocator when evicted.
    const s = mlx.gpuStream();
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();

    var toks_a: [4096]u32 = undefined;
    for (&toks_a, 0..) |*t, i| t.* = @intCast(i + 1);
    var toks_b: [4096]u32 = undefined;
    for (&toks_b, 0..) |*t, i| t.* = @intCast(i + 1_000_001);
    var toks_c: [4096]u32 = undefined;
    for (&toks_c, 0..) |*t, i| t.* = @intCast(i + 2_000_001);

    inline for (.{ &toks_a, &toks_b, &toks_c }) |toks| {
        var cache = try KVCache.init(testing.allocator, 8);
        defer cache.deinit();
        try testFillCache(&cache, s, 8, 4096);
        // Materialize before committing: an unevaluated cache owns no Metal buffer at all.
        for (cache.entries) |*e| {
            if (e.keys.ctx != null) _ = mlx.mlx_array_eval(e.keys);
            if (e.values.ctx != null) _ = mlx.mlx_array_eval(e.values);
        }
        _ = try hc.commit(&cache, toks, false);
    }
    try testing.expectEqual(@as(usize, 3), hc.entryCount());
    var live_resident: usize = 0;
    _ = mlx.mlx_get_active_memory(&live_resident);
    try testing.expect(live_resident > 4 * 1024 * 1024);

    // This request restores B, the middle entry. The target cache stays alive: that is what makes B shared.
    var live_b = try KVCache.init(testing.allocator, 8);
    defer live_b.deinit();
    var moe_off: usize = 0;
    const hit = try hc.lookupAndRestore(&live_b, &moe_off, null, s, &toks_b, false, &.{}, null, null);
    try testing.expect(hit.full_match);
    try testing.expect(hc.last_restored_used != null);

    const Never = struct {
        fn call(ctx: ?*anyopaque) bool {
            _ = ctx;
            return false;
        }
    };
    const rep = hc.evictLruToAdmit(458_832, null, Never.call, true);
    try testing.expect(!rep.admitted);
    try testing.expectEqual(@as(usize, 2), rep.entries); // A and C, oldest first
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    var probe_cache = try KVCache.init(testing.allocator, 8);
    defer probe_cache.deinit();
    var off2: usize = 0;
    const still_b = try hc.lookupAndRestore(&probe_cache, &off2, null, s, &toks_b, false, &.{}, null, null);
    try testing.expect(still_b.full_match);
    // An exclusive eviction may return MORE than it was billed (capacity rounding).
    try testing.expect(rep.bytes > 0);
    try testing.expect(rep.bytes * HotPrefixCache.SHARED_RETURN_DIVISOR >= rep.accounted_bytes);
    try testing.expect(!rep.shared_stop);

    // Unprotected, B goes too, and the allocator gets ~nothing back, which the pass notices.
    const rest = hc.evictLruToAdmit(458_832, null, Never.call, false);
    try testing.expect(!rest.admitted);
    try testing.expectEqual(@as(usize, 0), hc.entryCount());
    try testing.expect(rest.accounted_bytes > 0);
    try testing.expect(rest.bytes * HotPrefixCache.SHARED_RETURN_DIVISOR < rest.accounted_bytes);
    try testing.expect(rest.shared_stop);
}

test "evictLruToAdmit: past an entry a finished request still shares, the awaited ones are tried before a refusal" {
    const s = mlx.gpuStream();
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    var toks: [2][4097]u32 = undefined;
    for (&toks, 0..) |*ids, c| for (ids, 0..) |*t, i| {
        t.* = @intCast(1_000_000 * c + i + 1);
    };
    for (&toks) |*ids| {
        var cache = try KVCache.init(testing.allocator, 8);
        defer cache.deinit();
        try testFillCache(&cache, s, 8, 4096);
        for (cache.entries) |*e| for ([_]mlx.mlx_array{ e.keys, e.values }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_eval(x);
        };
        _ = try hc.commit(&cache, ids[0..4096], false);
    }
    // The newer entry is shared; a waiting request goes on from the older one.
    var live = try KVCache.init(testing.allocator, 8);
    defer live.deinit();
    var off: usize = 0;
    _ = try hc.lookupAndRestore(&live, &off, null, s, toks[1][0..4096], false, &.{}, null, null);
    hc.awaitEntry(.{ .ids = &toks[0] }, 1);
    const Need = struct {
        fn fits(ctx: ?*anyopaque) bool {
            return system.memoryNow().active <= @as(*const u64, @ptrCast(@alignCast(ctx.?))).*;
        }
    };
    var limit: u64 = system.memoryNow().active - hc.entries.items[0].kv_bytes / 2;
    const report = hc.evictLruToAdmit(8192, &limit, Need.fits, false);
    try testing.expect(report.admitted and report.shared_stop);
    try testing.expectEqual(@as(usize, 2), report.entries);
}

test "a trivial share of a whole session is a LIEN, and the admission pass gets the entry back" {
    // Live shape: a cold 786k prompt shared eleven tokens with the one resident 524k entry, the
    // restore shared the whole 11.5 GB into the slot, and the admission pass could not touch it.
    const t = testing;
    try t.expect(23_692 > 14_713); // refused
    try t.expect(14_713 + 11_476 >= 23_692); // admitted

    const MB: u64 = 1 << 20;
    const floor = HotPrefixCache.RESTORE_PIN_MIN_BYTES;
    try t.expect(HotPrefixCache.restoreWouldPinEntry(11_476 * MB, floor, 524_464, 11));
    try t.expect(!HotPrefixCache.restoreWouldPinEntry(11_476 * MB, floor, 524_464, 100_000));
    try t.expect(!HotPrefixCache.restoreWouldPinEntry(60 * MB, floor, 218, 11));

    const s = mlx.gpuStream();
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.ssd_first = true; // the arm this was measured on
    hc.restore_pin_min_bytes = 1 << 20; // a 2 MB entry stands in for 11.5 GB

    var session: [4096]u32 = undefined;
    for (&session, 0..) |*x, i| x.* = @intCast(i + 1);
    var cold: [4096]u32 = undefined;
    for (&cold, 0..) |*x, i| x.* = if (i < 11) @as(u32, @intCast(i + 1)) else @intCast(i + 5_000_001);

    // One cache: the slot that served the session is handed the next request.
    var slot_cache = try KVCache.init(testing.allocator, 8);
    defer slot_cache.deinit();
    try testFillCache(&slot_cache, s, 8, 4096);
    for (slot_cache.entries) |*e| {
        if (e.keys.ctx != null) _ = mlx.mlx_array_eval(e.keys);
        if (e.values.ctx != null) _ = mlx.mlx_array_eval(e.values);
    }
    _ = try hc.commit(&slot_cache, &session, false);
    try t.expectEqual(@as(usize, 1), hc.entryCount());
    try t.expect(hc.entries.items[0].kv_bytes > hc.restore_pin_min_bytes);

    var moe_off: usize = 0;
    const hit = try hc.lookupAndRestore(&slot_cache, &moe_off, null, s, &cold, false, &.{}, null, null);

    // Declined: eleven rows are not worth a lien on the session.
    try t.expectEqual(@as(usize, 0), hit.matched);
    try t.expect(!hit.full_match);
    try t.expectEqual(@as(usize, 0), moe_off);
    try t.expect(hc.last_restored_used == null);
    try t.expectEqual(@as(usize, 0), slot_cache.step);

    // ...so the admission pass reclaims it, and reclaims real bytes.
    const Fits = struct {
        fn call(ctx: ?*anyopaque) bool {
            const cache: *HotPrefixCache = @ptrCast(@alignCast(ctx.?));
            return cache.entryCount() == 0;
        }
    };
    const rep = hc.evictLruToAdmit(786_369, &hc, Fits.call, true);
    try t.expect(rep.admitted);
    try t.expectEqual(@as(usize, 1), rep.entries);
    try t.expect(rep.bytes > 0);
    try t.expect(!rep.shared_stop);
}

test "a PROPORTIONATE share still restores, and is still protected" {
    // The inverse: an entry a request genuinely continues hands back most of what it pins.
    const t = testing;
    const s = mlx.gpuStream();
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.ssd_first = true;
    hc.restore_pin_min_bytes = 1 << 20;

    var session: [4096]u32 = undefined;
    for (&session, 0..) |*x, i| x.* = @intCast(i + 1);
    var warm: [4096]u32 = undefined;
    for (&warm, 0..) |*x, i| x.* = if (i < 2048) @as(u32, @intCast(i + 1)) else @intCast(i + 5_000_001);

    var src_cache = try KVCache.init(testing.allocator, 8);
    defer src_cache.deinit();
    try testFillCache(&src_cache, s, 8, 4096);
    for (src_cache.entries) |*e| {
        if (e.keys.ctx != null) _ = mlx.mlx_array_eval(e.keys);
        if (e.values.ctx != null) _ = mlx.mlx_array_eval(e.values);
    }
    _ = try hc.commit(&src_cache, &session, false);

    var slot_cache = try KVCache.init(testing.allocator, 8);
    defer slot_cache.deinit();
    var moe_off: usize = 0;
    const hit = try hc.lookupAndRestore(&slot_cache, &moe_off, null, s, &warm, false, &.{}, null, null);
    try t.expectEqual(@as(usize, 2048), hit.matched);
    try t.expect(hc.last_restored_used != null);

    const Never = struct {
        fn call(ctx: ?*anyopaque) bool {
            _ = ctx;
            return false;
        }
    };
    const rep = hc.evictLruToAdmit(786_369, null, Never.call, true);
    try t.expectEqual(@as(usize, 0), rep.entries);
    try t.expectEqual(@as(usize, 1), hc.entryCount());

    // The rule is SSD-first's. Off it, even the lien restores.
    var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc2.deinit();
    hc2.restore_pin_min_bytes = 1 << 20;
    var src2 = try KVCache.init(testing.allocator, 8);
    defer src2.deinit();
    try testFillCache(&src2, s, 8, 4096);
    _ = try hc2.commit(&src2, &session, false);
    var cold: [4096]u32 = undefined;
    for (&cold, 0..) |*x, i| x.* = if (i < 11) @as(u32, @intCast(i + 1)) else @intCast(i + 6_000_001);
    var slot2 = try KVCache.init(testing.allocator, 8);
    defer slot2.deinit();
    var off2: usize = 0;
    const hit2 = try hc2.lookupAndRestore(&slot2, &off2, null, s, &cold, false, &.{}, null, null);
    try t.expectEqual(@as(usize, 11), hit2.matched);
}

test "probes: every eviction records its bill and what the allocator returned; a shared entry returns nothing; a checkout is counted" {
    const s = mlx.gpuStream();
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    var toks_a: [4096]u32 = undefined;
    for (&toks_a, 0..) |*t, i| t.* = @intCast(i + 1);
    var toks_b: [4096]u32 = undefined;
    for (&toks_b, 0..) |*t, i| t.* = @intCast(i + 1_000_001);
    inline for (.{ &toks_a, &toks_b }) |toks| {
        var cache = try KVCache.init(testing.allocator, 8);
        defer cache.deinit();
        try testFillCache(&cache, s, 8, 4096);
        for (cache.entries) |*e| {
            if (e.keys.ctx != null) _ = mlx.mlx_array_eval(e.keys);
            if (e.values.ctx != null) _ = mlx.mlx_array_eval(e.values);
        }
        _ = try hc.commit(&cache, toks, false);
    }
    try testing.expectEqual(@as(u64, 0), hc.evicted_billed_bytes);

    // A is exclusive: the commit path's evictor gets its bytes back.
    try testing.expect(hc.evictOneForCapacity("byte budget", null, null, null));
    const billed_a = hc.evicted_billed_bytes;
    try testing.expect(billed_a > 1 << 20);
    try testing.expect(hc.evicted_live_bytes * HotPrefixCache.SHARED_RETURN_DIVISOR >= billed_a);

    // B is restored into a live cache first: its eviction is billed in full and returns nothing.
    var live_b = try KVCache.init(testing.allocator, 8);
    defer live_b.deinit();
    var moe_off: usize = 0;
    try testing.expect((try hc.lookupAndRestore(&live_b, &moe_off, null, s, &toks_b, false, &.{}, null, null)).full_match);
    const live_a = hc.evicted_live_bytes;
    try testing.expect(hc.evictOneForCapacity("byte budget", null, null, null));
    try testing.expectEqual(@as(usize, 0), hc.entryCount());
    try testing.expect(hc.evicted_billed_bytes - billed_a > 1 << 20);
    try testing.expect((hc.evicted_live_bytes - live_a) * HotPrefixCache.SHARED_RETURN_DIVISOR < hc.evicted_billed_bytes - billed_a);

    // A checkout is counted with its bytes, and an idle check remembers it.
    restore_move_override = true;
    defer restore_move_override = null;
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var prompt: [608]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(i + 7);
    var moved = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    moved.ssd_first = true;
    defer moved.deinit();
    try testCheckoutCache(&moved, s, &tokens, 4096);
    try testing.expectEqual(HotPrefixCache.CheckedOut{}, moved.checkedOut());
    var slot = try KVCache.init(testing.allocator, 1);
    defer slot.deinit();
    var off: usize = 0;
    _ = try moved.lookupAndRestoreForSlot(&slot, &off, null, s, &prompt, false, &.{}, null, null, 42);
    try testing.expectEqual(HotPrefixCache.CheckedOut{ .entries = 1, .bytes = moved.entries.items[0].kv_bytes }, moved.checkedOut());
    moved.noteIdle();
    try testing.expectEqual(@as(u32, 1), moved.idle_checked_out);
}

test "probes: a snapshot parked for the SSD tier is counted while it waits and gone once it lands" {
    const s = mlx.gpuStream();
    var a_tokens: [1200]u32 = undefined;
    for (&a_tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 1200);
    var probe = try cache.snapshot();
    const row_bytes = HotPrefixCache.snapshotRows(&probe).width;
    probe.deinit();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var hc = try testBoundedSsdFirst(&tmp, &buf, row_bytes);
    defer hc.deinit();
    try testing.expectEqual(@as(u64, 0), hc.parkedBytes());
    _ = try hc.commit(&cache, &a_tokens, false);
    // The holder keeps the whole live snapshot, and `residentBytes` bills none of it.
    try testing.expect(hc.pending_disk != null);
    try testing.expect(hc.parkedBytes() >= row_bytes * 1200);
    var flushes: usize = 0;
    while ((hc.pending_disk != null or hc.finishing_disk != null) and flushes < 64) : (flushes += 1) hc.flushPendingDisk(s);
    try testing.expectEqual(@as(u64, 0), hc.parkedBytes());
}

test "a 0-token outcome is not a restore: no LRU bump, no protection, and the entry stays evictable" {
    // A 0-token restore outcome used to leave `last_restored_used` set, shielding a fully
    // reclaimable entry from the admission pass trying to admit the request its miss condemned.
    const t = testing;
    const s = mlx.gpuStream();
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.ssd_first = true;
    // The qwen4_exp arm: the indexer history travels with the KV or the
    // restore is a miss (`MtpHeadQsaHistoryGap`).
    hc.qsa_history_required = true;

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*x, i| x.* = @intCast(i + 7);

    // A DECOY, committed first so it is the LRU victim the pass should take.
    var decoy_ids: [600]u32 = undefined;
    for (&decoy_ids, 0..) |*x, i| x.* = @intCast(i + 900_007);
    var decoy_cache = try KVCache.init(testing.allocator, 3);
    defer decoy_cache.deinit();
    try testFillCache(&decoy_cache, s, 3, 600);
    _ = try hc.commit(&decoy_cache, &decoy_ids, false);

    // The hybrid entry: KV plus one SSM checkpoint, and NO QSA history on it.
    var src = try KVCache.init(testing.allocator, 3);
    defer src.deinit();
    try testFillCache(&src, s, 3, 600);
    var src512 = pcBuildHybrid(s, 300.0, 700.0);
    defer pcFreeHybrid(&src512);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src512, 512, s);
    _ = try hc.commitWithSsm(&src, &tokens, false, cps, null, null);
    try t.expectEqual(@as(usize, 2), hc.entryCount());
    const hybrid_idx: usize = 1;
    const used_before = hc.entries.items[hybrid_idx].last_used;

    var slot_cache = try KVCache.init(testing.allocator, 3);
    defer slot_cache.deinit();
    var ssm = pcEmptySsm();
    defer pcFreeHybrid(&ssm);
    var moe_off: usize = 0;
    const hit = try hc.lookupAndRestoreWithMedia(&slot_cache, &moe_off, &ssm, s, &tokens, false, &.{}, null, null, 0xF5, false);

    // The outcome: nothing delivered.
    try t.expectEqual(@as(usize, 0), hit.matched);
    try t.expect(!hit.full_match);
    try t.expect(!hit.checked_out);
    try t.expectEqual(@as(usize, 0), moe_off);
    try t.expectEqual(@as(usize, 0), slot_cache.step);

    // ...therefore nothing to protect, nothing to promote, and nothing
    // checked out to another slot.
    try t.expect(hc.last_restored_used == null);
    try t.expectEqual(used_before, hc.entries.items[hybrid_idx].last_used);
    try t.expectEqual(@as(?usize, null), hc.entries.items[hybrid_idx].checked_out_by);

    // The admission pass takes the decoy first, then the entry that delivered nothing.
    const Fits = struct {
        fn call(ctx: ?*anyopaque) bool {
            const cache: *HotPrefixCache = @ptrCast(@alignCast(ctx.?));
            return cache.entryCount() == 0;
        }
    };
    const rep = hc.evictLruToAdmit(600_000, &hc, Fits.call, true);
    try t.expect(rep.admitted);
    try t.expectEqual(@as(usize, 2), rep.entries);
}

test "the lien weighs the share a restore DELIVERS, not the one it matched" {
    // `findBestRestorableMatch` returns the raw token match but the restore clamps to the highest
    // checkpoint, so `restoreWouldPinEntry` weighing `shared` let a 100k match that delivers 1,024
    // rows pin 11.5 GB.
    const t = testing;

    // The decision, pure. Pure attention delivers what it matched.
    try t.expectEqual(@as(usize, 100_000), HotPrefixCache.deliverableShare(null, false, 100_000));
    // A hybrid delivers its checkpoint, and nothing without one. (One
    // null-handle layer: `highestCheckpointAtOrBelow` skips a zero-layer stub.)
    var pure_layers = [_]transformer_mod.SSMCacheEntrySnapshot{.{
        .conv_state = .{ .ctx = null },
        .ssm_state = .{ .ctx = null },
        .initialized = false,
    }};
    var cps_pure = [_]SSMCheckpoint{.{ .pos = 1024, .layers = &pure_layers }};
    try t.expectEqual(@as(usize, 1024), HotPrefixCache.deliverableShare(&cps_pure, true, 100_000));
    try t.expectEqual(@as(usize, 0), HotPrefixCache.deliverableShare(&cps_pure, true, 512));
    try t.expectEqual(@as(usize, 0), HotPrefixCache.deliverableShare(null, true, 100_000));

    // ...and the lien test at the live numbers, both ways round.
    const MB: u64 = 1 << 20;
    const floor = HotPrefixCache.RESTORE_PIN_MIN_BYTES;
    // The raw share alone acquits it...
    try t.expect(!HotPrefixCache.restoreWouldPinEntry(11_476 * MB, floor, 524_464, 100_000));
    // ...the deliverable share convicts it.
    try t.expect(HotPrefixCache.restoreWouldPinEntry(11_476 * MB, floor, 524_464, HotPrefixCache.deliverableShare(&cps_pure, true, 100_000)));

    // One hybrid entry, a prompt sharing 400 of 600 tokens, whose only checkpoint is at 8.
    const s = mlx.gpuStream();
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    hc.ssd_first = true;
    hc.restore_pin_min_bytes = 1 << 20; // a 2 MB entry stands in for 11.5 GB

    var tokens: [4096]u32 = undefined;
    for (&tokens, 0..) |*x, i| x.* = @intCast(i + 7);

    var src = try KVCache.init(testing.allocator, 8);
    defer src.deinit();
    try testFillCache(&src, s, 8, 4096);
    for (src.entries) |*e| {
        if (e.keys.ctx != null) _ = mlx.mlx_array_eval(e.keys);
        if (e.values.ctx != null) _ = mlx.mlx_array_eval(e.values);
    }
    var src8 = pcBuildHybrid(s, 300.0, 700.0);
    defer pcFreeHybrid(&src8);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src8, 8, s);
    _ = try hc.commitWithSsm(&src, &tokens, false, cps, null, null);
    try t.expectEqual(@as(usize, 1), hc.entryCount());
    try t.expect(hc.entries.items[0].kv_bytes > hc.restore_pin_min_bytes);
    const used_before = hc.entries.items[0].last_used;

    // 2048 raw shared rows of a 4096-row entry — a ratio of 2, far inside
    // RESTORE_PIN_RATIO — but the only checkpoint sits at 8.
    var diverged: [4096]u32 = undefined;
    for (&diverged, 0..) |*x, i| x.* = if (i < 2048) tokens[i] else @intCast(i + 800_000);

    var slot_cache = try KVCache.init(testing.allocator, 8);
    defer slot_cache.deinit();
    var ssm = pcEmptySsm();
    defer pcFreeHybrid(&ssm);
    var moe_off: usize = 0;
    const hit = try hc.lookupAndRestore(&slot_cache, &moe_off, &ssm, s, &diverged, false, &.{}, null, null);

    // Declined at the gate, before the bump — eight rows are not worth a lien
    // on the session.
    try t.expectEqual(@as(usize, 0), hit.matched);
    try t.expectEqual(@as(usize, 0), moe_off);
    try t.expectEqual(@as(usize, 0), slot_cache.step);
    try t.expect(hc.last_restored_used == null);
    try t.expectEqual(used_before, hc.entries.items[0].last_used);

    // ...and the admission pass gets real bytes back for it.
    const Fits = struct {
        fn call(ctx: ?*anyopaque) bool {
            const cache: *HotPrefixCache = @ptrCast(@alignCast(ctx.?));
            return cache.entryCount() == 0;
        }
    };
    const rep = hc.evictLruToAdmit(600_000, &hc, Fits.call, true);
    try t.expect(rep.admitted);
    try t.expectEqual(@as(usize, 1), rep.entries);
    // Billed bytes: the live allocator delta is not deterministic on the CI runner.
    try t.expect(rep.accounted_bytes > 0);
}
test "spec adopt: a qwen4 head target declines a payload with no QSA half; KV-only targets are unaffected" {
    // The qwen4_exp head's KV is meaningless without its index-key history, so the two halves
    // adopt together or not at all. Everything else is KV-only and keeps the old rule.
    const Tag = std.meta.Tag(SpecAdopt);
    const Plan = struct {
        fn tag(p: SpecAdopt) Tag {
            return std.meta.activeTag(p);
        }
        fn len(p: SpecAdopt) usize {
            return switch (p) {
                .kv_only, .head => |w| w,
                else => std.math.maxInt(usize),
            };
        }
    };
    try testing.expectEqual(Tag.kv_only, Plan.tag(specAdoptPlan(10, 40, 31, false, false)));
    try testing.expectEqual(@as(usize, 21), Plan.len(specAdoptPlan(10, 40, 31, false, false)));
    try testing.expectEqual(Tag.skip, Plan.tag(specAdoptPlan(40, 40, 31, false, false))); // starts past the reuse
    try testing.expectEqual(Tag.skip, Plan.tag(specAdoptPlan(0, 20, 31, false, false))); // ends short of it
    try testing.expectEqual(@as(usize, 31), Plan.len(specAdoptPlan(0, 31, 31, false, false))); // exact

    try testing.expectEqual(Tag.head, Plan.tag(specAdoptPlan(10, 40, 31, true, true)));
    try testing.expectEqual(@as(usize, 21), Plan.len(specAdoptPlan(10, 40, 31, true, true)));
    try testing.expectEqual(Tag.decline_head_no_history, Plan.tag(specAdoptPlan(10, 40, 31, true, false)));
    // A payload the trunk cannot use is skipped before the aux question.
    try testing.expectEqual(Tag.skip, Plan.tag(specAdoptPlan(40, 40, 31, true, false)));
    try testing.expectEqual(Tag.skip, Plan.tag(specAdoptPlan(0, 20, 31, true, false)));
}

test "spec adoption: a decode-end restore one row past the history carries that row" {
    // Bar: only exactly one row past a history that kept its next row's hidden.
    try testing.expect(specCarriesOneRow(10, 40, 51, true));
    try testing.expect(!specCarriesOneRow(10, 40, 50, true));
    try testing.expect(!specCarriesOneRow(10, 40, 52, true));
    try testing.expect(!specCarriesOneRow(10, 40, 51, false));
    try testing.expect(!specCarriesOneRow(60, 40, 51, true));
}

test "qwen4 MTP head persist: the head's row count IS its cache step, so a committed history adopts" {
    // `KVCache.update` advances `step` only at layer 0, so `qwen4MtpAdvance` sets the head's;
    // the commit snapshots it and `qwen4MtpAdopt` demands the key history be exactly that long.
    const s = mlx.gpuStream();
    const head_layer: u32 = 3; // stands in for `num_hidden_layers`
    var kv = try KVCache.init(testing.allocator, head_layer + 1);
    defer kv.deinit();
    var seq_offset: usize = 0;
    try testFillHeadCache(&kv, s, head_layer, 100, &seq_offset);
    try testing.expectEqual(@as(usize, 100), seq_offset);
    try testing.expectEqual(seq_offset, kv.step);

    var snap = DflashSnap{ .snapshot = try kv.snapshot(), .base_pos = 0 };
    defer snap.deinit();
    try testing.expectEqual(seq_offset, snap.snapshot.step);

    const Tag = std.meta.Tag(SpecAdopt);
    const plan = specAdoptPlan(snap.base_pos, snap.snapshot.step, seq_offset, true, true);
    try testing.expectEqual(Tag.head, std.meta.activeTag(plan));
    try testing.expectEqual(seq_offset, plan.head);
    try testing.expectEqual(@as(usize, 100), snap.snapshot.step);

    // The shape the bug had: the step `KVCache.update` left at a non-zero layer is not adoptable.
    try testing.expectEqual(Tag.skip, std.meta.activeTag(specAdoptPlan(0, 0, seq_offset, true, true)));
}

test "spec snap bytes: the qwen4 head's QSA half is billed into the entry" {
    const s = mlx.gpuStream();
    // Head-shaped: one layer at the head's own index, never layer 0.
    const head_layer: u32 = 3;
    var kv = try KVCache.init(testing.allocator, head_layer + 1);
    defer kv.deinit();
    var head_rows: usize = 0;
    try testFillHeadCache(&kv, s, head_layer, 16, &head_rows);
    try testing.expectEqual(head_rows, kv.step);
    var snap = DflashSnap{ .snapshot = try kv.snapshot(), .base_pos = 0 };
    defer snap.deinit();
    const kv_only = HotPrefixCache.specSnapBytes(&snap);
    try testing.expect(kv_only > 0);

    var entry: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    defer transformer_mod.ssmFreeQsaState(&entry);
    defer _ = mlx.mlx_array_free(entry.conv_state);
    defer _ = mlx.mlx_array_free(entry.ssm_state);
    const shape = [_]c_int{ 1, 16, 128 };
    entry.aux_state = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&entry.aux_state, &shape, 3, .bfloat16, s));
    entry.qsa_ratio = 4;
    snap.head_aux = transformer_mod.ssmSnapshot(&entry);
    const with_head = HotPrefixCache.specSnapBytes(&snap);
    try testing.expectEqual(kv_only + 16 * 128 * 2, with_head);
}

test "SSD-first: the disk flush carries the full prefix while RAM keeps a trim" {
    const io = std.testing.io;
    const s = mlx.gpuStream();

    var tokens: [1200]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 1200);
    var probe = try cache.snapshot();
    const row_bytes = HotPrefixCache.snapshotRows(&probe).width;
    probe.deinit();
    try testing.expect(row_bytes > 0);
    const budget: u64 = row_bytes * 768;

    // Arm A (ssd_first on): RAM trims, the disk entry covers the full prompt.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const root_len = try tmp.dir.realPath(io, &buf);

        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, budget);
        hc.ssd_first = true;
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-ssd-on", 0, 128);
        defer hc.deinit();

        _ = try hc.commit(&cache, &tokens, false);
        try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
        try testing.expect(hc.entries.items[0].tokens.len < tokens.len);
        hc.flushPendingDisk(s);
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
        try testing.expectEqual(@as(u32, tokens.len), hc.disk.?.entries.items[0].kv_len);
        try testing.expectEqual(@as(usize, tokens.len), hc.disk.?.entries.items[0].tokens.len);
        try testing.expect(hc.pending_disk == null);
    }

    // Arm B (ssd_first off): the disk copy is exactly what RAM retained.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const root_len = try tmp.dir.realPath(io, &buf);

        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, budget);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-ssd-off", 0, 128);
        defer hc.deinit();

        _ = try hc.commit(&cache, &tokens, false);
        hc.flushPendingDisk(s);
        try testing.expect(hc.pending_disk == null);
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
        try testing.expect(hc.disk.?.entries.items[0].kv_len < tokens.len);
    }
}

/// SSD-first tier over a tmp dir with one KV chunk per flush; the caller frees `tmp` and `hc`.
fn testBoundedSsdFirst(tmp: *std.testing.TmpDir, buf: []u8, row_bytes: u64) !HotPrefixCache {
    const root_len = try tmp.dir.realPath(std.testing.io, buf);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, row_bytes * 768);
    hc.ssd_first = true;
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, std.testing.io, buf[0..root_len], "fp-ssd-bounded", 0, 128);
    hc.disk.?.max_flush_bytes = 1; // one chunk per append
    return hc;
}

test "SSD-first: a bounded flush keeps its snapshot and lands it whole over later flushes, one chunk each (#797)" {
    const s = mlx.gpuStream();
    var tokens: [1200]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 1200);
    var probe = try cache.snapshot();
    const row_bytes = HotPrefixCache.snapshotRows(&probe).width;
    probe.deinit();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var hc = try testBoundedSsdFirst(&tmp, &buf, row_bytes);
    defer hc.deinit();

    _ = try hc.commit(&cache, &tokens, false);
    try testing.expect(hc.entries.items[0].tokens.len < tokens.len); // RAM holds only a trim
    var landed: u32 = 0;
    var flushes: usize = 0;
    while (hc.pending_disk != null and flushes < 32) : (flushes += 1) {
        hc.flushPendingDisk(s);
        const now = hc.disk.?.entries.items[0].kv_len;
        try testing.expect(now - landed <= 128); // the readback bound holds per flush
        landed = now;
    }
    try testing.expect(flushes > 1);
    try testing.expectEqual(@as(u32, tokens.len), hc.disk.?.entries.items[0].kv_len);
}

fn testDiskLen(d: *const kv_disk_cache.DiskTier, first_token: u32) u32 {
    for (d.entries.items) |e| {
        if (e.tokens.len > 0 and e.tokens[0] == first_token) return e.kv_len;
    }
    return 0;
}

test "SSD-first: a different session's commit parks the pending snapshot; later flushes land both whole, one chunk each (#797)" {
    const s = mlx.gpuStream();
    var a_tokens: [1200]u32 = undefined;
    for (&a_tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var b_tokens: [1200]u32 = undefined;
    for (&b_tokens, 0..) |*t, i| t.* = @intCast(i + 50_000);
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 1200);
    var probe = try cache.snapshot();
    const row_bytes = HotPrefixCache.snapshotRows(&probe).width;
    probe.deinit();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    var hc = try testBoundedSsdFirst(&tmp, &buf, row_bytes);
    defer hc.deinit();

    _ = try hc.commit(&cache, &a_tokens, false);
    hc.flushPendingDisk(s); // one slice of A
    const d = &hc.disk.?;
    const a_sliced = testDiskLen(d, a_tokens[0]);
    try testing.expect(a_sliced < a_tokens.len);
    _ = try hc.commit(&cache, &b_tokens, false); // B's commit writes nothing of A
    try testing.expectEqual(a_sliced, testDiskLen(d, a_tokens[0]));
    var written: u32 = a_sliced;
    var flushes: usize = 0;
    while ((hc.pending_disk != null or hc.finishing_disk != null) and flushes < 64) : (flushes += 1) {
        hc.flushPendingDisk(s);
        const now = testDiskLen(d, a_tokens[0]) + testDiskLen(d, b_tokens[0]);
        try testing.expect(now - written <= 128); // the readback bound holds per flush
        written = now;
    }
    try testing.expectEqual(@as(u32, a_tokens.len), testDiskLen(d, a_tokens[0]));
    try testing.expectEqual(@as(u32, b_tokens.len), testDiskLen(d, b_tokens[0]));
}

test "SSD-first companion: a restore adopts the entry's buffer when its capacity suffices" {
    // A grow is not in place, so a restore must land in the donor's buffer (which already
    // carries the previous turn's reservation) rather than allocate the entry's whole size.
    const s = mlx.gpuStream();
    const Grows = &transformer_mod.KVCache.kv_cap_buf_grows;

    // Turn 1: a reserved cache grows once, to the reservation.
    var donor = try KVCache.init(testing.allocator, 1);
    defer donor.deinit();
    donor.reserve(4096);
    const g0 = Grows.*;
    try testFillCache(&donor, s, 1, 600);
    try testing.expectEqual(@as(usize, 1), Grows.* - g0);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.ssd_first = true;
    defer hc.deinit();
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    _ = try hc.commit(&donor, &tokens, false);

    // Turn 2: restore into a fresh slot cache that reserves the same length: nothing allocates.
    var slot = try KVCache.init(testing.allocator, 1);
    defer slot.deinit();
    var moe_off: usize = 0;
    const res = try hc.lookupAndRestore(&slot, &moe_off, null, s, &tokens, false, &.{}, null, null);
    try testing.expect(res.full_match);
    slot.reserve(4096);
    const g1 = Grows.*;
    try testFillCache(&slot, s, 1, 8); // the diverged tail
    try testing.expectEqual(@as(usize, 0), Grows.* - g1);

    // A reservation is not retroactive: reserving more than the donor holds still allocates nothing.
    var slot2 = try KVCache.init(testing.allocator, 1);
    defer slot2.deinit();
    var moe_off2: usize = 0;
    _ = try hc.lookupAndRestore(&slot2, &moe_off2, null, s, &tokens, false, &.{}, null, null);
    slot2.reserve(65536);
    const g2 = Grows.*;
    try testFillCache(&slot2, s, 1, 8);
    try testing.expectEqual(@as(usize, 0), Grows.* - g2);

    // Negative arm: writing past the donor's capacity does grow, exactly once.
    const g3 = Grows.*;
    try testFillCache(&slot2, s, 1, 4096);
    try testing.expect(Grows.* - g3 >= 1);
}

test "SSD-first: an idle entry spills to disk and leaves RAM; the active session stays" {
    // RAM floors at one entry under SSD-first: everything but the active session goes to the
    // SSD, and only once its copy is complete.
    const io = std.testing.io;
    const s = mlx.gpuStream();

    var tokens_a: [600]u32 = undefined;
    for (&tokens_a, 0..) |*t, i| t.* = @intCast(i + 7);
    var tokens_b: [600]u32 = undefined;
    for (&tokens_b, 0..) |*t, i| t.* = @intCast(i + 90_000);

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 600);

    // Arm A: SSD-first spills the idle session.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const root_len = try tmp.dir.realPath(io, &buf);

        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.ssd_first = true;
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-spill", 0, 128);
        defer hc.deinit();

        _ = try hc.commit(&cache, &tokens_a, false);
        hc.flushPendingDisk(s);
        _ = try hc.commit(&cache, &tokens_b, false);
        hc.flushPendingDisk(s);
        try testing.expectEqual(@as(usize, 2), hc.entryCount());

        hc.spillIdleEntries(s);
        try testing.expectEqual(@as(usize, 1), hc.entryCount());
        try testing.expectEqualSlices(u32, &tokens_b, hc.entries.items[0].tokens);
        // ...and A is still served, from disk.
        try testing.expectEqual(@as(usize, 2), hc.disk.?.entryCount());
        hc.disk.?.drainWriter();
        var back = try KVCache.init(testing.allocator, 1);
        defer back.deinit();
        var moe_off: usize = 0;
        const res = try hc.lookupAndRestore(&back, &moe_off, null, s, &tokens_a, false, &.{}, null, null);
        // A restore always leaves the last token to forward.
        try testing.expectEqual(@as(usize, 599), res.matched);
    }

    // Arm B: every other arch keeps both entries resident.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const root_len = try tmp.dir.realPath(io, &buf);

        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-nospill", 0, 128);
        defer hc.deinit();
        _ = try hc.commit(&cache, &tokens_a, false);
        hc.flushPendingDisk(s);
        _ = try hc.commit(&cache, &tokens_b, false);
        hc.flushPendingDisk(s);
        hc.spillIdleEntries(s);
        try testing.expectEqual(@as(usize, 2), hc.entryCount());
    }
}

/// The idle-spill path's premise: an entry only in RAM, its pending snapshot already gone.
fn testDropPending(hc: *HotPrefixCache) void {
    if (hc.pending_disk) |*p| p.deinit(testing.allocator);
    hc.pending_disk = null;
}

test "SSD-first: an in-flight write does not stall the tick — the entry is re-checked next pass" {
    // The durability check must not drain the writer on the inference thread: an entry whose
    // files are still staged is not evictable on this pass, and the next pass evicts.
    const io = std.testing.io;
    const s = mlx.gpuStream();

    var tok_a: [600]u32 = undefined;
    for (&tok_a, 0..) |*t, i| t.* = @intCast(i + 7);
    var tok_b: [600]u32 = undefined;
    for (&tok_b, 0..) |*t, i| t.* = @intCast(i + 90_000);

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 600);

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
    hc.ssd_first = true;
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-inflight", 0, 128);
    defer hc.deinit();
    hc.disk.?.ssd_first = true;
    hc.disk.?.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    hc.disk.?.enableBackgroundWriter();
    // Generous allowance: this test is about the write state, not the cap.
    hc.ssd_idle_mem = 64 * 1024 * 1024 * 1024;

    _ = try hc.commit(&cache, &tok_a, false);

    testDropPending(&hc); // the spill path: A only in RAM
    _ = try hc.commit(&cache, &tok_b, false);

    hc.disk.?.writer.?.setPaused(true);
    defer hc.disk.?.writer.?.setPaused(false);
    hc.spillIdleEntries(s);
    // It returned, the index knows the entry, and RAM still holds it.
    try testing.expect(hc.disk.?.writer.?.pendingBytes() > 0);
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    try testing.expectEqual(@as(usize, 2), hc.entryCount());

    // Let the writer run and drop the allowance: the next pass evicts.
    hc.disk.?.writer.?.setPaused(false);
    hc.disk.?.drainWriter(); // test-side only: the engine never waits here
    hc.ssd_idle_mem = 0;
    hc.spillIdleEntries(s);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expectEqualSlices(u32, &tok_b, hc.entries.items[0].tokens);
}

test "SSD-first: the idle ALLOWANCE bounds eviction, not the fact of being idle" {
    // The spill used to evict every non-newest entry on every finish, ignoring
    // `--prefix-cache-mem`; writing stays unconditional, evicting is what the allowance bounds.
    const io = std.testing.io;
    const s = mlx.gpuStream();

    var tok_a: [600]u32 = undefined;
    for (&tok_a, 0..) |*t, i| t.* = @intCast(i + 7);
    var tok_b: [600]u32 = undefined;
    for (&tok_b, 0..) |*t, i| t.* = @intCast(i + 90_000);
    var tok_c: [600]u32 = undefined;
    for (&tok_c, 0..) |*t, i| t.* = @intCast(i + 300_000);

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 600);

    // Two sessions, an allowance that covers the idle one: both stay.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const root_len = try tmp.dir.realPath(io, &buf);
        var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
        hc.ssd_first = true;
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-allow2", 0, 128);
        defer hc.deinit();

        _ = try hc.commit(&cache, &tok_a, false);
        _ = try hc.commit(&cache, &tok_b, false);
        hc.ssd_idle_mem = hc.entries.items[0].kv_bytes; // room for one idle entry
        hc.spillIdleEntries(s);
        try testing.expectEqual(@as(usize, 2), hc.entryCount());
        // ...and the write still happened.
        hc.disk.?.drainWriter();
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    }

    // A third session past the allowance: the oldest idle entry goes, and only that one.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const root_len = try tmp.dir.realPath(io, &buf);
        var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
        hc.ssd_first = true;
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-allow3", 0, 128);
        defer hc.deinit();

        _ = try hc.commit(&cache, &tok_a, false); // oldest
        _ = try hc.commit(&cache, &tok_b, false);
        _ = try hc.commit(&cache, &tok_c, false); // active
        hc.ssd_idle_mem = hc.entries.items[0].kv_bytes; // room for ONE of the two idle
        hc.spillIdleEntries(s);
        try testing.expectEqual(@as(usize, 2), hc.entryCount());
        for (hc.entries.items) |*e| try testing.expect(!std.mem.eql(u32, e.tokens, &tok_a));
        var saw_b = false;
        var saw_c = false;
        for (hc.entries.items) |*e| {
            if (std.mem.eql(u32, e.tokens, &tok_b)) saw_b = true;
            if (std.mem.eql(u32, e.tokens, &tok_c)) saw_c = true;
        }
        try testing.expect(saw_b and saw_c);
    }

    // Allowance 0 means what it says: nothing idle stays resident.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const root_len = try tmp.dir.realPath(io, &buf);
        var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
        hc.ssd_first = true;
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-allow0", 0, 128);
        defer hc.deinit();

        _ = try hc.commit(&cache, &tok_a, false);
        _ = try hc.commit(&cache, &tok_b, false);
        _ = try hc.commit(&cache, &tok_c, false);
        hc.ssd_idle_mem = 0;
        hc.spillIdleEntries(s);
        try testing.expectEqual(@as(usize, 1), hc.entryCount());
        try testing.expectEqualSlices(u32, &tok_c, hc.entries.items[0].tokens);
    }
}

test "SSD-first: the allowance is a HARD cap, shed in two tiers (durable first)" {
    // Shed the entries that have a durable copy first, then the rest: an unpersistable entry
    // survives while the cache is under the cap and is dropped only past it.
    const io = std.testing.io;
    const s = mlx.gpuStream();

    var tok_a: [600]u32 = undefined;
    for (&tok_a, 0..) |*t, i| t.* = @intCast(i + 7);
    var tok_b: [600]u32 = undefined;
    for (&tok_b, 0..) |*t, i| t.* = @intCast(i + 90_000);
    var tok_c: [600]u32 = undefined;
    for (&tok_c, 0..) |*t, i| t.* = @intCast(i + 300_000);

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 600);

    // A is the oldest and unpersistable (a layer offset short of the persist target); B is newer and persists; C is active.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const root_len = try tmp.dir.realPath(io, &buf);
        var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
        hc.ssd_first = true;
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-tier2", 0, 128);
        defer hc.deinit();

        _ = try hc.commit(&cache, &tok_a, false);
        _ = try hc.commit(&cache, &tok_b, false);
        _ = try hc.commit(&cache, &tok_c, false);
        for (hc.entries.items) |*e| {
            if (std.mem.eql(u32, e.tokens, &tok_a)) e.snapshot.entries[0].offset = 300;
        }
        hc.ssd_idle_mem = hc.entries.items[0].kv_bytes;
        hc.spillIdleEntries(s);

        // Tier 1 shed B, the durable one, even though A is older.
        try testing.expectEqual(@as(usize, 2), hc.entryCount());
        var saw_a = false;
        for (hc.entries.items) |*e| {
            if (std.mem.eql(u32, e.tokens, &tok_a)) saw_a = true;
            try testing.expect(!std.mem.eql(u32, e.tokens, &tok_b));
        }
        try testing.expect(saw_a);

        // Allowance zero: A has nowhere to go and the cap is hard, so tier 2 drops it.
        hc.ssd_idle_mem = 0;
        hc.spillIdleEntries(s);
        try testing.expectEqual(@as(usize, 1), hc.entryCount());
        try testing.expectEqualSlices(u32, &tok_c, hc.entries.items[0].tokens);
    }

    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const root_len = try tmp.dir.realPath(io, &buf);
        var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
        hc.ssd_first = true;
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-tier2b", 0, 128);
        defer hc.deinit();
        hc.disk.?.ssd_first = true;
        hc.disk.?.armTestSpace(10 * 1024 * 1024 * 1024, 512 * 1024 * 1024 * 1024);

        _ = try hc.commit(&cache, &tok_a, false); // oldest
        _ = try hc.commit(&cache, &tok_b, false);
        _ = try hc.commit(&cache, &tok_c, false); // active
        hc.ssd_idle_mem = hc.entries.items[0].kv_bytes;
        hc.spillIdleEntries(s);
        try testing.expectEqual(@as(usize, 0), hc.disk.?.entryCount());
        try testing.expectEqual(@as(usize, 2), hc.entryCount());
        for (hc.entries.items) |*e| try testing.expect(!std.mem.eql(u32, e.tokens, &tok_a));
    }
}

test "SSD-first: a silent SKIP is not a durable copy — the idle entry stays resident" {
    // Every silent skip used to read as "the SSD holds this session" and evicted the RAM copy.
    // Four skip reasons, each asserting both halves: the tier holds nothing, RAM still holds the entry.
    const io = std.testing.io;
    const s = mlx.gpuStream();

    var tokens_a: [600]u32 = undefined;
    for (&tokens_a, 0..) |*t, i| t.* = @intCast(i + 7);
    var tokens_b: [600]u32 = undefined;
    for (&tokens_b, 0..) |*t, i| t.* = @intCast(i + 90_000);

    // Arm 1: the volume declined the store.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const root_len = try tmp.dir.realPath(io, &buf);
        var cache = try KVCache.init(testing.allocator, 1);
        defer cache.deinit();
        try testFillCache(&cache, s, 1, 600);

        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.ssd_first = true;
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-declined", 0, 128);
        defer hc.deinit();
        hc.ssd_idle_mem = 64 * 1024 * 1024 * 1024;
        hc.disk.?.ssd_first = true;
        hc.disk.?.armTestSpace(10 * 1024 * 1024 * 1024, 512 * 1024 * 1024 * 1024);

        _ = try hc.commit(&cache, &tokens_a, false);

        testDropPending(&hc); // the spill path: A only in RAM
        _ = try hc.commit(&cache, &tokens_b, false);
        hc.spillIdleEntries(s);
        try testing.expectEqual(@as(usize, 0), hc.disk.?.entryCount());
        try testing.expectEqual(@as(usize, 2), hc.entryCount());
    }

    // Arm 2: under `MIN_PERSIST_TOKENS`.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const root_len = try tmp.dir.realPath(io, &buf);
        var cache = try KVCache.init(testing.allocator, 1);
        defer cache.deinit();
        try testFillCache(&cache, s, 1, 400);

        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.ssd_first = true;
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-short", 0, 128);
        defer hc.deinit();
        hc.ssd_idle_mem = 64 * 1024 * 1024 * 1024;
        _ = try hc.commit(&cache, tokens_a[0..400], false);
        testDropPending(&hc); // the spill path: A only in RAM
        _ = try hc.commit(&cache, tokens_b[0..400], false);
        hc.spillIdleEntries(s);
        try testing.expectEqual(@as(usize, 0), hc.disk.?.entryCount());
        try testing.expectEqual(@as(usize, 2), hc.entryCount());
    }

    // Arm 3: a layer offset short of the persist target.
    {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const root_len = try tmp.dir.realPath(io, &buf);
        var cache = try KVCache.init(testing.allocator, 2);
        defer cache.deinit();
        try testFillCache(&cache, s, 2, 600);

        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.ssd_first = true;
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-offset", 0, 128);
        defer hc.deinit();
        hc.ssd_idle_mem = 64 * 1024 * 1024 * 1024;
        _ = try hc.commit(&cache, &tokens_a, false);
        testDropPending(&hc); // the spill path: A only in RAM
        _ = try hc.commit(&cache, &tokens_b, false);
        for (hc.entries.items) |*e| {
            if (std.mem.eql(u32, e.tokens, &tokens_a)) e.snapshot.entries[1].offset = 300;
        }
        hc.spillIdleEntries(s);
        try testing.expectEqual(@as(usize, 0), hc.disk.?.entryCount());
        try testing.expectEqual(@as(usize, 2), hc.entryCount());
    }
}

test "SSD-first: a PARTIAL copy is not a copy — the idle entry stays resident" {
    // A byte-capped flush lands real bytes and stops on a chunk boundary: the entry on disk is short and RAM keeps it.
    const io = std.testing.io;
    const s = mlx.gpuStream();

    var tokens_a: [600]u32 = undefined;
    for (&tokens_a, 0..) |*t, i| t.* = @intCast(i + 7);
    var tokens_b: [600]u32 = undefined;
    for (&tokens_b, 0..) |*t, i| t.* = @intCast(i + 90_000);

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 600);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.ssd_first = true;
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-partial", 0, 128);
    defer hc.deinit();
    hc.ssd_idle_mem = 64 * 1024 * 1024 * 1024;
    // One byte: the loop writes chunk 0 and stops.
    hc.disk.?.max_flush_bytes = 1;

    _ = try hc.commit(&cache, &tokens_a, false);

    testDropPending(&hc); // the spill path: A only in RAM
    _ = try hc.commit(&cache, &tokens_b, false);
    hc.spillIdleEntries(s);
    hc.disk.?.drainWriter();
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    try testing.expect(hc.disk.?.entries.items[0].kv_len < 600);
    try testing.expectEqual(@as(usize, 2), hc.entryCount());

    // Lift the cap and the allowance: the next pass completes the copy and the durable entry goes.
    hc.disk.?.max_flush_bytes = 512 * 1024 * 1024;
    hc.ssd_idle_mem = 0;
    hc.spillIdleEntries(s);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expectEqualSlices(u32, &tokens_b, hc.entries.items[0].tokens);
    try testing.expectEqual(@as(u32, 600), hc.disk.?.entries.items[0].kv_len);
}

test "DiskTier.holdsFullPrefix: the INDEX must agree before a RAM copy is discarded" {
    // `.persisted` is the write path's claim; this is the manifest's.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 600);
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var tier = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-holds", 0, 128);
    defer tier.deinit();

    try testing.expect(!tier.holdsFullPrefix(cache.entries, cache.step, &tokens, false, cache.config, &.{}));

    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, &tokens, false, null, s);
    tier.drainWriter();
    try testing.expect(tier.holdsFullPrefix(cache.entries, cache.step, &tokens, false, cache.config, &.{}));
    try testing.expect(!tier.holdsFullPrefix(cache.entries, cache.step, &tokens, true, cache.config, &.{}));
    try testing.expect(!tier.holdsFullPrefix(cache.entries, cache.step, &tokens, false, .{ .scheme = .affine, .bits = 4, .group_size = 64 }, &.{}));

    // A truncated tail chunk, the shape `scan` records after a kill -9.
    const cb = tier.entries.items[0].chunk_bytes;
    const keep = cb[cb.len - 1];
    cb[cb.len - 1] = 0;
    try testing.expect(!tier.holdsFullPrefix(cache.entries, cache.step, &tokens, false, cache.config, &.{}));
    cb[cb.len - 1] = keep;
    try testing.expect(tier.holdsFullPrefix(cache.entries, cache.step, &tokens, false, cache.config, &.{}));

    tier.entries.items[0].kv_len = 400;
    try testing.expect(!tier.holdsFullPrefix(cache.entries, cache.step, &tokens, false, cache.config, &.{}));
}

test "SSD-first: one resident session makes reclaimableBytes truthfully ZERO" {
    // Under SSD-first RAM holds exactly the active session at rest, so the largest entry is the
    // only entry and the provable discount is 0 (its buffers are the live KV).
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);

    var tokens_a: [600]u32 = undefined;
    for (&tokens_a, 0..) |*t, i| t.* = @intCast(i + 7);
    var tokens_b: [600]u32 = undefined;
    for (&tokens_b, 0..) |*t, i| t.* = @intCast(i + 90_000);

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 600);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.ssd_first = true;
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-reclaim", 0, 128);
    defer hc.deinit();

    _ = try hc.commit(&cache, &tokens_a, false);
    hc.flushPendingDisk(s);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expect(hc.residentBytes() > 0);
    try testing.expectEqual(@as(u64, 0), hc.reclaimableBytes());

    // Mid-switch, two sessions are briefly resident and the non-active one is reclaimable.
    _ = try hc.commit(&cache, &tokens_b, false);
    hc.flushPendingDisk(s);
    try testing.expectEqual(@as(usize, 2), hc.entryCount());
    try testing.expect(hc.reclaimableBytes() > 0);

    // ...and the idle spill returns it to 0 without evicting the session being served.
    hc.spillIdleEntries(s);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expectEqual(@as(u64, 0), hc.reclaimableBytes());
}

test "reclaimableBytesFor: only an entry the PROMPT could restore from is unevictable" {
    // The guard's credit with the prompt in hand: the prompt-blind rule always subtracts the
    // whole cache under one-session-resident.
    const s = mlx.gpuStream();

    var tokens_a: [600]u32 = undefined;
    for (&tokens_a, 0..) |*t, i| t.* = @intCast(i + 7);
    var tokens_b: [600]u32 = undefined;
    for (&tokens_b, 0..) |*t, i| t.* = @intCast(i + 90_000);

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 600);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.ssd_first = true;
    defer hc.deinit();
    _ = try hc.commit(&cache, &tokens_a, false);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    const resident = hc.residentBytes();
    try testing.expect(resident > 0);

    // (1) The prompt extends the resident session: nothing to reclaim.
    try testing.expectEqual(@as(u64, 0), hc.reclaimableBytesFor(&tokens_a));
    try testing.expectEqual(@as(u64, 0), hc.reclaimableBytes());

    // (2) A different session's prompt: the bytes are reclaimable.
    try testing.expectEqual(resident, hc.reclaimableBytesFor(&tokens_b));
    try testing.expect(hc.reclaimableBytesFor(&tokens_b) > hc.reclaimableBytes());

    // A prefix too short to restore from does not pin the entry either.
    var barely: [600]u32 = undefined;
    for (&barely, 0..) |*t, i| t.* = @intCast(i + 7);
    for (barely[MIN_CANCELLED_COMMIT_TOKENS - 8 ..]) |*t| t.* = 424_242;
    try testing.expectEqual(resident, hc.reclaimableBytesFor(&barely));

    // (3) Two entries, prompt matches one: only that one is withheld.
    _ = try hc.commit(&cache, &tokens_b, false);
    try testing.expectEqual(@as(usize, 2), hc.entryCount());
    const both = hc.residentBytes();
    const credit_a = hc.reclaimableBytesFor(&tokens_a);
    try testing.expect(credit_a > 0 and credit_a < both);
    try testing.expect(credit_a >= hc.reclaimableBytes());
}

test "EntryDigest: the published snapshot answers the reclaimable question without the cache" {
    // The guard reads a published snapshot of these digests instead of the cache.
    const s = mlx.gpuStream();
    const A = testing.allocator;

    var tokens_a: [600]u32 = undefined;
    for (&tokens_a, 0..) |*t, i| t.* = @intCast(i + 7);
    var tokens_b: [600]u32 = undefined;
    for (&tokens_b, 0..) |*t, i| t.* = @intCast(i + 90_000);
    var short: [64]u32 = undefined;
    for (&short, 0..) |*t, i| t.* = @intCast(i + 7);

    var cache = try KVCache.init(A, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 600);

    var hc = HotPrefixCache.initWithMem(A, 4, 0);
    hc.ssd_first = true;
    defer hc.deinit();
    _ = try hc.commit(&cache, &tokens_a, false);
    const resident = hc.residentBytes();

    // Publish, then replace: the superseded slice is the caller's to free.
    var d1 = try hc.digestsAlloc(A, false);
    try testing.expectEqual(@as(usize, 1), d1.len);
    try testing.expectEqual(resident, d1[0].kv_bytes);
    try testing.expectEqual(@as(u64, 0), d1[0].prefix_hash);
    _ = try hc.commit(&cache, &tokens_b, false);
    const d2 = try hc.digestsAlloc(A, false);
    A.free(d1);
    d1 = d2;
    defer A.free(d1);
    try testing.expectEqual(@as(usize, 2), d1.len);

    const fp_a = HotPrefixCache.prefixFingerprint(&tokens_a).?;
    const both = hc.residentBytes();
    const credit_a = HotPrefixCache.reclaimableFromDigests(d1, both, fp_a);
    try testing.expect(credit_a > 0 and credit_a < both);

    // A prompt matching neither session credits the whole residency.
    var tokens_c: [600]u32 = undefined;
    for (&tokens_c, 0..) |*t, i| t.* = @intCast(i + 500_000);
    const fp_c = HotPrefixCache.prefixFingerprint(&tokens_c);
    try testing.expectEqual(both, HotPrefixCache.reclaimableFromDigests(d1, both, fp_c));

    // A prompt under the restore floor pins nothing, and hashes to null.
    try testing.expectEqual(@as(?u64, null), HotPrefixCache.prefixFingerprint(&short));
    try testing.expectEqual(both, HotPrefixCache.reclaimableFromDigests(d1, both, null));

    try testing.expectEqual(hc.reclaimableBytesFor(&tokens_a), credit_a);
    try testing.expectEqual(hc.reclaimableBytesFor(&tokens_c), both);
}

test "prefix cache: the trim bill prices only the checkpoints a shed would keep" {
    // `shedCheckpointsToFit` thins the interior the moment an entry lands over the cap, so
    // billing every lower checkpoint prices memory the entry never holds.
    const positions = [_]usize{ 100, 200, 300, 400, 500 };
    const bytes = [_]u64{ 10, 10, 10, 10, 10 };
    try testing.expectEqual(@as(?u64, 50), HotPrefixCache.shedSurvivorBytes(&positions, &bytes, 50, .min_span_recency));
    try testing.expectEqual(@as(?u64, 20), HotPrefixCache.shedSurvivorBytes(&positions, &bytes, 25, .min_span_recency));
    try testing.expectEqual(@as(?u64, 10), HotPrefixCache.shedSurvivorBytes(&positions, &bytes, 15, .min_span_recency));
    try testing.expectEqual(@as(?u64, null), HotPrefixCache.shedSurvivorBytes(&positions, &bytes, 5, .min_span_recency));
}

test "prefix cache: a 383k oversized hybrid entry trims instead of flat-declining" {
    // The live #330 follow-up shape: qwen4_exp, stride 4096, a 383,069-token entry at 13,056
    // bytes per KV row, ~26 MB per checkpoint, a 3,873.54 MB budget; it flat-declined.
    const row_bytes: u64 = 13_056;
    const per_cp: u64 = 26 * 1024 * 1024;
    const budget: u64 = 3873 * 1024 * 1024;
    const tokens: usize = 383_069;

    // 93 stride captures plus the end-of-prompt snap.
    var all_pos: [94]usize = undefined;
    for (all_pos[0..93], 0..) |*p, i| p.* = (i + 1) * 4096;
    all_pos[93] = 383_039;
    var bytes: [94]u64 = undefined;
    for (&bytes) |*b| b.* = per_cp;

    // (a) Drop-oldest retention: the lowest survivor already prices past the budget.
    {
        const end_anchored = all_pos[78..94];
        try testing.expect(@as(u64, end_anchored[0]) * row_bytes > budget);
        try testing.expectEqual(
            @as(?usize, null),
            HotPrefixCache.trimLenForBudgetPure(budget, tokens, row_bytes, end_anchored, bytes[0..16], .min_span_recency, null),
        );
    }

    // (b) Span-preserving retention: the survivors spread over the whole prompt.
    var pos: [94]usize = all_pos;
    var n: usize = pos.len;
    while (n > 16) {
        const drop = transformer_mod.positionDropIndexUsize(pos[0..n], .min_span_recency);
        var k = drop;
        while (k + 1 < n) : (k += 1) pos[k] = pos[k + 1];
        n -= 1;
    }
    try testing.expectEqual(@as(usize, 4096), pos[0]);
    try testing.expectEqual(@as(usize, 383_039), pos[n - 1]);
    const tl = HotPrefixCache.trimLenForBudgetPure(budget, tokens, row_bytes, pos[0..n], bytes[0..n], .min_span_recency, null) orelse
        return error.NoTrimPoint;
    try testing.expect(tl >= 126_976);
    try testing.expect(std.mem.indexOfScalar(usize, pos[0..n], tl) != null);
    var kept: usize = 0;
    while (kept < n and pos[kept] <= tl) kept += 1;
    const survivors = HotPrefixCache.shedSurvivorBytes(
        pos[0..kept],
        bytes[0..kept],
        budget - @as(u64, tl) * row_bytes,
        .min_span_recency,
    ) orelse return error.ShedDoesNotFit;
    try testing.expect(@as(u64, tl) * row_bytes + survivors <= budget);

    // (c) Pricing every lower checkpoint at the same point buys a strictly shorter prefix.
    var all_lower: ?usize = null;
    var k = n;
    while (k > 0) {
        k -= 1;
        const p = pos[k];
        if (p < MIN_CANCELLED_COMMIT_TOKENS) break;
        if (@as(u64, p) * row_bytes + @as(u64, k + 1) * per_cp <= budget) {
            all_lower = p;
            break;
        }
    }
    try testing.expect(all_lower != null);
    try testing.expect(tl > all_lower.?);
}

test "prefix cache: a failed trimmed copy retries at the next-lower checkpoint" {
    // A `trimmedCopy` failure at one width is not a verdict on the entry.
    const positions = [_]usize{ 4096, 8192, 12288 };
    const bytes = [_]u64{ 1024, 1024, 1024 };
    const budget: u64 = 60_000;
    const tl = HotPrefixCache.trimLenForBudgetPure(budget, 100_000, 4, &positions, &bytes, .min_span_recency, null) orelse
        return error.NoTrimPoint;
    try testing.expectEqual(@as(usize, 12288), tl);
    try testing.expectEqual(
        @as(?usize, 8192),
        HotPrefixCache.trimLenForBudgetPure(budget, tl - 1, 4, &positions, &bytes, .min_span_recency, null),
    );
    try testing.expectEqual(
        @as(?usize, null),
        HotPrefixCache.trimLenForBudgetPure(budget, 255, 4, &positions, &bytes, .min_span_recency, null),
    );
}

test "prefix cache: an oversized commit names WHICH outcome declined it" {
    const a = TrimDecline.no_restorable_prefix.reason();
    const b = TrimDecline.snapshot_copy_failed.reason();
    const c = TrimDecline.checkpoint_list_copy_failed.reason();
    try testing.expect(a.len > 0 and b.len > 0 and c.len > 0);
    try testing.expect(!std.mem.eql(u8, a, b));
    try testing.expect(!std.mem.eql(u8, a, c));
    try testing.expect(!std.mem.eql(u8, b, c));
}

test "prefix cache: the ungated retention + trim arms reproduce the previous policy exactly" {
    // Characterization of the ungated arms: min-span over the whole interior with no recency,
    // and a trim bill of every lower checkpoint.
    const t = std.testing;

    // The cache's default is the ungated policy.
    var hc = HotPrefixCache.init(t.allocator, 4);
    defer hc.deinit();
    try t.expectEqual(transformer_mod.ThinPolicy.min_span, hc.cp_thin);

    try t.expectEqualStrings("all_lower", HotPrefixCache.trimBillArm(4, false));
    try t.expectEqualStrings("all_lower", HotPrefixCache.trimBillArm(32, false));
    try t.expectEqualStrings("shed", HotPrefixCache.trimBillArm(32, true));

    // The two arms really disagree: four checkpoints of 10 bytes, row_bytes 0.
    const positions = [_]usize{ 256, 512, 768, 1024 };
    const bytes = [_]u64{ 10, 10, 10, 10 };
    // shed arm: at position 1024 the shed can thin down to 20 bytes.
    try t.expectEqual(
        @as(?usize, 1024),
        HotPrefixCache.trimLenForBudgetPure(25, 4096, 0, &positions, &bytes, .min_span, null),
    );
    // ungated arm bills every lower checkpoint: 1024 costs all four (40), over the 25-byte budget.
    var all_lower_at_1024: u64 = 0;
    for (bytes) |b| all_lower_at_1024 += b;
    try t.expectEqual(@as(u64, 40), all_lower_at_1024);
    try t.expect(all_lower_at_1024 > 25);
    try t.expectEqual(
        @as(?u64, 20),
        HotPrefixCache.shedSurvivorBytes(&positions, &bytes, 25, .min_span),
    );
}

test "prefix cache: the trim-inputs line carries the price, the positions and the chosen bill" {
    // Format pinned on the live 383k fixture.
    const row_bytes: u64 = 13_056;
    const per_cp: u64 = 26 * 1024 * 1024;
    const budget: u64 = 3873 * 1024 * 1024;

    var all_pos: [94]usize = undefined;
    for (all_pos[0..93], 0..) |*p, i| p.* = (i + 1) * 4096;
    all_pos[93] = 383_039;
    var bytes: [94]u64 = undefined;
    for (&bytes) |*b| b.* = per_cp;

    var buf: [768]u8 = undefined;
    // Long list: elided at TRIM_LOG_MAX_POS, but the count stays exact.
    {
        const line = HotPrefixCache.formatTrimInputs(&buf, 383_069, row_bytes, budget, &all_pos, &bytes, all_pos.len, 126_976, true);
        try testing.expect(std.mem.startsWith(u8, line, "  [hot-cache] trim inputs: tokens=383069 row_bytes=13056 budget=3873.00 MB list_len=94 arm=shed survivors=["));
        try testing.expect(std.mem.endsWith(u8, line, "\n"));
        try testing.expect(std.mem.indexOf(u8, line, "[4096,8192,12288,") != null);
        try testing.expect(std.mem.indexOf(u8, line, ",...] (32 of 94)") != null);
        try testing.expect(std.mem.indexOf(u8, line, " chosen=126976") != null);
        try testing.expect(std.mem.indexOf(u8, line, " chosen_cp_bytes=27262976") != null);
        try testing.expectEqual(@as(usize, 1), std.mem.count(u8, line, "\n"));
        try testing.expect(line.len < buf.len);
    }
    {
        const line = HotPrefixCache.formatTrimInputs(&buf, 900, row_bytes, budget, all_pos[0..3], bytes[0..3], 3, 8192, true);
        try testing.expect(std.mem.indexOf(u8, line, "survivors=[4096,8192,12288] (3 of 3)") != null);
        try testing.expect(std.mem.indexOf(u8, line, "...") == null);
    }
    {
        const line = HotPrefixCache.formatTrimInputs(&buf, 900, row_bytes, budget, all_pos[0..2], bytes[0..2], 2, null, true);
        try testing.expect(std.mem.indexOf(u8, line, " chosen=none") != null);
        try testing.expect(std.mem.indexOf(u8, line, "chosen_cp_bytes") == null);
    }
    {
        const line = HotPrefixCache.formatTrimInputs(&buf, 900, row_bytes, budget, all_pos[0..0], bytes[0..0], 0, 512, true);
        try testing.expect(std.mem.indexOf(u8, line, "survivors=[] (0 of 0)") != null);
        try testing.expect(std.mem.indexOf(u8, line, " chosen=512 chosen_cp_bytes=0") != null);
    }
    try testing.expectEqualStrings("shed", HotPrefixCache.trimBillArm(32, true));
    try testing.expectEqualStrings("shed", HotPrefixCache.trimBillArm(HotPrefixCache.SHED_SIM_MAX, true));
    try testing.expectEqualStrings("all_lower", HotPrefixCache.trimBillArm(HotPrefixCache.SHED_SIM_MAX + 1, true));
    {
        const line = HotPrefixCache.formatTrimInputs(&buf, 383_069, row_bytes, budget, &all_pos, &bytes, 200, 126_976, true);
        try testing.expect(std.mem.indexOf(u8, line, "list_len=200 arm=all_lower") != null);
        try testing.expect(std.mem.indexOf(u8, line, ",...] (32 of 200)") != null);
    }
}

test "prefix cache: the trim's row price is the entry's own bytes divided by its rows" {
    // The trim price divides each of the six quantized arrays by its own `shape[2]`, a layout
    // assumption; pin the invariant (price x capacity == snapshot bytes) rather than the constant.
    const s = mlx.gpuStream();

    for ([_]kv_quant.KVQuantConfig{
        kv_quant.KVQuantConfig.dense,
        kv_quant.KVQuantConfig.affine(8),
        kv_quant.KVQuantConfig.affine(4),
        kv_quant.KVQuantConfig.symI8(),
    }) |cfg| {
        if (cfg.scheme == .sym_i8 and (!mlx.metalKernelsAvailable() or mlx.noGpuBackend())) continue; // a Metal append
        var cache = try KVCache.initWithConfig(testing.allocator, 2, cfg);
        defer cache.deinit();

        // qwen4_exp's own attention shape: 2 kv heads, head_dim 256.
        const mk = struct {
            fn f(str: mlx.mlx_stream, len: c_int) !mlx.mlx_array {
                const shape = [_]c_int{ 1, 2, len, 256 };
                var a = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_ones(&a, &shape, 4, .bfloat16, str));
                return a;
            }
        }.f;
        // Two writes so the second crosses a growth event.
        for ([_]c_int{ 64, 40 }) |n| {
            const k = try mk(s, n);
            defer _ = mlx.mlx_array_free(k);
            var dv = try cache.update(0, k, k, s, 0);
            dv.deinit();
            const k2 = try mk(s, n);
            defer _ = mlx.mlx_array_free(k2);
            var dv2 = try cache.update(1, k2, k2, s, 0);
            dv2.deinit();
        }

        var snap = try cache.snapshot();
        defer snap.deinit();

        const row_bytes = HotPrefixCache.snapshotRows(&snap).width;
        const total = HotPrefixCache.snapshotBytes(&snap);
        try testing.expect(row_bytes > 0);

        const cap: u64 = @intCast(mlx.getShape(snap.entries[0].keys)[2]);
        try testing.expect(cap >= 104);
        try testing.expectEqual(total, row_bytes * cap);

        // Per token: 2 layers of (K+V) at 2 heads x 256 dims; affine packs to `bits` plus scale and bias per group of 64,
        // sym_i8 packs 8-bit codes plus fp16 scale (no bias) per group of 16.
        const per_layer: u64 = switch (cfg.scheme) {
            .off => 2 * (2 * 256 * 2),
            .affine => blk: {
                const packed_b: u64 = 2 * 256 * @as(u64, cfg.bits) / 8;
                const groups: u64 = 2 * 256 / cfg.group_size;
                break :blk 2 * (packed_b + groups * 2 * 2);
            },
            .sym_i8 => blk: {
                const packed_b: u64 = 2 * 256;
                const groups: u64 = 2 * 256 / cfg.group_size;
                break :blk 2 * (packed_b + groups * 2);
            },
        };
        try testing.expectEqual(2 * per_layer, row_bytes);
    }
}

test "HotPrefixCache: a bounded disk flush leaves disk_dirty set and later flushes complete the entry — never a whole-entry claim in between" {
    // A long entry reaches the tier in pieces; each piece is a valid shorter entry and the next
    // `flushPendingDisk` extends it.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-partial", 0, 128);
    defer hc.deinit();
    hc.disk.?.max_flush_bytes = 1; // one chunk per flush: the bounded shape

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);
    _ = try hc.commit(&cache, &tokens, false);
    try testing.expect(hc.disk_dirty);

    // 600 tokens at 128/chunk = 5 chunks; each flush lands one.
    var flushes: usize = 0;
    var last_kv: u32 = 0;
    while (hc.disk_dirty and flushes < 10) : (flushes += 1) {
        hc.flushPendingDisk(s);
        const d = &hc.disk.?;
        try testing.expectEqual(@as(usize, 1), d.entryCount());
        const kv = d.entries.items[0].kv_len;
        try testing.expect(kv >= last_kv);
        if (hc.disk_dirty) try testing.expectEqual(@as(u32, 0), kv % 128);
        const m = d.bestMatch(&tokens, false, kv_quant.KVQuantConfig.dense, &.{}).?;
        try testing.expectEqual(kv, m.usable);
        last_kv = kv;
    }
    try testing.expect(!hc.disk_dirty);
    try testing.expectEqual(@as(usize, 5), flushes);
    try testing.expectEqual(@as(u32, 600), hc.disk.?.entries.items[0].kv_len);
}

/// Persisted rows of the disk entry whose token record is exactly `toks`; 0 = none.
fn testDiskKvLen(d: *const kv_disk_cache.DiskTier, toks: []const u32) u32 {
    for (d.entries.items) |*e| {
        if (std.mem.eql(u32, e.tokens, toks)) return e.kv_len;
    }
    return 0;
}

/// Three distinct 600-token sessions over one filled cache (5 chunks of 128 each).
fn testThreeSessions() [3][600]u32 {
    var toks: [3][600]u32 = undefined;
    for (&toks, 0..) |*row, k| {
        for (row, 0..) |*t, i| t.* = @intCast(i + 7 + k * 100_000);
    }
    return toks;
}

/// Is `toks` whole on the tier, by the index and by the files?
fn testWholeOnDisk(d: *kv_disk_cache.DiskTier, cache: *const KVCache, toks: []const u32) bool {
    const id = d.fullPrefixEntryId(cache.entries, cache.step, toks, false, cache.config, &.{}) orelse return false;
    return d.entryWholeOnDisk(id);
}

test "HotPrefixCache: idle flushes land every finished session whole, oldest owed first" {
    // Sessions that finish back to back each land one slice. The idle loop must then finish all of
    // them, starting with the oldest; finishing only the newest restored the others short on restart.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];

    const toks = testThreeSessions();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-idle-all", 0, 128);
    defer hc.deinit();
    hc.disk.?.max_flush_bytes = 1; // one chunk per slice
    const d = &hc.disk.?;

    for (&toks) |*t| {
        _ = try hc.commit(&cache, t, false);
        hc.flushPendingDisk(s); // the finish path
    }
    for (&toks) |*t| try testing.expectEqual(@as(u32, 128), testDiskKvLen(d, t));

    try testing.expect(hc.flushOwedSlice(s) == .progress);
    try testing.expectEqual(@as(u32, 256), testDiskKvLen(d, &toks[0]));
    try testing.expectEqual(@as(u32, 128), testDiskKvLen(d, &toks[1]));
    try testing.expectEqual(@as(u32, 128), testDiskKvLen(d, &toks[2]));

    var calls: usize = 1;
    while (calls < 50 and hc.flushOwedSlice(s) != .done) calls += 1;
    try testing.expect(calls < 50);
    try testing.expect(!hc.disk_dirty);
    for (&toks) |*t| try testing.expect(testWholeOnDisk(d, &cache, t));
}

test "HotPrefixCache: the idle flush skips a checked-out entry and never reports an unwritable one owed" {
    // A checked-out entry's bytes are the slot's; an entry under the persist floor never lands.
    // Neither may keep the idle loop spinning, and a returned checkout is owed again.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];

    const toks = testThreeSessions();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-idle-skip", 0, 128);
    defer hc.deinit();
    const d = &hc.disk.?;

    _ = try hc.commit(&cache, toks[1][0..100], false); // under MIN_PERSIST_TOKENS
    _ = try hc.commit(&cache, &toks[0], false);
    (try testEntryFor(&hc, &toks[0])).checked_out_by = 1;

    var calls: usize = 0;
    while (calls < 5 and hc.flushOwedSlice(s) != .done) calls += 1;
    try testing.expect(calls < 5);
    try testing.expectEqual(@as(usize, 0), d.entryCount());

    hc.releaseCheckout(1, "test");
    calls = 0;
    while (calls < 5 and hc.flushOwedSlice(s) != .done) calls += 1;
    try testing.expect(calls < 5);
    try testing.expect(testWholeOnDisk(d, &cache, &toks[0]));
}

test "HotPrefixCache: a failed background write costs only its own session; the idle flush moves on" {
    // Failure matrix row 1: the writer loses one of the oldest session's chunks. The others still
    // land whole and the idle loop ends.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];

    const toks = testThreeSessions();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-idle-fail", 0, 128);
    defer hc.deinit();
    const d = &hc.disk.?;
    d.enableBackgroundWriter();
    try testing.expect(d.writer != null);
    d.max_flush_bytes = 1;

    for (&toks) |*t| {
        _ = try hc.commit(&cache, t, false);
        hc.flushPendingDisk(s);
    }
    d.writer.?.injectFailure("/e1/c000002", .write);

    var calls: usize = 0;
    while (calls < 50 and hc.flushOwedSlice(s) != .done) {
        d.drainWriter(); // let each failure land before the next slice reads the index
        calls += 1;
    }
    try testing.expect(calls < 50);
    d.drainWriter();
    _ = d.harvestWriteFailures();
    try testing.expect(d.writeErrors() >= 1);
    try testing.expect(testWholeOnDisk(d, &cache, &toks[1]));
    try testing.expect(testWholeOnDisk(d, &cache, &toks[2]));
}

test "HotPrefixCache: a qwen3_5 RAM-first cache arms the background writer and chunk share" {
    // RAM-first used to write synchronously and rewrite every chunk of a turn that diverged
    // inside the generated span. SSD-first stays as it was.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];

    const orig_ssd = ssd_first_override;
    defer ssd_first_override = orig_ssd;
    ssd_first_override = true; // the env switch is not on trial
    kv_disk_cache.chunk_share_override = true;
    defer kv_disk_cache.chunk_share_override = null;
    const config = model_mod.ModelConfig{ .model_type = "qwen3_5", .has_hybrid_layers = true };

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);
    var tok_a: [600]u32 = undefined;
    var tok_b: [600]u32 = undefined;
    for (&tok_a, &tok_b, 0..) |*a, *b, i| {
        a.* = @intCast(i + 7);
        b.* = if (i < 520) @intCast(i + 7) else @intCast(9000 + i); // 4 whole chunks shared
    }

    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-arm-ram", 0, 128);
        defer hc.deinit();
        hc.armDiskTier(&config);
        const d = &hc.disk.?;
        try testing.expect(!hc.ssd_first);
        try testing.expect(!d.ssd_first);
        try testing.expect(d.writer != null);
        try testing.expectEqual(@as(u64, 512 * 1024 * 1024), d.max_flush_bytes);

        _ = try hc.commit(&cache, &tok_a, false);
        while (hc.flushOwedSlice(s) != .done) {}
        d.drainWriter();
        _ = try hc.commit(&cache, &tok_b, false);
        while (hc.flushOwedSlice(s) != .done) {}
        d.drainWriter();
        try testing.expectEqual(@as(usize, 2), d.entryCount());
        var inherited: u32 = 0;
        for (d.entries.items) |*e| inherited = @max(inherited, e.inherited_chunks);
        try testing.expectEqual(@as(u32, 4), inherited);
        try testing.expect(testWholeOnDisk(d, &cache, &tok_b));
    }
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 0, 0); // --no-prefix-cache-ram
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-arm-ssd", 0, 128);
        defer hc.deinit();
        hc.disk.?.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
        hc.armDiskTier(&config);
        try testing.expect(hc.ssd_first);
        try testing.expect(hc.disk.?.ssd_first);
        try testing.expect(hc.disk.?.writer != null);
    }
}

/// Advances `step` ms on every read, so a deadline cuts after a known number of slices.
const TestStepClock = struct {
    now: *i64,
    step: i64,
    pub fn nowMs(self: TestStepClock) i64 {
        self.now.* += self.step;
        return self.now.*;
    }
};

/// Three sessions committed back to back, each with one finish-path slice landed (128 of 600).
fn testOwedSessions(hc: *HotPrefixCache, cache: *const KVCache, toks: *const [3][600]u32, s: mlx.mlx_stream) !void {
    hc.disk.?.max_flush_bytes = 1; // one chunk per slice
    for (toks) |*t| {
        _ = try hc.commit(cache, t, false);
        hc.flushPendingDisk(s);
    }
}

test "HotPrefixCache: the shutdown flush lands every owed session whole and tallies it" {
    // SIGTERM with sessions still owed slices: before the deadline, each lands whole.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];

    const toks = testThreeSessions();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-sd-all", 0, 128);
    defer hc.deinit();
    try testOwedSessions(&hc, &cache, &toks, s);

    var now: i64 = 0;
    const t = shutdownPersist(&.{.{ .hc = &hc, .s = s }}, TestStepClock{ .now = &now, .step = 1 }, 1_000_000);
    for (&toks) |*k| try testing.expect(testWholeOnDisk(&hc.disk.?, &cache, k));
    try testing.expectEqual(@as(u32, 3), t.written);
    try testing.expectEqual(@as(u32, 0), t.left_deadline);
    try testing.expectEqual(@as(u64, 0), t.failures);
    try testing.expect(t.bytes > 0);
    try testing.expect(!hc.disk_dirty);
}

test "HotPrefixCache: a shutdown deadline stops between slices, oldest first, and leaves valid shorter entries" {
    // The clock reads 10 before slice 1 and 20 after it; the next start (30) plus the longest
    // slice (10) passes 35, so exactly one slice runs. A restart must read what landed.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];

    const toks = testThreeSessions();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-sd-cut", 0, 128);
    defer hc.deinit();
    try testOwedSessions(&hc, &cache, &toks, s);

    var now: i64 = 0;
    const t = shutdownPersist(&.{.{ .hc = &hc, .s = s }}, TestStepClock{ .now = &now, .step = 10 }, 35);
    try testing.expectEqual(@as(u32, 3), t.left_deadline);
    try testing.expectEqual(@as(u32, 0), t.written);
    try testing.expectEqual(@as(u32, 256), testDiskKvLen(&hc.disk.?, &toks[0]));
    try testing.expectEqual(@as(u32, 128), testDiskKvLen(&hc.disk.?, &toks[1]));
    try testing.expectEqual(@as(u32, 128), testDiskKvLen(&hc.disk.?, &toks[2]));

    var again = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-sd-cut", 0, 128);
    defer again.deinit();
    try testing.expectEqual(@as(usize, 3), again.entryCount());
    try testing.expectEqual(@as(u32, 256), testDiskKvLen(&again, &toks[0]));
    try testing.expectEqual(@as(u32, 128), testDiskKvLen(&again, &toks[2]));
}

test "HotPrefixCache: the shutdown flush skips a checked-out entry and counts it" {
    // Its bytes are the in-flight slot's; the flush writes the others and reports the skip.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];

    const toks = testThreeSessions();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-sd-out", 0, 128);
    defer hc.deinit();
    try testOwedSessions(&hc, &cache, &toks, s);
    (try testEntryFor(&hc, &toks[0])).checked_out_by = 1;
    defer hc.releaseCheckout(1, "test");

    var now: i64 = 0;
    const t = shutdownPersist(&.{.{ .hc = &hc, .s = s }}, TestStepClock{ .now = &now, .step = 1 }, 1_000_000);
    try testing.expectEqual(@as(u32, 1), t.checked_out);
    try testing.expectEqual(@as(u32, 2), t.written);
    try testing.expectEqual(@as(u32, 128), testDiskKvLen(&hc.disk.?, &toks[0]));
    try testing.expect(testWholeOnDisk(&hc.disk.?, &cache, &toks[1]));
}

test "HotPrefixCache: a failed write during the shutdown flush is counted and the flush moves on" {
    // Failure matrix row 1 at SIGTERM: the writer loses one of the oldest session's chunks.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];

    const toks = testThreeSessions();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-sd-fail", 0, 128);
    defer hc.deinit();
    hc.disk.?.enableBackgroundWriter();
    try testing.expect(hc.disk.?.writer != null);
    try testOwedSessions(&hc, &cache, &toks, s);
    hc.disk.?.drainWriter();
    hc.disk.?.writer.?.injectFailure("/e1/c000002", .write);

    var now: i64 = 0;
    const t = shutdownPersist(&.{.{ .hc = &hc, .s = s }}, TestStepClock{ .now = &now, .step = 1 }, 1_000_000);
    try testing.expect(t.failures >= 1);
    try testing.expectEqual(@as(u32, 0), t.left_deadline);
    try testing.expect(testWholeOnDisk(&hc.disk.?, &cache, &toks[1]));
    try testing.expect(testWholeOnDisk(&hc.disk.?, &cache, &toks[2]));
}

test "HotPrefixCache: the shutdown flush reports a volume under its reserve as declined, not written" {
    // A declined store writes nothing; the summary must say why the sessions were left.
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];

    const toks = testThreeSessions();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
    hc.ssd_first = true;
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-sd-declined", 0, 128);
    defer hc.deinit();
    hc.disk.?.ssd_first = true;
    hc.disk.?.armTestSpace(10 * 1024 * 1024 * 1024, 512 * 1024 * 1024 * 1024);
    _ = try hc.commit(&cache, &toks[0], false);
    _ = try hc.commit(&cache, &toks[1], false);

    var now: i64 = 0;
    const t = shutdownPersist(&.{.{ .hc = &hc, .s = s }}, TestStepClock{ .now = &now, .step = 1 }, 1_000_000);
    try testing.expect(t.left_declined >= 2);
    try testing.expectEqual(@as(u32, 0), t.written);
    try testing.expectEqual(@as(u32, 0), t.left_deadline);
    try testing.expectEqual(@as(usize, 0), hc.disk.?.entryCount());
}

// ── Restore by move (checkout) ──

/// Live Metal bytes, with the allocator pool pinned first.
fn testLiveBytes(s: mlx.mlx_stream) u64 {
    _ = mlx.mlx_synchronize(s);
    _ = mlx.mlx_clear_cache();
    var live: usize = 0;
    _ = mlx.mlx_get_active_memory(&live);
    return @intCast(live);
}

/// Bytes of one layer's key buffer (capacity, not logical rows).
fn testKeyBufferBytes(cache: *KVCache, layer: usize) u64 {
    const sh = mlx.getShape(cache.entries[layer].keys);
    return @as(u64, @intCast(sh[0])) * @as(u64, @intCast(sh[1])) *
        @as(u64, @intCast(sh[2])) * @as(u64, @intCast(sh[3])) * 4; // f32
}

fn testCheckoutCache(hc: *HotPrefixCache, s: mlx.mlx_stream, tokens: []const u32, reserve: usize) !void {
    var donor = try KVCache.init(testing.allocator, 1);
    defer donor.deinit();
    donor.reserve(reserve);
    try testFillCache(&donor, s, 1, @intCast(tokens.len));
    _ = try hc.commit(&donor, tokens, false);
}

test "restore by move: a full-prefix hit checks the entry out and the append donates in place" {
    // `KVCache.restore` binds through `mlx_array_set`, so the entry keeps a second reference and
    // the first `writeAtOffset` cannot donate: `copy_gpu` privatised the whole prefix (5.13 GB /
    // ~110 ms at 393k, 45% of the warm TTFT). The observable is allocation, not address: under
    // suite-wide pressure the buffer pool recycles addresses.
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    // The prompt extends the entry: a full-prefix hit whose commit will replace this same entry.
    var prompt: [608]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(i + 7);
    // A reservation big enough that one buffer dwarfs any pool noise.
    const reserve: usize = 1 << 20;

    var moved_bytes: [64]f32 = undefined;
    var copied_bytes: [64]f32 = undefined;
    var moved_delta: u64 = 0;
    var copied_delta: u64 = 0;
    var buf_bytes: u64 = 0;

    // Arm A: the move.
    {
        restore_move_override = true;
        defer restore_move_override = null;
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.ssd_first = true;
        defer hc.deinit();
        try testCheckoutCache(&hc, s, &tokens, reserve);

        var slot = try KVCache.init(testing.allocator, 1);
        defer slot.deinit();
        var moe_off: usize = 0;
        const res = try hc.lookupAndRestoreForSlot(&slot, &moe_off, null, s, &prompt, false, &.{}, null, null, 0xA11CE);
        try testing.expectEqual(@as(usize, 600), res.matched);
        // The transfer is the scheduler's second step, taken at the last point
        // before the first write (see `donateCheckout`).
        hc.donateCheckout(0xA11CE);

        // The entry gave the buffers up: its handles are empty and it names the slot.
        const e = &hc.entries.items[0];
        try testing.expectEqual(@as(?usize, 0xA11CE), e.checked_out_by);
        try testing.expect(e.snapshot.entries[0].keys.ctx == null);
        try testing.expect(e.snapshot.entries[0].values.ctx == null);

        slot.evalState();
        buf_bytes = testKeyBufferBytes(&slot, 0);
        const before = testLiveBytes(s);
        try testWriteCacheLayer(&slot, s, 0, 600, 8);
        slot.evalState();
        moved_delta = testLiveBytes(s) -| before;
        try testReadKeyRows(&slot, 0, 596, &moved_bytes);
    }

    // Arm B: the kill switch, the refcount share, same bytes by a different buffer.
    {
        restore_move_override = false;
        defer restore_move_override = null;
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.ssd_first = true;
        defer hc.deinit();
        try testCheckoutCache(&hc, s, &tokens, reserve);

        var slot = try KVCache.init(testing.allocator, 1);
        defer slot.deinit();
        var moe_off: usize = 0;
        const res = try hc.lookupAndRestoreForSlot(&slot, &moe_off, null, s, &prompt, false, &.{}, null, null, 0xA11CE);
        try testing.expectEqual(@as(usize, 600), res.matched);
        const e = &hc.entries.items[0];
        try testing.expectEqual(@as(?usize, null), e.checked_out_by);
        try testing.expect(e.snapshot.entries[0].keys.ctx != null);

        slot.evalState();
        try testing.expectEqual(buf_bytes, testKeyBufferBytes(&slot, 0));
        const before = testLiveBytes(s);
        try testWriteCacheLayer(&slot, s, 0, 600, 8);
        slot.evalState();
        copied_delta = testLiveBytes(s) -| before;
        try testReadKeyRows(&slot, 0, 596, &copied_bytes);
    }

    // The share arm had to copy a second capacity-shaped buffer.
    try testing.expect(copied_delta > buf_bytes);
    // The move arm allocated nothing beyond the tail; a quarter of one buffer is a loose ceiling.
    try testing.expect(moved_delta * 4 < buf_bytes);
    try testing.expectEqualSlices(f32, &copied_bytes, &moved_bytes);
}

fn testReadKeyRows(cache: *KVCache, layer: usize, row: usize, out: []f32) !void {
    cache.evalState();
    const p = mlx.mlx_array_data_float32(cache.entries[layer].keys) orelse return error.NotEvaluated;
    for (out, 0..) |*v, i| v.* = p[row * 8 + i];
}

test "a one-token prompt that hits its own entry prefills cold: a restore leaves a token to forward" {
    const s = mlx.gpuStream();
    const tokens = [_]u32{42};
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    try testCheckoutCache(&hc, s, &tokens, 64);
    var slot = try KVCache.init(testing.allocator, 1);
    defer slot.deinit();
    var moe_off: usize = 0;
    const res = try hc.lookupAndRestoreForSlot(&slot, &moe_off, null, s, &tokens, false, &.{}, null, null, 7);
    try testing.expectEqual(@as(usize, 0), res.matched);
    try testing.expectEqual(@as(usize, 0), moe_off);
    try testing.expect(hc.last_restored_used == null);
}

test "restore by move ON DEMAND: a share that does not fit is taken over, off SSD-first" {
    // The admission pass converts a full-entry hit into a checkout; a partial hit and a second call decline.
    const s = mlx.gpuStream();
    restore_move_override = true;
    defer restore_move_override = null;
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var prompt: [608]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(i + 7);
    var diverged = prompt;
    diverged[500] = 999_999;

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    try testCheckoutCache(&hc, s, &tokens, 4096);

    var slot = try KVCache.init(testing.allocator, 1);
    defer slot.deinit();
    var moe_off: usize = 0;
    const partial = try hc.lookupAndRestoreForSlot(&slot, &moe_off, null, s, &diverged, false, &.{}, null, null, 7);
    try testing.expectEqual(@as(usize, 500), partial.matched);
    try testing.expect(!hc.checkoutRestored(7, diverged.len));

    const res = try hc.lookupAndRestoreForSlot(&slot, &moe_off, null, s, &prompt, false, &.{}, null, null, 7);
    try testing.expectEqual(@as(usize, 600), res.matched);
    try testing.expect(!res.checked_out);
    try testing.expect(hc.checkoutRestored(7, prompt.len));
    try testing.expectEqual(@as(?usize, 7), hc.entries.items[0].checked_out_by);
    try testing.expect(!hc.checkoutRestored(7, prompt.len));

    hc.releaseCheckout(7, "prefill refused");
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(?usize, null), hc.entries.items[0].checked_out_by);
    try testing.expect(hc.entries.items[0].snapshot.entries[0].keys.ctx != null);
}

test "restore by move: a partial-prefix hit keeps the refcount-share" {
    // A prompt that diverges from the entry makes no replace promise: its commit lands as a new entry.
    const s = mlx.gpuStream();
    restore_move_override = true;
    defer restore_move_override = null;
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var prompt: [600]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(i + 7);
    prompt[500] = 999_999; // diverge

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.ssd_first = true;
    defer hc.deinit();
    try testCheckoutCache(&hc, s, &tokens, 4096);

    var slot = try KVCache.init(testing.allocator, 1);
    defer slot.deinit();
    var moe_off: usize = 0;
    const res = try hc.lookupAndRestoreForSlot(&slot, &moe_off, null, s, &prompt, false, &.{}, null, null, 7);
    try testing.expectEqual(@as(usize, 500), res.matched);
    try testing.expectEqual(@as(?usize, null), hc.entries.items[0].checked_out_by);
    try testing.expect(hc.entries.items[0].snapshot.entries[0].keys.ctx != null);
}

test "restore by move: a refusal BEFORE the append hands the entry back INTACT" {
    // Turn B restored a 364k entry by move, the admission pass refused before any forward, and
    // `finishSlot` dropped the checked-out entry. The checkout is a promise, not a transfer:
    // a slot that ends before the donate hands the entry back as it was.
    const s = mlx.gpuStream();
    restore_move_override = true;
    defer restore_move_override = null;
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var prompt: [608]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(i + 7);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.ssd_first = true;
    defer hc.deinit();
    try testCheckoutCache(&hc, s, &tokens, 4096);
    const billed_before = hc.current_kv_bytes;
    try testing.expect(billed_before > 0);

    var slot = try KVCache.init(testing.allocator, 1);
    defer slot.deinit();
    var moe_off: usize = 0;
    const res = try hc.lookupAndRestoreForSlot(&slot, &moe_off, null, s, &prompt, false, &.{}, null, null, 42);
    try testing.expect(res.checked_out);
    const lru_before = hc.entries.items[0].last_used;

    // The refusal: `runPrefill` returns before `Generator.initWithOptions`, so
    // `donateCheckout` never ran and the entry never gave its handles up.
    try testing.expect(!hc.entries.items[0].checkout_donated);
    hc.releaseCheckout(42, "prefill refused");

    // The entry is whole: same tokens, live handles, same bill, same LRU position, restorable.
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    const e = &hc.entries.items[0];
    try testing.expectEqual(@as(usize, 600), e.tokens.len);
    try testing.expectEqual(@as(?usize, null), e.checked_out_by);
    try testing.expect(e.snapshot.entries[0].keys.ctx != null);
    try testing.expect(e.snapshot.entries[0].values.ctx != null);
    try testing.expectEqual(billed_before, hc.current_kv_bytes);
    try testing.expectEqual(lru_before, e.last_used);

    // ...and the proof: a second slot restores the same prefix from it.
    var slot2 = try KVCache.init(testing.allocator, 1);
    defer slot2.deinit();
    var moe_off2: usize = 0;
    const again = try hc.lookupAndRestoreForSlot(&slot2, &moe_off2, null, s, &prompt, false, &.{}, null, null, 43);
    try testing.expectEqual(@as(usize, 600), again.matched);
    hc.releaseCheckout(43, "second slot ended");
}

test "restore by move: a slot that ends without committing DROPS its checked-out entry" {
    // The bytes die with the slot; `finishSlot` releases unconditionally. `testing.allocator` is the free-once bar.
    const s = mlx.gpuStream();
    restore_move_override = true;
    defer restore_move_override = null;
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var prompt: [608]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(i + 7);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.ssd_first = true;
    defer hc.deinit();
    try testCheckoutCache(&hc, s, &tokens, 4096);
    const billed_before = hc.current_kv_bytes;
    try testing.expect(billed_before > 0);

    var slot = try KVCache.init(testing.allocator, 1);
    var moe_off: usize = 0;
    _ = try hc.lookupAndRestoreForSlot(&slot, &moe_off, null, s, &prompt, false, &.{}, null, null, 42);
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);

    // Admitted and about to write: the handles go over.
    hc.donateCheckout(42);
    try testing.expect(hc.entries.items[0].checkout_donated);
    try testing.expect(hc.entries.items[0].snapshot.entries[0].keys.ctx == null);

    hc.releaseCheckout(42, "cancelled");
    try testing.expectEqual(@as(usize, 0), hc.entries.items.len);
    try testing.expectEqual(@as(u64, 0), hc.current_kv_bytes);
    // Idempotent.
    hc.releaseCheckout(42, "cancelled");
    hc.releaseCheckout(43, "cancelled");
    slot.deinit();
}

test "restore by move: a commit RECLAIMS the checked-out entry with the grown buffers" {
    // The happy path: the replace arm installs the grown snapshot and clears the mark.
    const s = mlx.gpuStream();
    restore_move_override = true;
    defer restore_move_override = null;
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var prompt: [608]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(i + 7);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.ssd_first = true;
    defer hc.deinit();
    try testCheckoutCache(&hc, s, &tokens, 4096);

    var slot = try KVCache.init(testing.allocator, 1);
    defer slot.deinit();
    var moe_off: usize = 0;
    _ = try hc.lookupAndRestoreForSlot(&slot, &moe_off, null, s, &prompt, false, &.{}, null, null, 42);
    try testing.expect(hc.entries.items[0].checked_out_by != null);
    try testWriteCacheLayer(&slot, s, 0, 600, 8);

    _ = try hc.commit(&slot, &prompt, false);
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    const e = &hc.entries.items[0];
    try testing.expectEqual(@as(?usize, null), e.checked_out_by);
    try testing.expectEqual(@as(usize, 608), e.tokens.len);
    try testing.expect(e.snapshot.entries[0].keys.ctx != null);
    hc.releaseCheckout(42, "finished");
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);

    var slot2 = try KVCache.init(testing.allocator, 1);
    defer slot2.deinit();
    var moe_off2: usize = 0;
    const res2 = try hc.lookupAndRestore(&slot2, &moe_off2, null, s, &prompt, false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 607), res2.matched);
}

test "restore by move: a checked-out entry is invisible to a second slot, to eviction and to the published residency" {
    // Its snapshot is empty: invisible to a second slot, to eviction and to the guard.
    const s = mlx.gpuStream();
    restore_move_override = true;
    defer restore_move_override = null;
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var prompt: [608]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(i + 7);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    hc.ssd_first = true;
    defer hc.deinit();
    try testCheckoutCache(&hc, s, &tokens, 4096);

    var slot = try KVCache.init(testing.allocator, 1);
    defer slot.deinit();
    var moe_off: usize = 0;
    _ = try hc.lookupAndRestoreForSlot(&slot, &moe_off, null, s, &prompt, false, &.{}, null, null, 42);
    const billed = hc.entries.items[0].kv_bytes;
    try testing.expect(billed > 0);

    // (c) a second slot misses.
    var slot2 = try KVCache.init(testing.allocator, 1);
    defer slot2.deinit();
    var moe_off2: usize = 0;
    const res2 = try hc.lookupAndRestoreForSlot(&slot2, &moe_off2, null, s, &prompt, false, &.{}, null, null, 43);
    try testing.expectEqual(@as(usize, 0), res2.matched);
    try testing.expect(!res2.full_match);
    try testing.expectEqual(@as(usize, 0), slot2.step);
    try testing.expectEqual(@as(?usize, 42), hc.entries.items[0].checked_out_by);

    // (d) nothing to reclaim, no digest to publish.
    const digests = try hc.digestsAlloc(testing.allocator, false);
    defer testing.allocator.free(digests);
    try testing.expectEqual(@as(usize, 0), digests.len);
    try testing.expectEqual(@as(u64, 0), hc.reclaimableBytes());
    try testing.expectEqual(@as(u64, 0), hc.reclaimableBytesFor(&prompt));
    // The bill still counts it: the bytes really are resident, in the slot.
    try testing.expectEqual(billed, hc.residentBytes());

    // Eviction cannot take it.
    const Never = struct {
        fn fits(_: ?*anyopaque) bool {
            return false;
        }
    };
    const report = hc.evictLruToAdmit(608, null, Never.fits, false);
    try testing.expectEqual(@as(usize, 0), report.entries);
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(?usize, 42), hc.entries.items[0].checked_out_by);

    hc.releaseCheckout(42, "test teardown");
}

test "restore by move: the policy is off outside the SSD-first arm and under the kill switch" {
    // Eligible: SSD-first, enabled, no pending flush, whole entry matched, something to append.
    try testing.expect(HotPrefixCache.checkoutEligible(true, true, false, 600, 600, 608, true));
    try testing.expect(!HotPrefixCache.checkoutEligible(false, true, false, 600, 600, 608, true));
    try testing.expect(!HotPrefixCache.checkoutEligible(true, false, false, 600, 600, 608, true));
    try testing.expect(!HotPrefixCache.checkoutEligible(true, true, false, 600, 600, 608, false));
    try testing.expect(!HotPrefixCache.checkoutEligible(true, true, true, 600, 600, 608, true));
    try testing.expect(!HotPrefixCache.checkoutEligible(true, true, false, 600, 500, 608, true));
    try testing.expect(!HotPrefixCache.checkoutEligible(true, true, false, 600, 600, 600, true));
    try testing.expect(!HotPrefixCache.checkoutEligible(true, true, false, 0, 0, 608, true));
}

/// The resident entry whose token record is exactly `toks`.
fn testEntryFor(hc: *HotPrefixCache, toks: []const u32) !*Entry {
    for (hc.entries.items) |*e| {
        if (std.mem.eql(u32, e.tokens, toks)) return e;
    }
    return error.EntryGone;
}

test "SSD-first: a chunk write that fails AFTER the pass invalidates the entry — RAM is never dropped against it" {
    // Pass N stages A and skips it (pending). The writer then loses `c000003` but, FIFO, still
    // lands meta.json, so the index keeps a non-zero `chunk_bytes[3]`. Pass N+1 must not call
    // A durable. The bar is the verdict (`spill_durable`), not the eviction it licenses.
    const io = std.testing.io;
    const s = mlx.gpuStream();

    var tok_a: [600]u32 = undefined;
    for (&tok_a, 0..) |*t, i| t.* = @intCast(i + 7);
    var tok_b: [600]u32 = undefined;
    for (&tok_b, 0..) |*t, i| t.* = @intCast(i + 90_000);

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 600);

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
    hc.ssd_first = true;
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-poison", 0, 128);
    defer hc.deinit();
    hc.disk.?.ssd_first = true;
    hc.disk.?.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    hc.disk.?.enableBackgroundWriter();
    hc.ssd_idle_mem = 64 * 1024 * 1024 * 1024;

    _ = try hc.commit(&cache, &tok_a, false);

    testDropPending(&hc); // the spill path: A only in RAM
    _ = try hc.commit(&cache, &tok_b, false);

    // Pass N: the writer is held, so A's files stay staged.
    hc.disk.?.writer.?.setPaused(true);
    defer hc.disk.?.writer.?.setPaused(false);
    hc.disk.?.writer.?.injectFailure("c000003", .write);
    hc.spillIdleEntries(s);
    try testing.expect(!(try testEntryFor(&hc, &tok_a)).spill_durable);
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    const dead_id = hc.disk.?.entries.items[0].id;

    // Between the passes: chunk 3 dies, meta.json lands.
    hc.disk.?.writer.?.setPaused(false);
    hc.disk.?.drainWriter(); // test-side only: the engine never waits here
    try testing.expect(hc.disk.?.writeErrors() > 0);
    try testing.expectEqual(@as(usize, 5), hc.disk.?.entries.items[0].chunk_bytes.len);

    // The failure names its entry, so a restore from it misses.
    try testing.expectEqual(@as(usize, 1), hc.disk.?.harvestWriteFailures());
    try testing.expect(hc.disk.?.entries.items[0].poisoned);
    try testing.expect(hc.disk.?.bestMatch(&tok_a, false, cache.config, &.{}) == null);
    try testing.expect(!hc.disk.?.holdsFullPrefix(cache.entries, cache.step, &tok_a, false, cache.config, &.{}));

    // Pass N+1: A is not durable; the dead directory is reclaimed and the rebuild is staged.
    hc.disk.?.writer.?.setPaused(true);
    defer hc.disk.?.writer.?.setPaused(false);
    hc.spillIdleEntries(s);
    try testing.expect(!(try testEntryFor(&hc, &tok_a)).spill_durable);
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    try testing.expect(hc.disk.?.entries.items[0].id != dead_id);

    // Control: with the writer healthy the same entry is durable and restores whole.
    hc.disk.?.writer.?.injectFailure(null, .write);
    hc.disk.?.writer.?.setPaused(false);
    hc.disk.?.drainWriter();
    hc.spillIdleEntries(s);
    try testing.expect((try testEntryFor(&hc, &tok_a)).spill_durable);

    hc.ssd_idle_mem = 0;
    hc.spillIdleEntries(s);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expectEqualSlices(u32, &tok_b, hc.entries.items[0].tokens);

    var back = try KVCache.init(testing.allocator, 1);
    defer back.deinit();
    var moe_off: usize = 0;
    const res = try hc.lookupAndRestore(&back, &moe_off, null, s, &tok_a, false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 599), res.matched);
}

test "SSD-first: a write failure inside the SAME pass still keeps the entry resident" {
    // The same-pass interleaving (`writeErrors() != errs_before`), via a submit-time injection.
    const io = std.testing.io;
    const s = mlx.gpuStream();

    var tok_a: [600]u32 = undefined;
    for (&tok_a, 0..) |*t, i| t.* = @intCast(i + 7);
    var tok_b: [600]u32 = undefined;
    for (&tok_b, 0..) |*t, i| t.* = @intCast(i + 90_000);

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 600);

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
    hc.ssd_first = true;
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-samepass", 0, 128);
    defer hc.deinit();
    hc.disk.?.ssd_first = true;
    hc.disk.?.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    hc.disk.?.enableBackgroundWriter();
    hc.ssd_idle_mem = 64 * 1024 * 1024 * 1024;

    _ = try hc.commit(&cache, &tok_a, false);

    testDropPending(&hc); // the spill path: A only in RAM
    _ = try hc.commit(&cache, &tok_b, false);
    hc.disk.?.writer.?.injectFailure("c000002", .submit);
    hc.spillIdleEntries(s);
    hc.disk.?.drainWriter();
    try testing.expect(hc.disk.?.writeErrors() > 0);
    try testing.expect(!(try testEntryFor(&hc, &tok_a)).spill_durable);
    try testing.expectEqual(@as(usize, 2), hc.entryCount());
    try testing.expect(!hc.disk.?.holdsFullPrefix(cache.entries, cache.step, &tok_a, false, cache.config, &.{}));
}

test "SSD-first: a spill pass probes the volume only for a store, never for a copy already on disk" {
    // A spill pass probes the volume only for an entry it will write.
    const io = std.testing.io;
    const s = mlx.gpuStream();

    var tok_a: [600]u32 = undefined;
    for (&tok_a, 0..) |*t, i| t.* = @intCast(i + 7);
    var tok_b: [600]u32 = undefined;
    for (&tok_b, 0..) |*t, i| t.* = @intCast(i + 90_000);
    var tok_c: [600]u32 = undefined;
    for (&tok_c, 0..) |*t, i| t.* = @intCast(i + 180_000);
    var tok_d: [600]u32 = undefined;
    for (&tok_d, 0..) |*t, i| t.* = @intCast(i + 270_000);

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 600);

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
    hc.ssd_first = true;
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-probe", 0, 128);
    defer hc.deinit();
    hc.disk.?.ssd_first = true;
    const roomy: u64 = 1024 * 1024 * 1024 * 1024;
    hc.disk.?.armTestSpace(roomy, 2 * roomy);
    hc.disk.?.enableBackgroundWriter();
    hc.ssd_idle_mem = 64 * 1024 * 1024 * 1024;

    _ = try hc.commit(&cache, &tok_a, false);

    testDropPending(&hc); // the spill path: A only in RAM
    _ = try hc.commit(&cache, &tok_b, false);
    _ = try hc.commit(&cache, &tok_c, false);

    // The first pass stores A and B: each store is gated on a fresh probe.
    const p0 = kv_disk_cache.test_space_probes;
    hc.spillIdleEntries(s);
    try testing.expect(kv_disk_cache.test_space_probes > p0);
    hc.disk.?.drainWriter();

    // Both copies are whole now. Passes that find them on disk probe nothing and call them durable.
    const p1 = kv_disk_cache.test_space_probes;
    hc.spillIdleEntries(s);
    hc.spillIdleEntries(s);
    try testing.expectEqual(p1, kv_disk_cache.test_space_probes);
    try testing.expect((try testEntryFor(&hc, &tok_a)).spill_durable);
    try testing.expect((try testEntryFor(&hc, &tok_b)).spill_durable);

    // Below the store floor no NEW entry persists, but a copy already on disk is still a copy:
    // it stays restorable, so RAM may be shed against it.
    hc.disk.?.armTestSpace(0, 2 * roomy);
    _ = try hc.commit(&cache, &tok_d, false);
    hc.spillIdleEntries(s);
    try testing.expect((try testEntryFor(&hc, &tok_a)).spill_durable);
    try testing.expect(!(try testEntryFor(&hc, &tok_c)).spill_durable);

    // Room again: the new idle entry is a store, so its pass probes.
    hc.disk.?.armTestSpace(roomy, 2 * roomy);
    const p2 = kv_disk_cache.test_space_probes;
    hc.spillIdleEntries(s);
    try testing.expect(kv_disk_cache.test_space_probes > p2);
}

test "SSD-first: the durability check STATS the chunks — a truncated file is never durable" {
    // A byte can go missing with no write error at all; one stat per chunk catches it.
    const io = std.testing.io;
    const s = mlx.gpuStream();

    var tok_a: [600]u32 = undefined;
    for (&tok_a, 0..) |*t, i| t.* = @intCast(i + 7);
    var tok_b: [600]u32 = undefined;
    for (&tok_b, 0..) |*t, i| t.* = @intCast(i + 90_000);

    var cache = try KVCache.init(testing.allocator, 1);
    defer cache.deinit();
    try testFillCache(&cache, s, 1, 600);

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);

    var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
    hc.ssd_first = true;
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, buf[0..root_len], "fp-stat", 0, 128);
    defer hc.deinit();
    hc.disk.?.ssd_first = true;
    hc.disk.?.armTestSpace(1024 * 1024 * 1024 * 1024, 2048 * 1024 * 1024 * 1024);
    hc.disk.?.enableBackgroundWriter();
    hc.ssd_idle_mem = 64 * 1024 * 1024 * 1024;

    _ = try hc.commit(&cache, &tok_a, false);

    testDropPending(&hc); // the spill path: A only in RAM
    _ = try hc.commit(&cache, &tok_b, false);

    // Pass 1 stages A with the writer held; pass 2, after the files land, is the healthy control.
    hc.disk.?.writer.?.setPaused(true);
    defer hc.disk.?.writer.?.setPaused(false);
    hc.spillIdleEntries(s);
    try testing.expect(!(try testEntryFor(&hc, &tok_a)).spill_durable);
    hc.disk.?.writer.?.setPaused(false);
    hc.disk.?.drainWriter();
    hc.spillIdleEntries(s);
    try testing.expectEqual(@as(u64, 0), hc.disk.?.writeErrors());
    try testing.expect((try testEntryFor(&hc, &tok_a)).spill_durable);

    // One chunk loses its bytes behind the tier's back; every in-memory bar still passes.
    const id = hc.disk.?.entries.items[0].id;
    var sub: [64]u8 = undefined;
    const rel = try std.fmt.bufPrint(&sub, "fp-stat/e{d}/c000002.safetensors", .{id});
    try tmp.dir.writeFile(io, .{ .sub_path = rel, .data = "short" });

    hc.spillIdleEntries(s);
    try testing.expect(!(try testEntryFor(&hc, &tok_a)).spill_durable);
    try testing.expectEqual(@as(usize, 2), hc.entryCount());
}

/// A resident entry a live slot holds: eviction can never take it.
fn pcAppendCheckedOut(hc: *HotPrefixCache, tokens: []const u32, kv_bytes: u64, used: u64) !void {
    try hc.entries.append(testing.allocator, .{
        .tokens = try testing.allocator.dupe(u32, tokens),
        .has_tools = false,
        .snapshot = .{ .entries = try testing.allocator.alloc(transformer_mod.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = transformer_mod.KVQuantConfig.dense },
        .last_used = used,
        .quant_config = kv_quant.KVQuantConfig.dense,
        .kv_bytes = kv_bytes,
        .ssm_checkpoints = null,
        .ssm_bytes = 0,
        .checked_out_by = 1,
    });
    hc.current_kv_bytes += kv_bytes;
}

test "HotPrefixCache: a commit whose only eviction candidates are checked out still returns" {
    // Every budget loop in the commit path must stop when eviction can make no progress —
    // SSD-first with two slots reaches exactly that state on the inference thread.
    const s = mlx.gpuStream();
    const fresh = [_]u32{ 90, 91, 92, 93 };
    const held = [_]u32{ 1, 2 };
    const extend = [_]u32{ 1, 2, 3, 4 };
    const big: u64 = 1 << 30;

    // Count cap: the incoming entry has nowhere to go.
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 1, 0);
        defer hc.deinit();
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try testFillCache(&cache, s, 3, fresh.len);
        try pcAppendCheckedOut(&hc, &held, 0, 1);
        _ = try hc.commit(&cache, &fresh, false);
        try testing.expect(hc.entries.items[0].checked_out_by != null);
    }

    // Append byte budget: already over the cap, nothing reclaimable.
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 8, big);
        defer hc.deinit();
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try testFillCache(&cache, s, 3, fresh.len);
        try pcAppendCheckedOut(&hc, &held, big, 1);
        _ = try hc.commit(&cache, &fresh, false);
        try testing.expect(hc.entries.items[0].checked_out_by != null);
    }

    // Replace path: the target is evictable, the survivors are not.
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 8, big);
        defer hc.deinit();
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try testFillCache(&cache, s, 3, extend.len);
        try pcAppendCheckedOut(&hc, &fresh, big, 1);
        try pcAppendCheckedOut(&hc, &fresh, big, 2);
        var target = try KVCache.init(testing.allocator, 3);
        defer target.deinit();
        try testFillCache(&target, s, 3, held.len);
        _ = try hc.commit(&target, &held, false);
        _ = try hc.commit(&cache, &extend, false);
        try testing.expect(hc.entries.items.len >= 2);
    }
}

test "HotPrefixCache: eviction picks the LRU of the key holding the most entries" {
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    const key_a: u64 = 0xa;
    const key_b: u64 = 0xb;
    // C (conversation, key A, the global LRU) then D1..D3 (sweep docs, key B).
    const keys = [_]u64{ key_a, key_b, key_b, key_b };
    for (keys, 1..) |k, used| {
        try cache.entries.append(testing.allocator, .{
            .tokens = try testing.allocator.dupe(u32, &[_]u32{ 1, @intCast(used) }),
            .has_tools = false,
            .cache_key = k,
            .snapshot = .{ .entries = try testing.allocator.alloc(transformer_mod.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = transformer_mod.KVQuantConfig.dense },
            .last_used = used,
            .quant_config = kv_quant.KVQuantConfig.dense,
            .kv_bytes = 0,
            .ssm_checkpoints = null,
            .ssm_bytes = 0,
        });
    }
    // A fourth sweep doc arriving: the sweep evicts its own oldest, never C.
    try testing.expectEqual(@as(?usize, 1), cache.lruIndexExcluding(null, key_b, null));
    // No incoming key: the largest existing group (B) still pays.
    try testing.expectEqual(@as(?usize, 1), cache.lruIndexExcluding(null, null, null));
    // D1 protected / checked out: next LRU within B.
    try testing.expectEqual(@as(?usize, 2), cache.lruIndexExcluding(2, key_b, null));
    cache.entries.items[1].checked_out_by = 7;
    try testing.expectEqual(@as(?usize, 2), cache.lruIndexExcluding(null, key_b, null));
    cache.entries.items[1].checked_out_by = null;
    // Awaited entries make their key no larger.
    for (cache.entries.items, [_]u64{ key_a, key_a, key_a, key_b }, [_]u32{ 0, 1, 2, 0 }) |*e, k, place| {
        e.cache_key = k;
        e.awaited = place;
    }
    try testing.expectEqual(@as(?usize, 3), cache.lruIndexExcluding(null, key_b, null));
    cache.clearAwaited();
    // One workload = plain LRU: C goes first.
    for (cache.entries.items) |*e| e.cache_key = 0;
    try testing.expectEqual(@as(?usize, 0), cache.lruIndexExcluding(null, 0, null));
}

test "HotPrefixCache: entries that waiting prompts go on from leave last, the last in line first" {
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    const dense = kv_quant.KVQuantConfig.dense;
    const header = 5;
    var tokens: [4][400]u32 = undefined;
    for (&tokens, 0..) |*ids, c| for (ids, 0..) |*id, i| {
        id.* = if (i < header) @intCast(i) else @intCast(1000 * (c + 1) + i);
    };
    for (tokens[0..3], 1..) |*ids, used| {
        try cache.entries.append(testing.allocator, .{
            .tokens = try testing.allocator.dupe(u32, ids[0..300]),
            .has_tools = false,
            .cache_key = 0,
            .snapshot = .{ .entries = try testing.allocator.alloc(transformer_mod.KVCacheEntry, 0), .step = 300, .allocator = testing.allocator, .config = dense },
            .last_used = used,
            .touched_ms = crt.monotonicMs(),
            .quant_config = dense,
            .kv_bytes = 100,
            .ssm_checkpoints = null,
            .ssm_bytes = 0,
        });
    }
    cache.current_kv_bytes = 300;
    // A new conversation shares the chat header alone and holds nothing back.
    cache.awaitEntry(.{ .ids = &tokens[3] }, 1);
    try testing.expectEqual(@as(?usize, 0), cache.lruIndexExcluding(null, 0, null));
    cache.awaitEntry(.{ .ids = &tokens[0], .has_tools = true }, 1);
    try testing.expectEqual(@as(?usize, 0), cache.lruIndexExcluding(null, 0, null));
    cache.awaitEntry(.{ .ids = &tokens[0] }, 1);
    try testing.expectEqual(@as(?usize, 1), cache.lruIndexExcluding(null, 0, null));
    // Nor does its age send it away.
    cache.entries.items[0].touched_ms -= cache.stale_after_ms + 1000;
    try testing.expectEqual(@as(?usize, 1), cache.lruIndexExcluding(null, 0, null));
    // Two requests on one entry: the nearer place counts.
    cache.awaitEntry(.{ .ids = &tokens[2] }, 2);
    // A decode end takes neither, and nothing leaves for one that would not fit beside them.
    cache.max_kv_bytes = 300;
    try testing.expect(!cache.makeTailRoom(150, 0, null));
    try testing.expectEqual(@as(usize, 3), cache.entries.items.len);
    cache.awaitEntry(.{ .ids = &tokens[1] }, 3);
    cache.awaitEntry(.{ .ids = &tokens[0] }, 4);
    try testing.expectEqual(@as(?usize, 1), cache.lruIndexExcluding(null, 0, null));
    try testing.expectEqual(@as(?usize, 2), cache.lruIndexExcluding(2, 0, null));
    // An admission takes them all if it must.
    for ([_]u32{ 2, 1 }) |left| {
        try testing.expect(cache.evictForAdmission(null));
        try testing.expectEqual(left, cache.entries.items.len);
        try testing.expectEqual(@as(u64, 1), cache.entries.items[0].last_used);
    }
    try testing.expect(cache.evictForAdmission(null));
    try testing.expect(!cache.evictForAdmission(null));
}

test "HotPrefixCache: an idle single-entry key is evicted before the live workload's own entries" {
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    const live: u64 = 0xb;
    const idle_for = cache.stale_after_ms + 1000;
    const now = crt.monotonicMs();
    // Six finished sessions with one entry each (key 1..6), then a live key with two.
    const keys = [_]u64{ 1, 2, 3, 4, 5, 6, live, live };
    for (keys, 1..) |k, used| {
        try cache.entries.append(testing.allocator, .{
            .tokens = try testing.allocator.dupe(u32, &[_]u32{ 1, @intCast(used) }),
            .has_tools = false,
            .cache_key = k,
            .snapshot = .{ .entries = try testing.allocator.alloc(transformer_mod.KVCacheEntry, 0), .step = 0, .allocator = testing.allocator, .config = transformer_mod.KVQuantConfig.dense },
            .last_used = used,
            .touched_ms = if (k == live) now else now - idle_for,
            .quant_config = kv_quant.KVQuantConfig.dense,
            .kv_bytes = 0,
            .ssm_checkpoints = null,
            .ssm_bytes = 0,
        });
    }
    // The live key's commit evicts the oldest idle session, not its own LRU entry.
    try testing.expectEqual(@as(?usize, 0), cache.lruIndexExcluding(null, live, null));
    // Idle entries gone: the workload-fair rule applies unchanged.
    for (cache.entries.items[0..6]) |*e| e.touched_ms = now;
    try testing.expectEqual(@as(?usize, 6), cache.lruIndexExcluding(null, live, null));
}

test "a restore names its entry, and a commit that extends it in place keeps the id" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var tokens: [64]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    var longer: [80]u32 = undefined;
    for (&longer, 0..) |*t, i| t.* = @intCast(i + 7);
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer hc.deinit();
    try testCheckoutCache(&hc, s, &tokens, 64);
    const id = hc.entries.items[0].id;
    try testing.expect(id != 0);

    var slot = try KVCache.init(testing.allocator, 1);
    defer slot.deinit();
    var moe_off: usize = 0;
    const res = try hc.lookupAndRestoreForSlot(&slot, &moe_off, null, s, &longer, false, &.{}, null, null, 0);
    try testing.expectEqual(id, res.entry_id);

    try testFillCache(&slot, s, 1, longer.len);
    _ = try hc.commit(&slot, &longer, false);
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(id, hc.entries.items[0].id);
}

test "an image turn persists its full media-keyed prefix to the SSD tier" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tokens: [3072]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    const media = [_]MediaSpan{.{ .start = 2600, .key = 0xABCD }};
    // v9: the tier record is the WHOLE media-keyed prefix — KV rows past the first
    // item included — and the depth is decided when a request matches it. So each
    // arm states three numbers: `want_kv` rows on disk, `want_media` for a re-send
    // whose spans agree (the media rows come back), `want_text` for the same tokens
    // re-sent as a text turn (clamped at this entry's first item, the old floor).
    const Arm = struct {
        ssd_first: bool = false,
        mem: u64 = 0,
        cps: ?[]const usize = null,
        want_kv: u32,
        want_media: u32,
        want_text: u32,
    };
    const arms = [_]Arm{
        // Non-hybrid: an agreeing re-send reads every row; a restore that covers
        // the whole prompt still holds back its last row (one token must forward).
        .{ .ssd_first = true, .want_kv = 3072, .want_media = 3071, .want_text = 2600 },
        .{ .want_kv = 3072, .want_media = 3071, .want_text = 2600 },
        .{ .mem = 16 * 1024, .want_kv = 3072, .want_media = 3071, .want_text = 2600 }, // a RAM decline that spills
        // Hybrid: the record keeps the checkpoints above the item too, so an
        // agreeing re-send resumes at the media-suffix checkpoint (3000) instead of
        // the pre-item floor; a text re-send still stops below the item.
        .{ .cps = &.{ 1024, 2048, 3000 }, .want_kv = 3072, .want_media = 3000, .want_text = 2048 },
        .{ .ssd_first = true, .cps = &.{ 2048, 3000 }, .want_kv = 3072, .want_media = 3000, .want_text = 2048 },
        // A record whose only checkpoint sits ABOVE the item cannot serve a text
        // turn at all: honest miss, never a wrong restore.
        .{ .cps = &.{3000}, .want_kv = 3072, .want_media = 3000, .want_text = 0 },
    };
    for (arms) |arm| {
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const root = buf[0..try tmp.dir.realPath(io, &buf)];
        {
            var hc = HotPrefixCache.initWithMem(testing.allocator, 4, arm.mem);
            hc.ssd_first = arm.ssd_first;
            hc.hybrid = arm.cps != null;
            hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, root, "fp-media", 0, 1024);
            defer hc.deinit();
            var cache = try KVCache.init(testing.allocator, 3);
            defer cache.deinit();
            try testFillCache(&cache, s, 3, tokens.len);
            var src = pcBuildHybrid(s, 100.0, 500.0);
            defer pcFreeHybrid(&src);
            var cps: ?[]SSMCheckpoint = null;
            if (arm.cps) |positions| {
                cps = try testing.allocator.alloc(SSMCheckpoint, positions.len);
                for (positions, cps.?) |p, *cp| cp.* = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src, p, s);
            }
            _ = try hc.commitWithMediaState(&cache, &tokens, false, &media, 0, cps, null, null, tokens.len, null);
            hc.flushPendingDisk(s);
        }
        // A cold RAM tier (idle unload, restart) holds nothing of its own: the record
        // and reads it back whole when the spans agree; a text re-send stops below the item.
        const Lookup = struct { media: []const MediaSpan, want: u32 };
        const lookups = [_]Lookup{
            .{ .media = &media, .want = arm.want_media },
            .{ .media = &.{}, .want = arm.want_text },
        };
        for (lookups) |lk| {
            var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
            hc2.ssd_first = arm.ssd_first;
            hc2.hybrid = arm.cps != null;
            hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, root, "fp-media", 0, 1024);
            defer hc2.deinit();
            // Every arm leaves exactly one record: the full media-keyed prefix,
            // stamped with the spans it was keyed under.
            try testing.expectEqual(@as(usize, 1), hc2.disk.?.entryCount());
            try testing.expectEqual(arm.want_kv, hc2.disk.?.entries.items[0].kv_len);
            try testing.expectEqualSlices(MediaSpan, &media, hc2.disk.?.entries.items[0].media);
            var dst = try KVCache.init(testing.allocator, 3);
            defer dst.deinit();
            var ssm = pcEmptySsm();
            defer pcFreeHybrid(&ssm);
            var moe: usize = 0;
            const res = try hc2.lookupAndRestoreWithMedia(&dst, &moe, if (arm.cps != null) &ssm else null, s, &tokens, false, lk.media, null, null, null, false);
            try testing.expectEqual(@as(usize, lk.want), res.matched);
            if (arm.cps != null and lk.want > 0) try testing.expectEqual(@as(f32, 100.0), pcSsmVal(ssm[0].conv_state, 0, s));
        }
    }
}

// v9 end-to-end: a media turn persists its FULL media-keyed prefix (KV rows
// and the checkpoints above the items included); the per-request depth is a
// matching-time clamp at mediaSharedBound. Same spans → the media-suffix
// checkpoint; divergent pixels or a text-only re-send → the pre-item floor.
test "HotPrefixCache v9: a media turn persists media-keyed deep state; same spans restore past the first item" {
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &buf);
    const base = buf[0..root_len];

    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i + 7);
    // The item sits at 400; the entry keeps a checkpoint BELOW it (300) and one
    // above (512). An agreeing re-send resumes at 512, any divergence can only
    // resume at 300 — the sub-item checkpoint is the honest floor.
    const spans = [_]MediaSpan{.{ .start = 400, .key = 0xA0 }};

    // Session 1: hybrid media commit (floor checkpoint at 300, a media-suffix
    // checkpoint at 512) + the post-markFinished flush the scheduler makes.
    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.hybrid = true;
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-hyb-media", 0, 128);
        defer hc.deinit();

        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try testFillCache(&cache, s, 3, 600);

        var src300 = pcBuildHybrid(s, 100.0, 500.0);
        defer pcFreeHybrid(&src300);
        var src512 = pcBuildHybrid(s, 300.0, 700.0);
        defer pcFreeHybrid(&src512);
        const cps = try testing.allocator.alloc(SSMCheckpoint, 2);
        cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src300, 300, s);
        cps[1] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &src512, 512, s);
        _ = try hc.commitWithMediaState(&cache, &tokens, false, &spans, 0, cps, null, null, 600, null);
        try testing.expect(hc.disk_dirty);
        hc.flushPendingDisk(s);
        try testing.expect(!hc.disk_dirty);
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
        // The tier record is the FULL media-keyed prefix, not the old floor.
        try testing.expectEqual(@as(u32, 600), hc.disk.?.entries.items[0].kv_len);
        try testing.expectEqualSlices(MediaSpan, &spans, hc.disk.?.entries.items[0].media);
    }

    // Session 2 ("restart"): fresh RAM, same root.
    {
        var hc2 = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc2.hybrid = true;
        hc2.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-hyb-media", 0, 128);
        defer hc2.deinit();
        try testing.expectEqual(@as(usize, 0), hc2.entryCount());
        try testing.expectEqual(@as(usize, 1), hc2.disk.?.entryCount());

        // Same spans re-sent: the media-suffix checkpoint (512) restores —
        // the user-facing win: an unchanged image turn replays near the tail.
        var cache_d = try KVCache.init(testing.allocator, 3);
        defer cache_d.deinit();
        var ssm_d = pcEmptySsm();
        defer pcFreeHybrid(&ssm_d);
        var moe_d: usize = 0;
        const res_d = try hc2.lookupAndRestoreWithMedia(&cache_d, &moe_d, &ssm_d, s, &tokens, false, &spans, null, null, null, false);
        try testing.expectEqual(@as(usize, 512), res_d.matched);
        try testing.expectEqual(@as(usize, 512), cache_d.step);
        try testing.expectEqual(@as(usize, 512), moe_d);
        try testing.expectEqual(@as(f32, 300.0), pcSsmVal(ssm_d[0].conv_state, 0, s));
        try testing.expectEqual(@as(f32, 700.0), pcSsmVal(ssm_d[0].ssm_state, 0, s));

        // Same tokens, different pixels: only the pre-item checkpoint (300) —
        // a wrong-restore would show the 300/700 state here.
        var cache_x = try KVCache.init(testing.allocator, 3);
        defer cache_x.deinit();
        var ssm_x = pcEmptySsm();
        defer pcFreeHybrid(&ssm_x);
        var moe_x: usize = 0;
        const res_x = try hc2.lookupAndRestoreWithMedia(&cache_x, &moe_x, &ssm_x, s, &tokens, false, &.{.{ .start = 400, .key = 0xA1 }}, null, null, null, false);
        try testing.expectEqual(@as(usize, 300), res_x.matched);
        try testing.expectEqual(@as(f32, 100.0), pcSsmVal(ssm_x[0].conv_state, 0, s));
        try testing.expectEqual(@as(f32, 500.0), pcSsmVal(ssm_x[0].ssm_state, 0, s));

        // A text-only re-send of the same tokens: also the floor (300) — the
        // old tier-wide pre-media cap, now per-entry.
        var cache_t = try KVCache.init(testing.allocator, 3);
        defer cache_t.deinit();
        var ssm_t = pcEmptySsm();
        defer pcFreeHybrid(&ssm_t);
        var moe_t: usize = 0;
        const res_t = try hc2.lookupAndRestoreWithMedia(&cache_t, &moe_t, &ssm_t, s, &tokens, false, &.{}, null, null, null, false);
        try testing.expectEqual(@as(usize, 300), res_t.matched);
        try testing.expectEqual(@as(f32, 100.0), pcSsmVal(ssm_t[0].conv_state, 0, s));
    }
}

test "shouldUse: a pipeline cluster's rank 0 keeps no prefix cache" {
    var cfg: model_mod.ModelConfig = .{};
    try std.testing.expect(HotPrefixCache.shouldUse(&cfg, true));
    cfg.dist_span = .{ .start = 0, .end = 16, .total = 48 };
    try std.testing.expect(!HotPrefixCache.shouldUse(&cfg, true));
}

const ModuleFake = struct {
    enabled: bool = true,
    fail_restore: bool = false,
    latch_restore: bool = false,
    restores: usize = 0,
    frees: usize = 0,
    restored: ?*Snap = null,
    slot: u32 = 0,
    key_ids_len: usize = 0,
    fail_key_at: usize = 0,
    /// A text-only model's key: the same for every prefix of a conversation.
    text_key: ?u64 = null,
    exports: usize = 0,
    fail_export: bool = false,
    large_export: bool = false,
    loaded: bool = true,
    fail_slice: bool = false,
    cuts: [4]Snap = undefined,
    n_cuts: usize = 0,
    /// Where a restore from disk runs out of memory.
    starve: enum { none, import, begin } = .none,
    imported: Snap = undefined,

    const starved_msg = "[metal::malloc] Unable to allocate 8589934592 bytes.";

    const Snap = struct {
        owner: *ModuleFake,
        ids: []const u32,
        key: u64,
        bytes: u64 = 40,
        frees: usize = 0,
        capacity: u64 = 0,

        fn put(self: *Snap, cache: *HotPrefixCache, binding: ModuleBinding, media: []const MediaSpan) !ModuleCommitStatus {
            return self.putSession(cache, binding, media, 0);
        }

        fn putSession(self: *Snap, cache: *HotPrefixCache, binding: ModuleBinding, media: []const MediaSpan, session: u64) !ModuleCommitStatus {
            return self.putAs(cache, binding, media, session, false, kv_quant.KVQuantConfig.dense);
        }

        fn putAs(self: *Snap, cache: *HotPrefixCache, binding: ModuleBinding, media: []const MediaSpan, session: u64, has_tools: bool, quant: kv_quant.KVQuantConfig) !ModuleCommitStatus {
            return cache.commitModule(binding, self, self.ids, self.key, media, has_tools, quant, 0, session);
        }
    };
    const Rows = struct { start: usize, key: u64 };

    fn get(m: *anyopaque) *ModuleFake {
        return @ptrCast(@alignCast(m));
    }
    fn snapOf(snap: plugin_abi.Handle) *Snap {
        return @ptrCast(@alignCast(snap.?));
    }
    fn on(m: *anyopaque) callconv(.c) bool {
        return get(m).enabled;
    }
    fn describe(m: *anyopaque, snap: plugin_abi.Handle, out: *plugin_abi.AuxSnapshotInfo) callconv(.c) plugin_abi.Verdict {
        const s = snapOf(snap);
        std.debug.assert(s.owner == get(m) and s.frees == 0);
        out.* = .{ .n = s.ids.len, .ids = .of(s.ids), .prefix_key = s.key, .capacity = s.capacity };
        return .ok;
    }
    fn prefixKey(m: *anyopaque, ids: plugin_abi.Span(u32), rows: plugin_abi.Array, out: *u64) callconv(.c) plugin_abi.Verdict {
        const f = get(m);
        f.key_ids_len = ids.slice().len;
        if (f.fail_key_at == ids.len) {
            mlx.latchErrorForTest("module cache key failure");
            return plugin_abi.Verdict.refuse(.failed, "fake key failed");
        }
        var key: u64 = 0;
        if (f.text_key) |k| {
            key = k;
        } else for (ids.slice()) |id| {
            key += id;
        }
        if (rows.ctx) |ctx| {
            const r: *const Rows = @ptrCast(@alignCast(ctx));
            if (r.start < ids.len) key += r.key;
        }
        out.* = key;
        return .ok;
    }
    fn begin(m: *anyopaque, _: u32, _: plugin_abi.Span(u32), _: plugin_abi.Array, restored_rows: u64, _: bool) callconv(.c) plugin_abi.Verdict {
        if (get(m).starve != .begin or restored_rows == 0) return .ok;
        mlx.latchErrorForTest(starved_msg);
        return plugin_abi.Verdict.refuse(.failed, "fake prompt setup failed");
    }
    fn importPlan(_: *anyopaque, _: plugin_abi.Str, out_peak: *u64) callconv(.c) plugin_abi.Verdict {
        out_peak.* = 0;
        return .ok;
    }
    fn importArrays(m: *anyopaque, ids: plugin_abi.Span(u32), _: plugin_abi.Str, _: plugin_abi.Span(plugin_abi.AuxTensor), out: *plugin_abi.Handle) callconv(.c) plugin_abi.Verdict {
        const f = get(m);
        out.* = null;
        if (f.starve == .import) {
            mlx.latchErrorForTest(starved_msg);
            return plugin_abi.Verdict.refuse(.failed, "fake import failed");
        }
        var key: u64 = 0;
        for (ids.slice()) |id| key += id;
        f.imported = .{ .owner = f, .ids = ids.slice(), .key = key };
        out.* = &f.imported;
        return .ok;
    }
    fn noSnapshot(_: *anyopaque, _: u32, out: *plugin_abi.Handle) callconv(.c) plugin_abi.Verdict {
        out.* = null;
        return .ok;
    }
    fn restore(m: *anyopaque, slot: u32, snap: plugin_abi.Handle, n: u64) callconv(.c) plugin_abi.Verdict {
        const f = get(m);
        const s = snapOf(snap);
        std.debug.assert(s.owner == f and s.frees == 0 and n == s.ids.len);
        f.restores += 1;
        f.slot = slot;
        if (f.latch_restore) mlx.latchErrorForTest("module cache restore failure");
        if (f.fail_restore) return plugin_abi.Verdict.refuse(.failed, "fake restore failed");
        f.restored = s;
        return .ok;
    }
    fn bytes(m: *anyopaque, snap: plugin_abi.Handle) callconv(.c) u64 {
        const s = snapOf(snap);
        std.debug.assert(s.owner == get(m) and s.frees == 0);
        return s.bytes;
    }
    /// Cuts at even lengths, as a plugin whose state closes every two tokens would.
    fn slice(m: *anyopaque, snap: plugin_abi.Handle, len: u64, out: *plugin_abi.Handle) callconv(.c) plugin_abi.Verdict {
        const f = get(m);
        const s = snapOf(snap);
        out.* = null;
        const n: usize = @intCast(len - len % 2);
        if (f.fail_slice or n == 0 or n > s.ids.len) return plugin_abi.Verdict.refuse(.unsupported, "fake holds no such prefix");
        f.cuts[f.n_cuts] = .{ .owner = f, .ids = s.ids[0..n], .key = s.key };
        out.* = &f.cuts[f.n_cuts];
        f.n_cuts += 1;
        return .ok;
    }
    fn free(m: *anyopaque, snap: plugin_abi.Handle) callconv(.c) void {
        const s = snapOf(snap);
        std.debug.assert(get(m).loaded and s.owner == get(m) and s.frees == 0);
        s.frees += 1;
        get(m).frees += 1;
    }
    fn exportArrays(m: *anyopaque, snap: plugin_abi.Handle, out: *plugin_abi.AuxExport) callconv(.c) plugin_abi.Verdict {
        const f = get(m);
        std.debug.assert(f.loaded and snapOf(snap).frees == 0);
        f.exports += 1;
        if (f.fail_export) {
            mlx.latchErrorForTest("module export failure");
            return plugin_abi.Verdict.refuse(.failed, "fake export failed");
        }
        if (out.tensor_cap < 2 or out.names_cap < 8 or out.header_cap < 13)
            return plugin_abi.Verdict.refuse(.unsupported, "fake export storage short");
        @memcpy(out.names.?[0..8], "ringhist");
        @memcpy(out.header.?[0..13], "test-codec-v1");
        const cpu = mlx.weightLoadStream();
        defer _ = mlx.mlx_stream_free(cpu);
        const scalar = mlx.mlx_array_new_float(1.25);
        defer _ = mlx.mlx_array_free(scalar);
        for (0..2) |i| {
            var arr = mlx.mlx_array_new();
            const shape = [_]c_int{if (i == 0 and f.large_export) 4 * 1024 * 1024 + 1 else 4};
            _ = mlx.mlx_full(&arr, &shape, 1, scalar, .float32, cpu);
            out.tensors.?[i] = .{ .name = .of(out.names.?[i * 4 ..][0..4]), .array = .{ .ctx = arr.ctx } };
            out.tensor_len += 1;
        }
        out.names_len = 8;
        out.header_len = 13;
        return .ok;
    }
    const hooks: plugin_abi.AuxHooks = .{
        .reserve = undefined,
        .commit = undefined,
        .snapshot = &noSnapshot,
        .restore_at = &restore,
        .slice = &slice,
        .handoff = undefined,
        .free = &free,
        .bytes = &bytes,
        .enabled = &on,
        .describe = &describe,
        .prefix_key = &prefixKey,
        .begin_prompt = &begin,
        .import_plan = &importPlan,
        .export_arrays = &exportArrays,
        .import_arrays = &importArrays,
    };
    const cache_hooks: plugin_abi.CacheHooks = .{ .aux = &hooks };
    const weights: plugin_abi.WeightHooks = .{};
    const table: plugin_abi.ModelTable = .{
        .name = .of("module_cache_fixture"),
        .claims = undefined,
        .parse = undefined,
        .free_parsed = undefined,
        .bill = undefined,
        .load = undefined,
        .unload = undefined,
        .forward = undefined,
        .cache = &cache_hooks,
        .weights = &weights,
    };

    fn bind(self: *ModuleFake, bound: *plugin_driver.Bound, xfm: *transformer_mod.Transformer) ModuleBinding {
        bound.* = .{ .table = &table, .model = self };
        xfm.plugin = bound;
        return ModuleBinding.init(xfm).?;
    }
};

test "HotPrefixCache module: longest exact checkpoint wins and KV lookup cannot select it" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 4);
    defer cache.deinit();
    try testing.expect(cache.findModuleMatch(binding, &.{ 1, 2, 3 }, false, &.{}, null, kv_quant.KVQuantConfig.dense) == null);
    try testing.expectEqual(@as(usize, 0), cache.restoreModule(binding, 42, 0));
    var long: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    var short: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
    try testing.expectEqual(@as(usize, 4), (try long.put(&cache, binding, &.{})).ok.n);
    _ = try short.put(&cache, binding, &.{});
    const hit = cache.findModuleMatch(binding, &.{ 1, 2, 3, 4, 5 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
    try testing.expectEqual(@as(usize, 4), hit.n);
    try testing.expectEqual(@as(usize, 4), fake.key_ids_len);
    try testing.expect(cache.findBestMatch(&.{ 1, 2, 3, 4, 5 }, false, &.{}, kv_quant.KVQuantConfig.dense) == null);
    try testing.expectEqual(@as(u64, 80), cache.current_kv_bytes);
    try testing.expectEqual(@as(usize, 4), cache.restoreModule(binding, hit.entry_id, 17));
    try testing.expectEqual(@as(?*ModuleFake.Snap, &long), fake.restored);
    try testing.expectEqual(@as(u32, 17), fake.slot);
}

test "HotPrefixCache module: peekModuleTokens reads a whole restore's length and changes nothing" {
    const dense = kv_quant.KVQuantConfig.dense;
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 4);
    defer cache.deinit();
    var entry: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    _ = try entry.put(&cache, binding, &.{});
    const used = cache.entries.items[0].last_used;
    try testing.expectEqual(@as(usize, 4), cache.peekModuleTokens(binding, &.{ 1, 2, 3, 4, 5 }, false, dense));
    try testing.expectEqual(@as(usize, 0), cache.peekMatchedTokens(&.{ 1, 2, 3, 4, 5 }, false, dense, false));
    try testing.expectEqual(@as(usize, 0), cache.peekModuleTokens(binding, &.{ 1, 2, 3, 4 }, false, dense)); // nothing left to forward
    try testing.expectEqual(@as(usize, 0), cache.peekModuleTokens(binding, &.{ 1, 2, 3, 9, 9 }, false, dense)); // only a cut serves it
    var keyed = binding;
    keyed.variant = 7;
    try testing.expectEqual(@as(usize, 0), cache.peekModuleTokens(keyed, &.{ 1, 2, 3, 4, 5 }, false, dense));
    try testing.expect(fake.restored == null and fake.n_cuts == 0 and cache.entries.items[0].last_used == used);
}

test "HotPrefixCache: an entry ages while new chats share only the template's first tokens with it" {
    const s = mlx.gpuStream();
    var hc = HotPrefixCache.init(testing.allocator, 2);
    defer hc.deinit();
    var chats: [4][320]u32 = undefined;
    for (&chats, 0..) |*ids, c| {
        for (ids, 0..) |*t, i| t.* = @intCast(if (i < 5) i else 1000 * (c + 1) + i);
        var restored = try KVCache.init(testing.allocator, 1);
        defer restored.deinit();
        var off: usize = 0;
        const hit = try hc.lookupAndRestore(&restored, &off, null, s, ids, false, &.{}, null, null);
        try testing.expectEqual(@as(usize, if (c == 0) 0 else 5), hit.matched);
        var kv = try KVCache.init(testing.allocator, 1);
        defer kv.deinit();
        try testFillCache(&kv, s, 1, ids.len);
        _ = try hc.commit(&kv, ids, false);
    }
    for (hc.entries.items) |*e| try testing.expect(e.tokens[5] == chats[2][5] or e.tokens[5] == chats[3][5]);
    // A turn that goes on from most of an entry renews it.
    const used = hc.entries.items[0].last_used;
    var next: [330]u32 = @splat(7);
    @memcpy(next[0..320], hc.entries.items[0].tokens);
    var kv = try KVCache.init(testing.allocator, 1);
    defer kv.deinit();
    var off: usize = 0;
    _ = try hc.lookupAndRestore(&kv, &off, null, s, &next, false, &.{}, null, null);
    try testing.expect(hc.entries.items[0].last_used > used);
}

test "HotPrefixCache: a restore of part of an entry leaves its age, and what the SSD is owed still counts it" {
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path: [512]u8 = undefined;
    const base = path[0..try tmp.dir.realPath(testing.io, &path)];
    var hc = HotPrefixCache.init(testing.allocator, 3);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, testing.io, base, "part-read", 0, 128);
    defer hc.deinit();
    var source = try KVCache.init(testing.allocator, 1);
    defer source.deinit();
    try testFillCache(&source, s, 1, 800);
    var long: [800]u32 = undefined;
    for (&long, 0..) |*t, i| t.* = @intCast(i + 7);
    // Shares all but its last chunk with the long one, so it is owed only while it is the newer of the two.
    var owed: [512]u32 = @splat(3);
    @memcpy(owed[0..400], long[0..400]);
    _ = try hc.commit(&source, &long, false);
    while (hc.disk_dirty) hc.flushPendingDisk(s);
    hc.native_quiet_ms = 60_000;
    _ = try hc.commit(&source, &owed, false);
    for (hc.entries.items) |*e| e.touched_ms -= 60_001;
    try testing.expect(hc.owedEntryIndex(false, true) != null);

    var restored = try KVCache.init(testing.allocator, 1);
    defer restored.deinit();
    var off: usize = 0;
    // 299 of 512 tokens: the quiet period starts again.
    for (hc.entries.items) |*e| if (e.tokens.len == 512) {
        const used = e.last_used;
        hc.noteRestore(e, 299);
        try testing.expectEqual(used, e.last_used);
    };
    try testing.expect(hc.owedEntryIndex(false, true) == null);
    // 499 of 800: the long one is the newer record again.
    try testing.expectEqual(@as(usize, 499), (try hc.lookupAndRestore(&restored, &off, null, s, long[0..500], false, &.{}, null, null)).matched);
    try testing.expect((try testEntryFor(&hc, &long)).last_used < (try testEntryFor(&hc, &owed)).last_used);
    var now: i64 = 0;
    try testing.expectEqual(@as(u32, 0), shutdownPersist(&.{.{ .hc = &hc, .s = s }}, TestStepClock{ .now = &now, .step = 0 }, 1_000_000).written);
}

test "HotPrefixCache module: a cut renews its entry's age only when it takes most of it" {
    var fake: ModuleFake = .{ .text_key = 7 };
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 4);
    defer cache.deinit();
    var ids: [1000]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i);
    var snap: ModuleFake.Snap = .{ .owner = &fake, .ids = &ids, .key = 7 };
    _ = try snap.put(&cache, binding, &.{});
    const e = &cache.entries.items[0];
    for ([_]usize{ 600, 900 }) |cut| {
        const used = e.last_used;
        try testing.expectEqual(cut, cache.restoreModuleCut(binding, e.id, 1, cut));
        try testing.expectEqual(cut == 900, e.last_used > used);
        try testing.expectEqual(e.last_used, cache.last_restored_used.?);
    }
}

test "HotPrefixCache module: an entry that outruns the prompt or leaves it is restored at what the plugin cuts it to" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 4);
    defer cache.deinit();
    const dense = kv_quant.KVQuantConfig.dense;
    var ids: [2000]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(i % 251 + 1);
    const keyOf = struct {
        fn f(xs: []const u32) u64 {
            var k: u64 = 0;
            for (xs) |x| k += x;
            return k;
        }
    }.f;
    var long: ModuleFake.Snap = .{ .owner = &fake, .ids = &ids, .key = keyOf(&ids) };
    _ = try long.put(&cache, binding, &.{});

    // The prompt leaves the entry after 1501 tokens; the fake cuts at even lengths.
    var prompt: [1600]u32 = @splat(300);
    @memcpy(prompt[0..1501], ids[0..1501]);
    const hit = cache.findModuleMatch(binding, &prompt, false, &.{}, null, dense).?;
    try testing.expectEqual(@as(usize, 1501), hit.cut);
    try testing.expect(cache.findWholeModuleMatch(binding, &prompt, false, &.{}, null, dense) == null);
    try testing.expectEqual(@as(usize, 1500), cache.restoreModuleCut(binding, hit.entry_id, 7, hit.cut));
    try testing.expectEqual(@as(usize, 1500), fake.restored.?.ids.len);
    try testing.expectEqual(@as(u32, 7), fake.slot);
    // The cut is the plugin's to free once restored; the entry stays as it was.
    try testing.expectEqual(@as(usize, 1), fake.frees);
    try testing.expectEqual(@as(usize, 0), long.frees);
    try testing.expectEqual(@as(u64, 40), cache.current_kv_bytes);

    // A prompt the entry outruns keeps a token to forward.
    try testing.expectEqual(@as(usize, 1799), cache.findModuleMatch(binding, ids[0..1800], false, &.{}, null, dense).?.cut);
    // An image inside the shared tokens: the plugin's key covers rows a cut cannot re-derive.
    const media = [_]MediaSpan{.{ .start = 3, .key = 8 }};
    try testing.expect(cache.findModuleMatch(binding, &prompt, false, &media, null, dense) == null);

    // A whole entry within a replay's cost of the cut wins; further below, the cut does.
    var mid: ModuleFake.Snap = .{ .owner = &fake, .ids = ids[0..1200], .key = keyOf(ids[0..1200]) };
    _ = try mid.put(&cache, binding, &.{});
    const whole = cache.findModuleMatch(binding, &prompt, false, &.{}, null, dense).?;
    try testing.expectEqual(@as(usize, 0), whole.cut);
    try testing.expectEqual(@as(usize, 1200), whole.n);
    var far: [1950]u32 = @splat(300);
    @memcpy(far[0..1900], ids[0..1900]);
    const cut = cache.findModuleMatch(binding, &far, false, &.{}, null, dense).?;
    try testing.expectEqual(@as(usize, 1900), cut.cut);

    // The plugin holds no such prefix: nothing is restored, no entry is lost, and the whole one still matches.
    fake.fail_slice = true;
    try testing.expectEqual(@as(usize, 0), cache.restoreModuleCut(binding, cut.entry_id, 7, cut.cut));
    try testing.expectEqual(@as(usize, 2), cache.entries.items.len);
    try testing.expectEqual(@as(usize, 1200), cache.findWholeModuleMatch(binding, &far, false, &.{}, null, dense).?.n);
    // So a waiting request holds both.
    cache.markWaiting(.{ .ids = &far, .binding = binding });
    for (cache.entries.items) |*e| try testing.expect(e.hold == .stays);
}

test "HotPrefixCache module: a keyed request is never restored through a cut, a plain one with the same shape still is" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const plain = fake.bind(&bound, &xfm);
    var keyed = plain;
    keyed.variant = 5;
    const dense = kv_quant.KVQuantConfig.dense;
    var ids: [2000]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(i % 251 + 1);
    const keyOf = struct {
        fn f(xs: []const u32) u64 {
            var k: u64 = 0;
            for (xs) |x| k += x;
            return k;
        }
    }.f;
    var prompt: [1600]u32 = @splat(300);
    @memcpy(prompt[0..1501], ids[0..1501]);
    // An imported entry holds no direction arrays, so a cut would replay its window plain under a keyed request.
    for ([_]ModuleBinding{ plain, keyed }) |binding| {
        var cache = HotPrefixCache.init(testing.allocator, 4);
        defer cache.deinit();
        var long: ModuleFake.Snap = .{ .owner = &fake, .ids = &ids, .key = keyOf(&ids) };
        _ = try long.put(&cache, binding, &.{});
        const hit = cache.findModuleMatch(binding, &prompt, false, &.{}, null, dense);
        if (binding.variant == 0) {
            try testing.expectEqual(@as(usize, 1501), hit.?.cut);
            continue;
        }
        try testing.expect(hit == null);
        // A whole entry still serves it.
        var mid: ModuleFake.Snap = .{ .owner = &fake, .ids = ids[0..1200], .key = keyOf(ids[0..1200]) };
        _ = try mid.put(&cache, binding, &.{});
        const whole = cache.findModuleMatch(binding, &prompt, false, &.{}, null, dense).?;
        try testing.expectEqual(@as(usize, 0), whole.cut);
        try testing.expectEqual(@as(usize, 1200), whole.n);
    }
}

test "HotPrefixCache module: a decode-end entry lasts until its conversation commits past its prompt" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    const dense = kv_quant.KVQuantConfig.dense;
    // A request with prompt 1 2 3 4 generated 5 6: its boundary (one short of the prompt) and its decode end.
    var boundary: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3 }, .key = 6 };
    var tail: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 6 }, .key = 21 };
    _ = try boundary.put(&cache, binding, &.{});
    _ = try cache.commitModuleTail(binding, &tail, tail.ids, tail.key, &.{}, false, dense, 0, 0, 4, 0);
    try testing.expectEqual(@as(usize, 2), cache.entries.items.len);
    try testing.expectEqual(@as(usize, 6), cache.findModuleMatch(binding, &.{ 1, 2, 3, 4, 5, 6, 7 }, false, &.{}, null, dense).?.n);
    // The same prompt again (a regenerate): its boundary leaves the old tail alone, its own tail replaces it.
    var again: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3 }, .key = 6 };
    _ = try again.put(&cache, binding, &.{});
    try testing.expectEqual(@as(usize, 0), tail.frees);
    var other: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 9 }, .key = 19 };
    _ = try cache.commitModuleTail(binding, &other, other.ids, other.key, &.{}, false, dense, 0, 0, 4, 0);
    try testing.expectEqual(@as(usize, 1), tail.frees);
    // The next turn's boundary reaches past the prompt: the tail it rendered differently is dropped.
    var next: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 8, 8 }, .key = 26 };
    _ = try next.put(&cache, binding, &.{});
    try testing.expectEqual(@as(usize, 1), other.frees);
    try testing.expectEqual(@as(usize, 0), next.frees);
}

test "HotPrefixCache module: a decode-end entry and a prompt boundary leave a full cache by age, and a tail before its own prompt" {
    const saved = arc_override;
    arc_override = false;
    defer arc_override = saved;
    const dense = kv_quant.KVQuantConfig.dense;
    for ([_]bool{ true, false }) |by_count| {
        var fake: ModuleFake = .{};
        var bound: plugin_driver.Bound = undefined;
        var xfm: transformer_mod.Transformer = undefined;
        const binding = fake.bind(&bound, &xfm);
        // Room for four entries of 40 bytes.
        var cache = HotPrefixCache.initWithMem(testing.allocator, if (by_count) 4 else 64, if (by_count) 0 else 160);
        defer cache.deinit();
        var prompts: [4]ModuleFake.Snap = undefined;
        var tails: [4]ModuleFake.Snap = undefined;
        // The last prompt extends the first one's boundary by the token that one ends in.
        const p = [_][]const u32{ &.{ 1, 2 }, &.{ 5, 6 }, &.{ 8, 9 }, &.{ 1, 2, 3 } };
        const d = [_][]const u32{ &.{ 1, 2, 3, 4 }, &.{ 5, 6, 7, 8 }, &.{ 8, 9, 10, 11 }, &.{ 1, 2, 3, 4, 5 } };
        for (&prompts, &tails, p, d) |*a, *b, x, y| {
            a.* = .{ .owner = &fake, .ids = x, .key = 0 };
            b.* = .{ .owner = &fake, .ids = y, .key = 0 };
            for (x) |id| a.key += id;
            for (y) |id| b.key += id;
        }
        const Steps = struct {
            fn tail(c: *HotPrefixCache, b: ModuleBinding, s: *ModuleFake.Snap, from: usize) !ModuleCommitStatus {
                return c.commitModuleTail(b, s, s.ids, s.key, &.{}, false, kv_quant.KVQuantConfig.dense, 0, 0, from, 0);
            }
            fn gone(ps: []const ModuleFake.Snap, ds: []const ModuleFake.Snap) [8]usize {
                var out: [8]usize = undefined;
                for (ps, ds, 0..) |a, b, i| out[2 * i ..][0..2].* = .{ a.frees, b.frees };
                return out;
            }
        };
        _ = try prompts[0].put(&cache, binding, &.{});
        try testing.expect(try Steps.tail(&cache, binding, &tails[0], 3) != .declined);
        _ = try prompts[1].put(&cache, binding, &.{});
        _ = try prompts[2].put(&cache, binding, &.{});
        // The first request's answer goes, then its prompt: each the entry used longest ago.
        try testing.expect(try Steps.tail(&cache, binding, &tails[1], 3) != .declined);
        try testing.expectEqual([8]usize{ 0, 1, 0, 0, 0, 0, 0, 0 }, Steps.gone(&prompts, &tails));
        try testing.expect(try Steps.tail(&cache, binding, &tails[2], 3) != .declined);
        try testing.expectEqual([8]usize{ 1, 1, 0, 0, 0, 0, 0, 0 }, Steps.gone(&prompts, &tails));
        // An answer that took so long that its own prompt is the oldest entry, beside a longer prompt that extends it.
        while (cache.entries.items.len > 0) cache.evictAt(0, "test");
        var own: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
        var others: [2]ModuleFake.Snap = .{ .{ .owner = &fake, .ids = &.{ 30, 31 }, .key = 61 }, .{ .owner = &fake, .ids = &.{ 40, 41 }, .key = 81 } };
        var late: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
        _ = try own.put(&cache, binding, &.{});
        _ = try prompts[3].put(&cache, binding, &.{});
        for (&others) |*o| _ = try o.put(&cache, binding, &.{});
        try testing.expect(try Steps.tail(&cache, binding, &late, 3) != .declined);
        try testing.expectEqual([5]usize{ 0, 1, 0, 0, 0 }, [5]usize{ own.frees, prompts[3].frees, others[0].frees, others[1].frees, late.frees });
        // Where only its own prompt could make room, a tail is declined and nothing leaves.
        while (cache.entries.items.len > 0) cache.evictAt(0, "test");
        if (by_count) cache.max_entries = 1 else cache.max_kv_bytes = 40;
        var alone: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 20, 21 }, .key = 41 };
        var last: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 20, 21, 22, 23 }, .key = 86 };
        _ = try alone.put(&cache, binding, &.{});
        try testing.expectEqual(ModuleCommitStatus.declined, try Steps.tail(&cache, binding, &last, 3));
        try testing.expectEqual([2]usize{ 0, 1 }, [2]usize{ alone.frees, last.frees });
    }
    // ARC takes the one reused entry first, but not from the tail that goes on from it.
    arc_override = true;
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.initWithMem(testing.allocator, 2, 1 << 20);
    defer cache.deinit();
    var once: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
    var own: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 5, 6 }, .key = 11 };
    var tail: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 5, 6, 7, 8 }, .key = 26 };
    _ = try once.put(&cache, binding, &.{});
    _ = try own.put(&cache, binding, &.{});
    const hit = cache.findModuleMatch(binding, &.{ 5, 6, 7 }, false, &.{}, null, dense).?;
    try testing.expectEqual(@as(usize, 2), cache.restoreModule(binding, hit.entry_id, 0));
    try testing.expect(try cache.commitModuleTail(binding, &tail, tail.ids, tail.key, &.{}, false, dense, 0, 0, 3, 0) != .declined);
    try testing.expectEqual([2]usize{ 1, 0 }, [2]usize{ once.frees, own.frees });
}

test "HotPrefixCache module: a decode-end entry leaves before its own prompt, under ARC and where another session extends that prompt" {
    const saved = arc_override;
    defer arc_override = saved;
    const dense = kv_quant.KVQuantConfig.dense;
    for ([_]bool{ true, false }) |arc| {
        arc_override = arc;
        var fake: ModuleFake = .{};
        var bound: plugin_driver.Bound = undefined;
        var xfm: transformer_mod.Transformer = undefined;
        const binding = fake.bind(&bound, &xfm);
        var cache = HotPrefixCache.init(testing.allocator, if (arc) 4 else 3);
        defer cache.deinit();
        var prompt = ModuleDiskTest.snap(&fake, &.{ 1, 2 });
        var tail = ModuleDiskTest.snap(&fake, &.{ 1, 2, 3, 4 });
        const seq = (try prompt.putSession(&cache, binding, &.{}, 1)).ok.seq;
        _ = try cache.commitModuleTail(binding, &tail, tail.ids, tail.key, &.{}, false, dense, 0, 1, 3, seq);
        var others = [_]ModuleFake.Snap{ ModuleDiskTest.snap(&fake, &.{ 20, 21 }), ModuleDiskTest.snap(&fake, &.{ 30, 31 }), ModuleDiskTest.snap(&fake, &.{ 40, 41 }) };
        var longer = ModuleDiskTest.snap(&fake, &.{ 1, 2, 3, 9, 10 });
        var last = ModuleDiskTest.snap(&fake, &.{ 1, 2, 3, 9, 10, 11, 12 });
        if (arc) {
            for (&others) |*o| _ = try o.put(&cache, binding, &.{});
        } else {
            const theirs = (try longer.putSession(&cache, binding, &.{}, 2)).ok.seq;
            try testing.expect(try cache.commitModuleTail(binding, &last, last.ids, last.key, &.{}, false, dense, 0, 2, 6, theirs) != .declined);
        }
        try testing.expectEqual([2]usize{ 0, 1 }, [2]usize{ prompt.frees, tail.frees });
        try testing.expectEqual(@as(usize, 0), others[0].frees + others[1].frees + others[2].frees + longer.frees + last.frees);
    }
}

test "HotPrefixCache module: a decode-end entry with no room beside its prompt and an owed SSD write evicts nothing" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = try ModuleDiskTest.init(&tmp, 8);
    defer cache.deinit();
    const ids = ModuleDiskTest.ids(7);
    var short = ModuleDiskTest.snap(&fake, &.{ 70, 71 });
    var owed = ModuleDiskTest.snap(&fake, ids[0..512]);
    var own = ModuleDiskTest.snap(&fake, &.{ 1, 2 });
    for ([_]*ModuleFake.Snap{ &short, &owed, &own }) |e| _ = try e.put(&cache, binding, &.{});
    cache.max_kv_bytes = 120;
    for ([_]u64{ 41, 40 }) |bytes| {
        var tail = ModuleDiskTest.snap(&fake, &.{ 1, 2, 3, 4 });
        tail.bytes = bytes;
        const st = try cache.commitModuleTail(binding, &tail, tail.ids, tail.key, &.{}, false, kv_quant.KVQuantConfig.dense, 0, 0, 3, 0);
        const fits = bytes == 40;
        try testing.expectEqual(fits, st != .declined);
        try testing.expectEqual([3]usize{ @intFromBool(fits), 0, 0 }, [3]usize{ short.frees, owed.frees, own.frees });
        if (fits) cache.evictAt(cache.entries.items.len - 1, "test");
    }
}

test "HotPrefixCache module: a prompt whose request still answers is not taken over and stays in a full cache" {
    const saved = arc_override;
    arc_override = false;
    defer arc_override = saved;
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 2);
    defer cache.deinit();
    var snap: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10, .capacity = 8 };
    var others: [4]ModuleFake.Snap = undefined;
    for (&others, [_][]const u32{ &.{ 20, 21 }, &.{ 30, 31 }, &.{ 40, 41 }, &.{ 50, 51 } }) |*o, ids| o.* = .{ .owner = &fake, .ids = ids, .key = ids[0] + ids[1], .capacity = 8 };
    const b: ModuleBoundary = .{ .entry_id = (try snap.put(&cache, binding, &.{})).ok.entry_id };
    for ([_]bool{ false, true }) |answering| {
        cache.holdModuleBoundary(b, answering);
        try testing.expectEqual(@as(usize, 4), cache.restoreModule(binding, b.entry_id, 0));
        try testing.expectEqual(answering, cache.restoredModuleCapacity(binding, 4) == null);
    }
    _ = try others[0].put(&cache, binding, &.{});
    _ = try others[1].put(&cache, binding, &.{});
    try testing.expectEqual([2]usize{ 0, 1 }, [2]usize{ snap.frees, others[0].frees });
    // The end of the answer leaves it the newest entry, then it ages like any other.
    cache.holdModuleBoundary(b, false);
    _ = try others[2].put(&cache, binding, &.{});
    try testing.expectEqual([2]usize{ 0, 1 }, [2]usize{ snap.frees, others[1].frees });
    _ = try others[3].put(&cache, binding, &.{});
    try testing.expectEqual([2]usize{ 1, 0 }, [2]usize{ snap.frees, others[2].frees });
    // Nor is the start of several prompts taken over by the one that restores it.
    const id = cache.entries.items[cache.entries.items.len - 1].id;
    try testing.expectEqual(@as(usize, 2), cache.restoreModule(binding, id, 0));
    try testing.expect(cache.restoredModuleCapacity(binding, 2) != null);
    cache.holdSharedStart(id);
    try testing.expect(cache.restoredModuleCapacity(binding, 2) == null);
    // Nor after a prompt of another workload that ends there saved it again.
    var again: ModuleFake.Snap = .{ .owner = &fake, .ids = others[3].ids, .key = others[3].key, .capacity = 8 };
    const b2 = (try cache.commitModule(binding, &again, again.ids, again.key, &.{}, false, kv_quant.KVQuantConfig.dense, 7, 0)).ok;
    try testing.expectEqual(@as(usize, 2), cache.restoreModule(binding, b2.entry_id, 0));
    try testing.expect(cache.restoredModuleCapacity(binding, 2) == null);
}

test "HotPrefixCache module: a decode-end entry evicts another entry before a prompt that still answers" {
    const saved = arc_override;
    arc_override = false;
    defer arc_override = saved;
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 3);
    defer cache.deinit();
    var held: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
    var idle: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 20, 21 }, .key = 41 };
    var own: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 30, 31 }, .key = 61 };
    var tail: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 30, 31, 32, 33 }, .key = 126 };
    const b: ModuleBoundary = .{ .entry_id = (try held.put(&cache, binding, &.{})).ok.entry_id };
    cache.holdModuleBoundary(b, true);
    _ = try idle.put(&cache, binding, &.{});
    _ = try own.put(&cache, binding, &.{});
    try testing.expect(try cache.commitModuleTail(binding, &tail, tail.ids, tail.key, &.{}, false, kv_quant.KVQuantConfig.dense, 0, 0, 3, 0) != .declined);
    try testing.expectEqual([2]usize{ 0, 1 }, [2]usize{ held.frees, idle.frees });
}

test "HotPrefixCache module: a restore taken over for admission leaves the cache and is billed once" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 4);
    defer cache.deinit();
    var snap: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10, .capacity = 8 };
    var other: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 7, 8 }, .key = 15, .capacity = 8 };
    _ = try snap.put(&cache, binding, &.{});
    _ = try other.put(&cache, binding, &.{});
    try testing.expectEqual(@as(u64, 80), cache.current_kv_bytes);
    // Nothing restored yet: nothing to take over.
    try testing.expect(cache.restoredModuleCapacity(binding, 4) == null);
    const hit = cache.findModuleMatch(binding, &.{ 1, 2, 3, 4, 5 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
    try testing.expectEqual(@as(usize, 4), cache.restoreModule(binding, hit.entry_id, 0));
    // Another position than the restore's is not this restore's entry.
    try testing.expect(cache.restoredModuleCapacity(binding, 3) == null);
    try testing.expectEqual(@as(?u64, 8), cache.restoredModuleCapacity(binding, 4));
    // Asking drops nothing.
    try testing.expectEqual(@as(usize, 0), snap.frees);
    try testing.expect(cache.moveRestoredModule(binding, 4));
    try testing.expectEqual(@as(usize, 1), snap.frees);
    try testing.expectEqual(@as(usize, 0), other.frees);
    try testing.expectEqual(@as(u64, 40), cache.current_kv_bytes);
    try testing.expect(cache.findModuleMatch(binding, &.{ 1, 2, 3, 4, 5 }, false, &.{}, null, kv_quant.KVQuantConfig.dense) == null);
    try testing.expect(cache.restoredModuleCapacity(binding, 4) == null);
    try testing.expect(!cache.moveRestoredModule(binding, 4));
    try testing.expectEqual(@as(usize, 0), other.frees);
}

test "HotPrefixCache module: a restore the plugin reports no spare capacity for keeps its entry" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 4);
    defer cache.deinit();
    var snap: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10, .capacity = 4 };
    _ = try snap.put(&cache, binding, &.{});
    const hit = cache.findModuleMatch(binding, &.{ 1, 2, 3, 4, 5 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
    try testing.expectEqual(@as(usize, 4), cache.restoreModule(binding, hit.entry_id, 0));
    try testing.expect(cache.restoredModuleCapacity(binding, 4) == null);
    try testing.expectEqual(@as(usize, 0), snap.frees);
    try testing.expectEqual(@as(u64, 40), cache.current_kv_bytes);
}

test "HotPrefixCache module: a restore shares the checkpoint, so a request that never commits leaves it resumable" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 2);
    defer cache.deinit();
    var snap: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
    _ = try snap.put(&cache, binding, &.{});
    for (0..2) |_| {
        const hit = cache.findModuleMatch(binding, &.{ 1, 2, 3 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
        try testing.expectEqual(@as(usize, 2), cache.restoreModule(binding, hit.entry_id, 0));
    }
    try testing.expectEqual(@as(usize, 2), fake.restores);
    try testing.expectEqual(@as(usize, 0), snap.frees);
    try testing.expectEqual(@as(u64, 40), cache.current_kv_bytes);
}

test "HotPrefixCache module: an ineligible longer checkpoint cannot hide a shorter one" {
    const Case = enum { prefix_key, key_failure, media_key, media_presence, media_position, equal_length, past_length, ids, tools, quant };
    for (std.enums.values(Case)) |case| {
        var fake: ModuleFake = .{};
        var bound: plugin_driver.Bound = undefined;
        var xfm: transformer_mod.Transformer = undefined;
        const binding = fake.bind(&bound, &xfm);
        if (case == .key_failure) fake.fail_key_at = 4;
        var cache = HotPrefixCache.init(testing.allocator, 4);
        defer cache.deinit();
        defer mlx.dropLatchedErrorUnless(false);
        const media = [_]MediaSpan{.{ .start = 3, .key = 8 }};
        const moved = [_]MediaSpan{.{ .start = 2, .key = 8 }};
        const changed = [_]MediaSpan{.{ .start = 3, .key = 9 }};
        var rows: ModuleFake.Rows = .{ .start = 3, .key = 8 };
        var long: ModuleFake.Snap = .{
            .owner = &fake,
            .ids = if (case == .ids) &.{ 1, 2, 9, 4 } else &.{ 1, 2, 3, 4 },
            .key = if (case == .prefix_key) 99 else if (case == .ids) 24 else 18,
        };
        var short: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
        _ = try cache.commitModule(binding, &long, long.ids, long.key, &media, case == .tools, if (case == .quant) kv_quant.KVQuantConfig.affine(4) else kv_quant.KVQuantConfig.dense, 0, 0);
        _ = try short.put(&cache, binding, &media);
        const prompt: []const u32 = switch (case) {
            .equal_length => &.{ 1, 2, 3, 4 },
            .past_length => &.{ 1, 2, 3 },
            else => &.{ 1, 2, 3, 4, 5 },
        };
        const request_media: []const MediaSpan = switch (case) {
            .media_key => &changed,
            .media_presence => &.{},
            .media_position => &moved,
            else => &media,
        };
        const hit = cache.findModuleMatch(binding, prompt, false, request_media, .{ .ctx = &rows }, kv_quant.KVQuantConfig.dense).?;
        try testing.expectEqual(@as(usize, 2), hit.n);
        try testing.expectEqual(@as(usize, 2), cache.restoreModule(binding, hit.entry_id, 0));
        try testing.expectEqual(@as(?*ModuleFake.Snap, &short), fake.restored);
        try testing.expectEqual(@as(usize, 0), long.frees);
        try testing.expect(!mlx.errorPending());
    }
}

test "HotPrefixCache module: appended media uses candidate ids and only covered spans" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 2);
    defer cache.deinit();
    const media = [_]MediaSpan{ .{ .start = 1, .key = 8 }, .{ .start = 4, .key = 99 } };
    var snap: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 18 };
    _ = try snap.put(&cache, binding, &media);
    var rows: ModuleFake.Rows = .{ .start = 1, .key = 8 };
    const hit = cache.findModuleMatch(binding, &.{ 1, 2, 3, 4, 5, 6 }, false, &media, .{ .ctx = &rows }, kv_quant.KVQuantConfig.dense).?;
    try testing.expectEqual(@as(usize, 4), hit.n);
    try testing.expectEqual(@as(usize, 4), fake.key_ids_len);
    try testing.expectEqual(@as(usize, 4), cache.restoreModule(binding, hit.entry_id, 0));
    // The span at the checkpoint itself belongs to the suffix.
    var text: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
    const appended = [_]MediaSpan{.{ .start = 2, .key = 77 }};
    _ = try text.put(&cache, binding, &appended);
    var suffix_rows: ModuleFake.Rows = .{ .start = 2, .key = 77 };
    try testing.expectEqual(@as(usize, 2), cache.findModuleMatch(binding, &.{ 1, 2, 3, 4 }, false, &appended, .{ .ctx = &suffix_rows }, kv_quant.KVQuantConfig.dense).?.n);
    try testing.expectEqual(@as(usize, 2), cache.findModuleMatch(binding, &.{ 1, 2, 3, 4 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?.n);
}

test "HotPrefixCache module: alternating conversations remain resumable within count and bytes" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.initWithMem(testing.allocator, 2, 80);
    defer cache.deinit();
    var snaps: [6]ModuleFake.Snap = undefined;
    for (&snaps, 0..) |*s, i| {
        const a = i % 2 == 0;
        s.* = .{ .owner = &fake, .ids = if (a) &.{ 1, 2 } else &.{ 8, 9 }, .key = if (a) 3 else 17 };
        if (i >= 2) {
            const hit = cache.findModuleMatch(binding, if (a) &.{ 1, 2, 3 } else &.{ 8, 9, 10 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
            try testing.expectEqual(@as(usize, 2), cache.restoreModule(binding, hit.entry_id, @intCast(i)));
        }
        _ = try s.put(&cache, binding, &.{});
        try testing.expectEqual(@min(i + 1, 2), cache.entryCount());
        try testing.expectEqual(@as(u64, @min(i + 1, 2)) * 40, cache.current_kv_bytes);
    }
    try testing.expectEqual(@as(usize, 2), cache.findModuleMatch(binding, &.{ 1, 2, 3 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?.n);
    try testing.expectEqual(@as(usize, 2), cache.findModuleMatch(binding, &.{ 8, 9, 10 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?.n);
    cache.invalidateAll("test end");
    for (snaps) |s| try testing.expectEqual(@as(usize, 1), s.frees);
}

test "HotPrefixCache module: replacement count byte invalidation and deinit free once" {
    const Case = enum { replace, count, bytes, invalidate, deinit };
    for (std.enums.values(Case)) |case| {
        var fake: ModuleFake = .{};
        var bound: plugin_driver.Bound = undefined;
        var xfm: transformer_mod.Transformer = undefined;
        const binding = fake.bind(&bound, &xfm);
        var cache = HotPrefixCache.initWithMem(testing.allocator, if (case == .count) 1 else 2, if (case == .bytes) 60 else 0);
        var old: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
        var next: ModuleFake.Snap = .{ .owner = &fake, .ids = if (case == .replace) &.{ 1, 2, 3 } else &.{ 8, 9 }, .key = if (case == .replace) 6 else 17 };
        _ = try old.put(&cache, binding, &.{});
        const selected = cache.findModuleMatch(binding, &.{ 1, 2, 3, 4 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
        if (case == .replace) {
            // An extension keeps the shorter checkpoint as a rung: a fork below the tip still restores.
            _ = try next.put(&cache, binding, &.{});
            try testing.expectEqual(@as(usize, 0), old.frees);
            try testing.expectEqual(@as(usize, 2), cache.entryCount());
            try testing.expectEqual(@as(u64, 80), cache.current_kv_bytes);
            try testing.expectEqual(@as(usize, 2), cache.findModuleMatch(binding, &.{ 1, 2, 9 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?.n);
            try testing.expectEqual(@as(usize, 3), cache.findModuleMatch(binding, &.{ 1, 2, 3, 4 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?.n);
        }
        if (case == .count or case == .bytes) {
            _ = try next.put(&cache, binding, &.{});
            try testing.expectEqual(@as(usize, 1), old.frees);
            try testing.expectEqual(@as(usize, 1), cache.entryCount());
            try testing.expectEqual(@as(u64, 40), cache.current_kv_bytes);
            try testing.expectEqual(@as(usize, 0), cache.restoreModule(binding, selected.entry_id, 0));
            try testing.expectEqual(@as(usize, 0), fake.restores);
        }
        if (case == .invalidate) {
            cache.invalidateAll("test invalidation");
            cache.invalidateAll("test repeated invalidation");
            try testing.expectEqual(@as(u64, 0), cache.current_kv_bytes);
        }
        cache.deinit();
        try testing.expectEqual(@as(usize, 1), old.frees);
        try testing.expectEqual(@as(usize, @intFromBool(case == .replace or case == .count or case == .bytes)), next.frees);
    }
}

test "HotPrefixCache module: ladderVictim keeps the lowest and newest rungs and drops the most crowded" {
    try testing.expect(HotPrefixCache.ladderVictim(&.{ 100, 900 }, &.{}) == null);
    // 500 sits 100 above 400; 400 sits 300 above 100: 500 is the most crowded.
    try testing.expectEqual(@as(?usize, 2), HotPrefixCache.ladderVictim(&.{ 100, 400, 500, 900 }, &.{}));
    // Order-free: the same ladder shuffled picks the same length.
    try testing.expectEqual(@as(?usize, 0), HotPrefixCache.ladderVictim(&.{ 500, 900, 100, 400 }, &.{}));
    try testing.expectEqual(@as(?usize, 1), HotPrefixCache.ladderVictim(&.{ 100, 400, 500, 900 }, &.{ false, false, true, false }));
    try testing.expect(HotPrefixCache.ladderVictim(&.{ 100, 400, 500, 900 }, &.{ false, true, true, false }) == null);
}

test "HotPrefixCache module: a waiting fork keeps its rung in the ladder, and a full ladder is thinned all the same" {
    for ([_]bool{ false, true }) |all| {
        var fake: ModuleFake = .{};
        var bound: plugin_driver.Bound = undefined;
        var xfm: transformer_mod.Transformer = undefined;
        const binding = fake.bind(&bound, &xfm);
        var cache = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
        defer cache.deinit();
        const ids = [_]u32{ 1, 2, 3, 4, 5 };
        var snaps: [ids.len]ModuleFake.Snap = undefined;
        for (&snaps, 1..) |*snap, n| {
            snap.* = .{ .owner = &fake, .ids = ids[0..n], .key = @intCast(n * (n + 1) / 2) };
            if (n == ids.len) {
                cache.awaitEntry(.{ .ids = &.{ 1, 2, 9 }, .binding = binding }, 1);
                if (all) cache.awaitEntry(.{ .ids = &.{ 1, 2, 3, 9 }, .binding = binding }, 2);
            }
            _ = try snap.put(&cache, binding, &.{});
        }
        try testing.expectEqual(@as(usize, HotPrefixCache.MODULE_RUNGS_KEPT + 1), cache.entryCount());
        try testing.expectEqual(@as(usize, if (all) 1 else 2), cache.peekModuleTokens(binding, &.{ 1, 2, 9 }, false, .dense));
    }
}

test "HotPrefixCache module: a cut the plugin may refuse holds back the entry that restores whole too" {
    var fake: ModuleFake = .{ .text_key = 7 };
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
    defer cache.deinit();
    var ids: [2000]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i);
    var whole: ModuleFake.Snap = .{ .owner = &fake, .ids = ids[0..1000], .key = 7 };
    var longer: ModuleFake.Snap = .{ .owner = &fake, .ids = &ids, .key = 7 };
    _ = try whole.put(&cache, binding, &.{});
    _ = try longer.put(&cache, binding, &.{});
    var fork = ids;
    @memset(fork[1800..], 9999);
    cache.awaitEntry(.{ .ids = &fork, .binding = binding }, 1);
    for (cache.entries.items) |*e| try testing.expectEqual(@as(u32, 1), e.awaited);
}

test "HotPrefixCache module: an awaited entry the SSD tier has leaves before a write in flight is cancelled" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    const ids = [_][513]u32{ ModuleDiskTest.ids(100), ModuleDiskTest.ids(1000) };
    var snaps = [_]ModuleFake.Snap{ ModuleDiskTest.snap(&fake, ids[0][0..512]), ModuleDiskTest.snap(&fake, ids[1][0..512]) };
    var hc = try ModuleDiskTest.init(&tmp, 8);
    defer hc.deinit();
    _ = try snaps[0].put(&hc, binding, &.{});
    hc.awaitEntry(.{ .ids = &ids[0], .binding = binding }, 1);
    try testing.expectEqual(@as(u32, 1), hc.entries.items[0].awaited);
    try ModuleDiskTest.finish(&hc, cpu);
    hc.module_quiet_ms = 60_000;
    _ = try snaps[1].put(&hc, binding, &.{});
    hc.clearAwaited();
    hc.awaitEntry(.{ .ids = &ids[0], .binding = binding }, 1);
    hc.setBudget(snaps[1].bytes);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expectEqual(ids[1][0], hc.entries.items[0].tokens[0]);
    try testing.expect(hc.entryExportOwed(&hc.entries.items[0]));
}

test "HotPrefixCache module: a long conversation keeps a thinned ladder and every tip survives rung eviction" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.initWithMem(testing.allocator, 64, 0);
    defer cache.deinit();
    const turns = [_][]const u32{
        &.{1},
        &.{ 1, 2 },
        &.{ 1, 2, 3 },
        &.{ 1, 2, 3, 4 },
        &.{ 1, 2, 3, 4, 5 },
        &.{ 1, 2, 3, 4, 5, 6 },
    };
    var snaps: [turns.len + 1]ModuleFake.Snap = undefined;
    for (turns, 0..) |ids, i| {
        // ModuleFake's prefix key is the sum of the ids.
        snaps[i] = .{ .owner = &fake, .ids = ids, .key = @intCast((i + 1) * (i + 2) / 2) };
        _ = try snaps[i].put(&cache, binding, &.{});
    }
    // Tip plus MODULE_RUNGS_KEPT rungs.
    try testing.expectEqual(HotPrefixCache.MODULE_RUNGS_KEPT + 1, cache.entryCount());
    const q = kv_quant.KVQuantConfig.dense;
    // The lowest rung and the previous tip both survive the thinning.
    try testing.expectEqual(@as(usize, 1), cache.findModuleMatch(binding, &.{ 1, 9 }, false, &.{}, null, q).?.n);
    try testing.expectEqual(@as(usize, 5), cache.findModuleMatch(binding, &.{ 1, 2, 3, 4, 5, 9 }, false, &.{}, null, q).?.n);
    try testing.expectEqual(@as(usize, 6), cache.findModuleMatch(binding, &.{ 1, 2, 3, 4, 5, 6, 7 }, false, &.{}, null, q).?.n);
    // Count pressure from another conversation takes rungs, never this conversation's tip.
    cache.max_entries = @intCast(cache.entryCount());
    snaps[turns.len] = .{ .owner = &fake, .ids = &.{ 8, 9 }, .key = 17 };
    _ = try snaps[turns.len].put(&cache, binding, &.{});
    try testing.expectEqual(@as(usize, 6), cache.findModuleMatch(binding, &.{ 1, 2, 3, 4, 5, 6, 7 }, false, &.{}, null, q).?.n);
    try testing.expectEqual(@as(usize, 2), cache.findModuleMatch(binding, &.{ 8, 9, 10 }, false, &.{}, null, q).?.n);
    cache.invalidateAll("test end");
    for (snaps) |s| try testing.expectEqual(@as(usize, 1), s.frees);
}

test "HotPrefixCache module: at the count cap a new turn takes its own conversation's previous tip, never another's" {
    // Bar: four conversations on one cache key keep all four latest states at four entries.
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
    defer cache.deinit();
    const q = kv_quant.KVQuantConfig.dense;
    const first = [_][]const u32{ &.{ 1, 10 }, &.{ 2, 20 }, &.{ 3, 30 }, &.{ 4, 40 } };
    const second = [_][]const u32{ &.{ 1, 10, 11 }, &.{ 2, 20, 21 }, &.{ 3, 30, 31 }, &.{ 4, 40, 41 } };
    var snaps: [8]ModuleFake.Snap = undefined;
    for (first, 0..) |ids, i| {
        snaps[i] = .{ .owner = &fake, .ids = ids, .key = ids[0] + ids[1] };
        _ = try snaps[i].put(&cache, binding, &.{});
    }
    for (second, 0..) |ids, i| {
        // The turn restores its conversation's tip first, which makes that tip the most recently used entry.
        const hit = cache.findModuleMatch(binding, ids, false, &.{}, null, q) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(usize, 2), hit.n);
        _ = cache.restoreModule(binding, hit.entry_id, 0);
        snaps[4 + i] = .{ .owner = &fake, .ids = ids, .key = ids[0] + ids[1] + ids[2] };
        _ = try snaps[4 + i].put(&cache, binding, &.{});
    }
    try testing.expectEqual(@as(usize, 4), cache.entryCount());
    for (second) |ids| {
        const next = [_]u32{ ids[0], ids[1], ids[2], 99 };
        try testing.expectEqual(@as(usize, 3), cache.findModuleMatch(binding, &next, false, &.{}, null, q).?.n);
    }
    cache.invalidateAll("test end");
}

test "HotPrefixCache module: a rung whose tip left by another path is a tip again" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.initWithMem(testing.allocator, 64, 0);
    defer cache.deinit();
    const q = kv_quant.KVQuantConfig.dense;
    // B commits first, so B's tip is the least recently used entry.
    var b: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 8, 9 }, .key = 17 };
    _ = try b.put(&cache, binding, &.{});
    var rung: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
    _ = try rung.put(&cache, binding, &.{});
    var tip: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3 }, .key = 6 };
    _ = try tip.put(&cache, binding, &.{});
    try testing.expectEqual(@as(usize, 3), cache.entryCount());
    // A's tip leaves outside the ladder, the way a failed restore drops it.
    for (cache.entries.items, 0..) |e, i| if (e.tokens.len == 3) {
        cache.evictAt(i, "module restore failed");
        break;
    };
    try testing.expectEqual(@as(usize, 1), tip.frees);
    // {1,2} is A's best checkpoint now. Under count pressure it is not taken ahead of B's tip.
    cache.max_entries = @intCast(cache.entryCount());
    var c: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{20}, .key = 20 };
    _ = try c.put(&cache, binding, &.{});
    try testing.expectEqual(@as(usize, 2), cache.findModuleMatch(binding, &.{ 1, 2, 7 }, false, &.{}, null, q).?.n);
    try testing.expect(cache.findModuleMatch(binding, &.{ 8, 9, 10 }, false, &.{}, null, q) == null);
    try testing.expectEqual(@as(usize, 1), b.frees);
    cache.invalidateAll("test end");
    try testing.expectEqual(@as(usize, 1), rung.frees);
    try testing.expectEqual(@as(usize, 1), c.frees);
}

test "HotPrefixCache module: oversized disabled and malformed commits free the whole candidate" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.initWithMem(testing.allocator, 2, 60);
    defer cache.deinit();
    var kept: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
    _ = try kept.put(&cache, binding, &.{});
    var huge: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 8, 9 }, .key = 17, .bytes = 61 };
    try testing.expectEqual(ModuleCommitStatus.declined, try huge.put(&cache, binding, &.{}));
    try testing.expectEqual(@as(usize, 1), huge.frees);
    try testing.expectEqual(@as(usize, 0), kept.frees);
    try testing.expectEqual(@as(u64, 40), cache.current_kv_bytes);
    var bad: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 8, 9 }, .key = 17 };
    try testing.expectEqual(ModuleCommitStatus.declined, try cache.commitModule(binding, &bad, &.{ 8, 10 }, 17, &.{}, false, kv_quant.KVQuantConfig.dense, 0, 0));
    try testing.expectEqual(@as(usize, 1), bad.frees);
    var disabled = HotPrefixCache.init(testing.allocator, 0);
    defer disabled.deinit();
    var declined: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 8, 9 }, .key = 17 };
    try testing.expectEqual(ModuleCommitStatus.declined, try declined.put(&disabled, binding, &.{}));
    try testing.expectEqual(@as(usize, 1), declined.frees);
    try testing.expect(cache.findModuleMatch(binding, &.{}, false, &.{}, null, kv_quant.KVQuantConfig.dense) == null);
    try testing.expect(cache.findModuleMatch(binding, &.{1}, false, &.{}, null, kv_quant.KVQuantConfig.dense) == null);
    cache.setBudget(20);
    try testing.expectEqual(@as(usize, 1), kept.frees);
    try testing.expectEqual(@as(u64, 0), cache.current_kv_bytes);
}

test "HotPrefixCache module: a snapshot over the byte budget is declined with a log line naming its size and the budget" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [512]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(std.Io.Threaded.global_single_threaded.io(), &root_buf)];
    var path_buf: [600]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/s.log", .{root});
    try log.openFile(path, 0);
    defer log.closeFile();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.initWithMem(testing.allocator, 2, 3 << 20);
    defer cache.deinit();
    var huge: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 8, 9 }, .key = 17, .bytes = 4 << 20 };
    try testing.expectEqual(ModuleCommitStatus.declined, try huge.put(&cache, binding, &.{}));
    const text = try tmp.dir.readFileAlloc(testing.io, "s.log", testing.allocator, .limited(4096));
    defer testing.allocator.free(text);
    try testing.expect(std.mem.indexOf(u8, text, "skipped module snapshot (2 tokens, 4.00 MB; 3.00 MB budget)") != null);
}

test "HotPrefixCache module: failed restore loses candidate and stale id never selects a swapped entry" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.initWithMem(testing.allocator, 2, 80);
    defer cache.deinit();
    var a: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
    var b: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 8, 9 }, .key = 17 };
    var c: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 5, 6 }, .key = 11 };
    _ = try a.put(&cache, binding, &.{});
    _ = try b.put(&cache, binding, &.{});
    const stale = cache.findModuleMatch(binding, &.{ 1, 2, 3 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
    _ = try c.put(&cache, binding, &.{});
    try testing.expectEqual(@as(usize, 1), a.frees);
    try testing.expectEqual(@as(usize, 0), cache.restoreModule(binding, stale.entry_id, 0));
    try testing.expectEqual(@as(usize, 0), fake.restores);
    try testing.expectEqual(@as(usize, 0), b.frees);
    const hit = cache.findModuleMatch(binding, &.{ 8, 9, 10 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
    fake.fail_restore = true;
    try testing.expectEqual(@as(usize, 0), cache.restoreModule(binding, hit.entry_id, 0));
    try testing.expectEqual(@as(usize, 1), b.frees);
    try testing.expect(cache.findModuleMatch(binding, &.{ 8, 9, 10 }, false, &.{}, null, kv_quant.KVQuantConfig.dense) == null);
    try testing.expectEqual(@as(usize, 1), cache.entryCount());
    try testing.expectEqual(@as(u64, 40), cache.current_kv_bytes);
}

test "HotPrefixCache module: model bindings cannot select or consume each other's checkpoints" {
    var models = [_]ModuleFake{ .{}, .{} };
    var bounds: [2]plugin_driver.Bound = undefined;
    var shells: [2]transformer_mod.Transformer = undefined;
    const bindings = [_]ModuleBinding{ models[0].bind(&bounds[0], &shells[0]), models[1].bind(&bounds[1], &shells[1]) };
    var cache = HotPrefixCache.init(testing.allocator, 4);
    defer cache.deinit();
    var a: ModuleFake.Snap = .{ .owner = &models[0], .ids = &.{ 1, 2 }, .key = 3 };
    var b: ModuleFake.Snap = .{ .owner = &models[1], .ids = &.{ 1, 2 }, .key = 3 };
    _ = try a.put(&cache, bindings[0], &.{});
    const hit = cache.findModuleMatch(bindings[0], &.{ 1, 2, 3 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
    try testing.expect(cache.findModuleMatch(bindings[1], &.{ 1, 2, 3 }, false, &.{}, null, kv_quant.KVQuantConfig.dense) == null);
    try testing.expectEqual(@as(usize, 0), cache.restoreModule(bindings[1], hit.entry_id, 0));
    _ = try b.put(&cache, bindings[1], &.{});
    try testing.expectEqual(@as(usize, 2), cache.entryCount());
    try testing.expectEqual(@as(usize, 2), cache.restoreModule(bindings[0], hit.entry_id, 0));
    try testing.expectEqual(@as(usize, 1), models[0].restores);
    try testing.expectEqual(@as(usize, 0), models[1].restores);
    try testing.expectEqual(@as(usize, 0), b.frees);
    const b_hit = cache.findModuleMatch(bindings[1], &.{ 1, 2, 3 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
    try testing.expectEqual(@as(usize, 2), cache.restoreModule(bindings[1], b_hit.entry_id, 1));
    try testing.expectEqual(@as(usize, 1), models[1].restores);
    try testing.expectEqual(@as(?*ModuleFake.Snap, &b), models[1].restored);
}

test "HotPrefixCache module: loaded instance gate keeps pipeline and streamed packs cold, a tensor split's plugin decides" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    _ = fake.bind(&bound, &xfm);
    var cfg = model_mod.ModelConfig{};
    cfg.legacy.caps.prefix_cache = false;
    try testing.expect(!HotPrefixCache.shouldUse(&cfg, false));
    try testing.expect(HotPrefixCache.shouldUseInstance(&cfg, false, &xfm));
    fake.enabled = false;
    try testing.expect(!HotPrefixCache.shouldUseInstance(&cfg, false, &xfm));
    cfg.legacy.caps.prefix_cache = true;
    try testing.expect(!HotPrefixCache.shouldUseInstance(&cfg, true, &xfm));
    cfg.legacy.caps.prefix_cache = false;
    fake.enabled = true;
    cfg.dist_span = .{ .start = 0, .end = 1, .total = 2 };
    try testing.expect(!HotPrefixCache.shouldUseInstance(&cfg, true, &xfm));
    cfg.dist_span = null;
    // Its workers may keep their halves of each snapshot: the plugin's enabled hook says.
    cfg.dist_shard = .{ .rank = 0, .size = 2 };
    try testing.expect(HotPrefixCache.shouldUseInstance(&cfg, true, &xfm));
    fake.enabled = false;
    try testing.expect(!HotPrefixCache.shouldUseInstance(&cfg, true, &xfm));
    fake.enabled = true;
    cfg.dist_shard = null;
    cfg.legacy.caps.prefix_cache = false;
    xfm.plugin = null;
    try testing.expect(!HotPrefixCache.shouldUseInstance(&cfg, false, &xfm));
    cfg.legacy.caps.prefix_cache = true;
    try testing.expect(HotPrefixCache.shouldUseInstance(&cfg, false, &xfm));
    // A model without module state follows `shouldUse` exactly: a tensor-parallel rank 0 keeps its KV cache.
    cfg.dist_shard = .{ .rank = 0, .size = 2 };
    try testing.expect(HotPrefixCache.shouldUse(&cfg, false));
    try testing.expect(HotPrefixCache.shouldUseInstance(&cfg, false, &xfm));
    cfg.dist_shard = null;
}

test "HotPrefixCache: shouldUseInstance disables hot cache for tensor-parallel plugins without mirrored state" {
    const distributed = @import("../cluster/distributed.zig");
    var cfg = model_mod.ModelConfig{};
    cfg.legacy.caps.prefix_cache = true;
    cfg.dist_shard = .{ .rank = 0, .size = 4 };
    var fake_peer: distributed.Peer = .{ .link = undefined, .mode = .tensor, .model = "", .split = null };
    const cache_hooks: plugin_abi.CacheHooks = .{};
    const weights: plugin_abi.WeightHooks = .{};
    const table: plugin_abi.ModelTable = .{
        .name = .of("tp_plugin_fixture"),
        .claims = undefined,
        .parse = undefined,
        .free_parsed = undefined,
        .bill = undefined,
        .load = undefined,
        .unload = undefined,
        .forward = undefined,
        .cache = &cache_hooks,
        .weights = &weights,
    };
    var bound: plugin_driver.Bound = .{
        .table = &table,
        .model = @ptrFromInt(0x1000),
        .dist_peer = &fake_peer,
    };
    var xfm: transformer_mod.Transformer = undefined;
    xfm.plugin = &bound;
    // Tensor-parallel plugin with `dist_peer.mode == .tensor`: workers hold live KV only, no snapshots.
    try testing.expect(!HotPrefixCache.shouldUseInstance(&cfg, false, &xfm));
    // Single-node plugin (`dist_peer == null`) keeps hot prefix cache enabled.
    bound.dist_peer = null;
    try testing.expect(HotPrefixCache.shouldUseInstance(&cfg, false, &xfm));
    var fake: ModuleFake = .{};
    _ = fake.bind(&bound, &xfm);
    bound.dist_peer = &fake_peer;
    try testing.expect(!HotPrefixCache.shouldUseInstance(&cfg, true, &xfm));
}

test "HotPrefixCache module: incoming workload pays for eviction before an older conversation" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.initWithMem(testing.allocator, 3, 120);
    defer cache.deinit();
    var snaps = [_]ModuleFake.Snap{
        .{ .owner = &fake, .ids = &.{ 8, 9 }, .key = 17 },
        .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 },
        .{ .owner = &fake, .ids = &.{ 3, 4 }, .key = 7 },
        .{ .owner = &fake, .ids = &.{ 5, 6 }, .key = 11 },
    };
    for (&snaps, 0..) |*snap, i| {
        _ = try cache.commitModule(binding, snap, snap.ids, snap.key, &.{}, false, kv_quant.KVQuantConfig.dense, if (i == 0) 202 else 101, 0);
    }
    try testing.expectEqual(@as(usize, 0), snaps[0].frees);
    try testing.expectEqual(@as(usize, 1), snaps[1].frees);
    try testing.expectEqual(@as(usize, 3), cache.entryCount());
    try testing.expectEqual(@as(u64, 120), cache.current_kv_bytes);
    try testing.expect(cache.findModuleMatch(binding, &.{ 8, 9, 10 }, false, &.{}, null, kv_quant.KVQuantConfig.dense) != null);
    try testing.expect(cache.findModuleMatch(binding, &.{ 1, 2, 3 }, false, &.{}, null, kv_quant.KVQuantConfig.dense) == null);
    cache.invalidateAll("test end");
    for (snaps) |snap| try testing.expectEqual(@as(usize, 1), snap.frees);
}

test "HotPrefixCache module: allocation failures release snapshot and preserve resident history" {
    // Token copy, media copy and entry-array growth each unwind ownership.
    for (0..3) |fail_index| {
        var fake: ModuleFake = .{};
        var bound: plugin_driver.Bound = undefined;
        var xfm: transformer_mod.Transformer = undefined;
        const binding = fake.bind(&bound, &xfm);
        var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_index });
        var cache = HotPrefixCache.init(failing.allocator(), 2);
        defer cache.deinit();
        var snap: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 11 };
        const spans = [_]MediaSpan{.{ .start = 1, .key = 8 }};
        try testing.expectError(error.OutOfMemory, snap.put(&cache, binding, &spans));
        try testing.expectEqual(@as(usize, 1), snap.frees);
        try testing.expectEqual(@as(usize, 0), cache.entryCount());
        try testing.expectEqual(@as(u64, 0), cache.current_kv_bytes);
    }
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 2);
    defer cache.deinit();
    var old: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
    var next: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3 }, .key = 6 };
    _ = try old.put(&cache, binding, &.{});
    var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    cache.allocator = failing.allocator();
    defer cache.allocator = testing.allocator;
    try testing.expectError(error.OutOfMemory, next.put(&cache, binding, &.{}));
    try testing.expectEqual(@as(usize, 1), next.frees);
    try testing.expectEqual(@as(usize, 0), old.frees);
    try testing.expectEqual(@as(usize, 2), cache.findModuleMatch(binding, &.{ 1, 2, 3 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?.n);
}

test "HotPrefixCache module: count or byte pressure with only checked-out survivors declines without spinning" {
    for ([_]bool{ false, true }) |byte_limit| {
        var fake: ModuleFake = .{};
        var bound: plugin_driver.Bound = undefined;
        var xfm: transformer_mod.Transformer = undefined;
        const binding = fake.bind(&bound, &xfm);
        var cache = HotPrefixCache.initWithMem(testing.allocator, if (byte_limit) 2 else 1, if (byte_limit) 60 else 0);
        defer cache.deinit();
        try pcAppendCheckedOut(&cache, &.{ 8, 9 }, 40, 1);
        var snap: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
        try testing.expectEqual(ModuleCommitStatus.declined, try snap.put(&cache, binding, &.{}));
        try testing.expectEqual(@as(usize, 1), snap.frees);
        try testing.expectEqual(@as(usize, 1), cache.entryCount());
        try testing.expectEqual(@as(u64, 40), cache.current_kv_bytes);
    }
}

test "HotPrefixCache module: failed restore clears only its own error latch" {
    defer mlx.dropLatchedErrorUnless(false);
    for ([_]bool{ false, true }) |preexisting| {
        mlx.dropLatchedErrorUnless(false);
        var fake: ModuleFake = .{ .fail_restore = true, .latch_restore = !preexisting };
        var bound: plugin_driver.Bound = undefined;
        var xfm: transformer_mod.Transformer = undefined;
        const binding = fake.bind(&bound, &xfm);
        var cache = HotPrefixCache.init(testing.allocator, 2);
        defer cache.deinit();
        var snap: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
        _ = try snap.put(&cache, binding, &.{});
        const hit = cache.findModuleMatch(binding, &.{ 1, 2, 3 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
        if (preexisting) mlx.latchErrorForTest("module cache pre-existing failure");
        try testing.expectEqual(@as(usize, 0), cache.restoreModule(binding, hit.entry_id, 0));
        try testing.expectEqual(preexisting, mlx.errorPending());
        try testing.expectEqual(@as(usize, 1), snap.frees);
        try testing.expectEqual(@as(usize, 0), cache.entryCount());
    }
}

const ModuleDiskTest = struct {
    const context: kv_disk_cache.module_record.Context = .{ .identity = "fake-weights:16:42", .validate = &validate };

    fn validate(_: ?*anyopaque, header: []const u8, _: *const kv_disk_cache.module_record.Envelope) bool {
        return std.mem.eql(u8, header, "test-codec-v1");
    }

    fn init(tmp: *testing.TmpDir, count: u32) !HotPrefixCache {
        var buf: [512]u8 = undefined;
        const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
        var hc = HotPrefixCache.initWithMem(testing.allocator, count, 0);
        hc.disk = try kv_disk_cache.DiskTier.initWithModule(testing.allocator, testing.io, base, "module-lifetime", 0, 512, context);
        hc.disk.?.armTestSpace(1024 * kv_disk_cache.DISK_STORE_FLOOR, 2048 * kv_disk_cache.DISK_STORE_FLOOR);
        hc.disk.?.enableBackgroundWriter();
        hc.module_quiet_ms = 0;
        return hc;
    }

    fn ids(seed: u32) [513]u32 {
        var out: [513]u32 = undefined;
        for (&out, 0..) |*id, i| id.* = seed + @as(u32, @intCast(i));
        return out;
    }

    fn snap(fake: *ModuleFake, tokens: []const u32) ModuleFake.Snap {
        var key: u64 = 0;
        for (tokens) |id| key += id;
        return .{ .owner = fake, .ids = tokens, .key = key };
    }

    fn finish(hc: *HotPrefixCache, s: mlx.mlx_stream) !void {
        var calls: usize = 0;
        while (hc.disk_dirty and calls < 32) : (calls += 1) {
            _ = hc.flushOwedSlice(s);
            hc.disk.?.drainWriter();
        }
        try testing.expect(calls < 32);
        hc.disk.?.pollModuleWrites();
    }
};

fn testArcModuleTrace(budget: u64) !struct { hot_in_ram: bool, shutdown_bytes: u64 } {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    const dense = kv_quant.KVQuantConfig.dense;
    const ids = [_][513]u32{ ModuleDiskTest.ids(100), ModuleDiskTest.ids(1000), ModuleDiskTest.ids(2000) };
    var snaps = [_]ModuleFake.Snap{
        ModuleDiskTest.snap(&fake, ids[0][0..512]),
        ModuleDiskTest.snap(&fake, ids[1][0..512]),
        ModuleDiskTest.snap(&fake, ids[2][0..512]),
        ModuleDiskTest.snap(&fake, &.{ 10, 11 }),
        ModuleDiskTest.snap(&fake, &.{ 12, 13 }),
    };
    var tips: [3]HotPrefixCache.SessionTip = undefined;
    var hot_in_ram = false;
    var shutdown_bytes: u64 = 0;
    {
        var hc = try ModuleDiskTest.init(&tmp, 8);
        defer hc.deinit();
        hc.setBudget(budget);
        _ = try snaps[0].putSession(&hc, binding, &.{}, 1);
        const first = hc.findModuleMatch(binding, &ids[0], false, &.{}, null, dense) orelse return error.TestExpectedHit;
        try testing.expectEqual(@as(usize, 512), hc.restoreModule(binding, first.entry_id, 0));
        _ = try snaps[1].putSession(&hc, binding, &.{}, 2);
        try ModuleDiskTest.finish(&hc, cpu);
        try testing.expectEqual(@as(u32, 2), hc.moduleCommittedCount());

        hc.module_quiet_ms = 60_000;
        const written = hc.disk.?.bytes_persisted;
        _ = try snaps[2].putSession(&hc, binding, &.{}, 3);
        for (snaps[3..]) |*snap| {
            _ = try snap.put(&hc, binding, &.{});
            try testing.expect(budget == 0 or hc.residentBytes() <= budget);
        }
        try testing.expectEqual(FlushResult.quiet, hc.flushOwedSlice(cpu));
        try testing.expectEqual(written, hc.disk.?.bytes_persisted);

        var now: i64 = 0;
        const tally = shutdownPersist(&.{.{ .hc = &hc, .s = cpu }}, TestStepClock{ .now = &now, .step = 0 }, 1_000_000);
        try testing.expectEqual(@as(u32, 1), tally.written);
        shutdown_bytes = tally.bytes;
        try testing.expectEqual(@as(u64, 0), hc.module_export_losses_total);
        for (&tips, 1..) |*tip, session| tip.* = hc.sessionTip(session) orelse return error.TestExpectedTip;
        if (hc.findModuleMatch(binding, &ids[0], false, &.{}, null, dense)) |reused| {
            hot_in_ram = hc.restoreModule(binding, reused.entry_id, 0) == 512;
        }
    }

    var reopened = try ModuleDiskTest.init(&tmp, 8);
    defer reopened.deinit();
    try testing.expectEqual(@as(u32, 3), reopened.moduleCommittedCount());
    for (&tips, 1..) |tip, session| {
        const restored = reopened.sessionTip(session) orelse return error.TestExpectedTip;
        try testing.expectEqual(tip.id, restored.id);
        const record = reopened.disk.?.moduleByBoundary(tip.id, tip.n) orelse return error.TestExpectedRecord;
        try testing.expectEqualSlices(u32, ids[session - 1][0..512], record.tokens);
    }
    return .{ .hot_in_ram = hot_in_ram, .shutdown_bytes = shutdown_bytes };
}

test "prefix_cache ARC keeps a reused session through a scan and preserves the SSD restart set" {
    const reference = try testArcModuleTrace(0);
    const capped = try testArcModuleTrace(120);
    try testing.expectEqual(reference.shutdown_bytes, capped.shutdown_bytes);
    try testing.expect(capped.hot_in_ram);
}

test "prefix_cache ARC adapts to recent and frequent entries that return after eviction" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const dense = kv_quant.KVQuantConfig.dense;
    var cache = HotPrefixCache.init(testing.allocator, 2);
    cache.arc_recent_target = 0;
    const ids = [_][3]u32{ .{ 1, 2, 9 }, .{ 3, 4, 9 }, .{ 5, 6, 9 }, .{ 10, 11, 9 }, .{ 12, 13, 9 } };
    const trace = [_]usize{ 0, 1, 2, 1, 0, 3, 4 };
    var snaps: [trace.len]ModuleFake.Snap = undefined;
    defer cache.deinit();
    for (trace, &snaps, 0..) |i, *snap, step| {
        snap.* = ModuleDiskTest.snap(&fake, ids[i][0..2]);
        _ = try snap.put(&cache, binding, &.{});
        if (step == 0) {
            const hit = cache.findModuleMatch(binding, &ids[0], false, &.{}, null, dense) orelse return error.TestExpectedHit;
            try testing.expectEqual(@as(usize, 2), cache.restoreModule(binding, hit.entry_id, 0));
        }
        if (step == 2) try testing.expect(cache.findModuleMatch(binding, &ids[0], false, &.{}, null, dense) != null);
        if (step == 3) try testing.expect(cache.findModuleMatch(binding, &ids[2], false, &.{}, null, dense) != null);
        if (step == 4) {
            try testing.expect(cache.findModuleMatch(binding, &ids[1], false, &.{}, null, dense) != null);
            try testing.expect(cache.findModuleMatch(binding, &ids[2], false, &.{}, null, dense) == null);
        }
        try testing.expect(cache.arc_ghosts.items.len <= 2);
    }
    try testing.expect(cache.findModuleMatch(binding, &ids[0], false, &.{}, null, dense) != null);
    try testing.expect(cache.findModuleMatch(binding, &ids[3], false, &.{}, null, dense) == null);
}

const ArcColdBurst = struct { new: [4]bool, old: [2]bool };

/// Six slots: four entries reused once, then four new ones; which of the new ones stay findable, and old 0 and 1.
/// `recent_target`: a target a returned ghost already moved there, so the cold floor no longer applies.
fn testArcColdBurst(arc: ?bool, recent_target: ?u64) !ArcColdBurst {
    const saved = arc_override;
    arc_override = arc;
    defer arc_override = saved;
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const dense = kv_quant.KVQuantConfig.dense;
    var cache = HotPrefixCache.init(testing.allocator, 6);
    defer cache.deinit();
    if (recent_target) |t| {
        cache.arc_recent_target = t;
        cache.arc_cold_floor = null;
    }
    var ids: [8][3]u32 = undefined;
    var snaps: [8]ModuleFake.Snap = undefined;
    for (&ids, &snaps, 0..) |*tokens, *snap, i| {
        const base: u32 = @intCast(10 * i + 1);
        tokens.* = .{ base, base + 1, 9 };
        snap.* = ModuleDiskTest.snap(&fake, tokens[0..2]);
    }
    for (snaps[0..4]) |*snap| _ = try snap.put(&cache, binding, &.{});
    for (ids[0..4]) |*tokens| {
        const hit = cache.findModuleMatch(binding, tokens, false, &.{}, null, dense) orelse return error.TestExpectedHit;
        try testing.expectEqual(@as(usize, 2), cache.restoreModule(binding, hit.entry_id, 0));
    }
    for (snaps[4..]) |*snap| _ = try snap.put(&cache, binding, &.{});
    var out: ArcColdBurst = undefined;
    for (&out.new, ids[4..]) |*found, *tokens| found.* = cache.findModuleMatch(binding, tokens, false, &.{}, null, dense) != null;
    for (&out.old, ids[0..2]) |*found, *tokens| found.* = cache.findModuleMatch(binding, tokens, false, &.{}, null, dense) != null;
    return out;
}

test "prefix_cache ARC off evicts the LRU entry, not a fresh one, under a burst of new prefixes" {
    const arc = try testArcColdBurst(true, 0);
    try testing.expectEqual([4]bool{ false, false, true, true }, arc.new);
    try testing.expectEqual([2]bool{ true, true }, arc.old);
    const lru = try testArcColdBurst(false, 0);
    try testing.expectEqual([4]bool{ true, true, true, true }, lru.new);
    try testing.expectEqual([2]bool{ false, false }, lru.old);
    const restore = env.override(.MLX_SERVE_PREFIX_CACHE_ARC, "0");
    defer restore.restore();
    try testing.expectEqual(lru, try testArcColdBurst(null, 0));
}

test "prefix_cache ARC starts the recent target at half the capacity, so a burst of new prefixes evicts idle reused entries" {
    var count = HotPrefixCache.init(testing.allocator, 6);
    defer count.deinit();
    try testing.expectEqual(@as(u64, 3), count.arc_recent_target);
    count.arc_recent_target = 0;
    count.arc_cold_floor = null;
    count.invalidateAll("test");
    try testing.expectEqual(@as(u64, 3), count.arc_recent_target);
    try testing.expectEqual(@as(?u64, 0), count.arc_cold_floor);
    count.arc_cold_floor = null;
    count.setBudget(1000);
    try testing.expectEqual(@as(u64, 500), count.arc_recent_target);
    try testing.expectEqual(@as(?u64, 0), count.arc_cold_floor);
    var bytes = HotPrefixCache.initWithMem(testing.allocator, 6, 1000);
    defer bytes.deinit();
    try testing.expectEqual(@as(u64, 500), bytes.arc_recent_target);

    const arc = try testArcColdBurst(true, null);
    try testing.expectEqual([4]bool{ true, true, true, true }, arc.new);
    try testing.expectEqual([2]bool{ false, false }, arc.old);
}

/// A 48 GiB budget in MB: eight ~100k-token entries reused over three turns, then a round of five new ~200k-token
/// entries, at the sizes a 48 GiB run billed; which of the five stay findable for their next turn.
fn testArcBurstRound(cold: bool, recent_target: ?u64) ![5]bool {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const dense = kv_quant.KVQuantConfig.dense;
    var cache = HotPrefixCache.initWithMem(testing.allocator, 32, 49152);
    defer cache.deinit();
    if (!cold) cache.arc_cold_floor = null;
    if (recent_target) |t| cache.arc_recent_target = t;
    var ids: [13][3]u32 = undefined;
    var snaps: [13]ModuleFake.Snap = undefined;
    for (&ids, &snaps, 0..) |*tokens, *snap, i| {
        const base: u32 = @intCast(10 * i + 1);
        tokens.* = .{ base, base + 1, 9 };
        snap.* = ModuleDiskTest.snap(&fake, tokens[0..2]);
        snap.bytes = if (i < 8) 4715 else 6909;
    }
    for (snaps[0..8]) |*snap| _ = try snap.put(&cache, binding, &.{});
    for (0..3) |_| for (ids[0..8]) |*tokens| {
        const hit = cache.findModuleMatch(binding, tokens, false, &.{}, null, dense) orelse return error.TestExpectedHit;
        try testing.expectEqual(@as(usize, 2), cache.restoreModule(binding, hit.entry_id, 0));
    };
    for (snaps[8..]) |*snap| {
        _ = try snap.put(&cache, binding, &.{});
        try testing.expect(cache.residentBytes() <= 49152);
    }
    var found: [5]bool = undefined;
    for (&found, ids[8..]) |*f, *tokens| f.* = cache.findModuleMatch(binding, tokens, false, &.{}, null, dense) != null;
    return found;
}

test "prefix_cache ARC keeps a whole round of new long prefixes over idle reused entries before any ghost returns" {
    try testing.expectEqual([5]bool{ true, true, true, true, true }, try testArcBurstRound(true, null));
    // The half-capacity start alone: the round outgrows the target and evicts its oldest member.
    try testing.expectEqual([5]bool{ false, true, true, true, true }, try testArcBurstRound(false, null));
    // A target a ghost brought to 0 lets the round evict all but its last member.
    try testing.expectEqual([5]bool{ false, false, false, false, true }, try testArcBurstRound(false, 0));
}

/// One conversation and a sweep of twelve one-shot documents through a budget of eight documents; whether the
/// conversation is still findable after the sweep. `talking`: the conversation takes a turn after every document.
fn testArcConversationSweep(talking: bool, lru: bool) !bool {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const dense = kv_quant.KVQuantConfig.dense;
    var cache = HotPrefixCache.initWithMem(testing.allocator, 32, 480);
    defer cache.deinit();
    cache.ssd_first = lru;
    var ids: [13][3]u32 = undefined;
    var snaps: [13]ModuleFake.Snap = undefined;
    for (&ids, &snaps, 0..) |*tokens, *snap, i| {
        const base: u32 = @intCast(10 * i + 1);
        tokens.* = .{ base, base + 1, 9 };
        snap.* = ModuleDiskTest.snap(&fake, tokens[0..2]);
        snap.bytes = if (i == 0) 100 else 60;
    }
    _ = try snaps[0].put(&cache, binding, &.{});
    const first = cache.findModuleMatch(binding, &ids[0], false, &.{}, null, dense) orelse return error.TestExpectedHit;
    try testing.expectEqual(@as(usize, 2), cache.restoreModule(binding, first.entry_id, 0));
    for (snaps[1..]) |*snap| {
        _ = try snap.put(&cache, binding, &.{});
        try testing.expect(cache.residentBytes() <= 480);
        if (!talking) continue;
        const hit = cache.findModuleMatch(binding, &ids[0], false, &.{}, null, dense) orelse return false;
        try testing.expectEqual(@as(usize, 2), cache.restoreModule(binding, hit.entry_id, 0));
    }
    return cache.findModuleMatch(binding, &ids[0], false, &.{}, null, dense) != null;
}

test "prefix_cache ARC keeps a conversation through a sweep of one-shot documents from a cold start" {
    try testing.expect(try testArcConversationSweep(true, false));
    try testing.expect(try testArcConversationSweep(false, false));
    try testing.expect(!try testArcConversationSweep(false, true));
}

const ArcBurstTurns = struct { start: u64, target: u64, found: [5]bool };

fn testArcTurnCommit(cache: *HotPrefixCache, s: mlx.mlx_stream, tokens: []const u32) !void {
    var src = try KVCache.init(testing.allocator, 1);
    defer src.deinit();
    try testFillCache(&src, s, 1, @intCast(tokens.len));
    _ = try cache.commit(&src, tokens, false);
}

/// The 48 GiB burst in the order a hybrid model's hot cache logged it, one token per logged MB: two small entries,
/// eight 4357-token conversations over four turns, then a round of five new 6909-token prompts. Each turn re-renders
/// the last answer, so its commit leaves the previous turn's entry behind; the budget evicts that one, and the next
/// turn's prompt meets its ghost while the newer turn is resident. The recent target before the round, and which of
/// the five stay findable for their next turn.
fn testArcBurstTurns(cold_floor: bool) !ArcBurstTurns {
    const s = mlx.gpuStream();
    const a = testing.allocator;
    const per_token = blk: {
        var probe = HotPrefixCache.initWithMem(a, 1, 0);
        defer probe.deinit();
        var ids: [4096]u32 = undefined;
        for (&ids, 0..) |*t, i| t.* = @intCast(i + 1);
        try testArcTurnCommit(&probe, s, &ids);
        break :blk (try testEntryFor(&probe, &ids)).kv_bytes / @as(u64, ids.len);
    };
    var cache = HotPrefixCache.initWithMem(a, 32, 49152 * per_token);
    defer cache.deinit();
    if (!cold_floor) cache.arc_cold_floor = null;
    const dense = kv_quant.KVQuantConfig.dense;

    for ([_]u32{ 227, 254 }, 0..) |len, k| {
        const ids = try a.alloc(u32, len);
        defer a.free(ids);
        for (ids, 0..) |*t, i| t.* = @intCast(9_000_000 + k * 10_000 + i);
        try testArcTurnCommit(&cache, s, ids);
    }

    var entries: [8]std.ArrayList(u32) = @splat(.empty);
    defer for (&entries) |*e| e.deinit(a);
    var prompts: [8]std.ArrayList(u32) = @splat(.empty);
    defer for (&prompts) |*p| p.deinit(a);
    for (0..4) |turn| {
        for (&entries, &prompts, 0..) |*entry, *prompt, c| {
            const fresh: u32 = @intCast(1_000_000 * (c + 1) + 100_000 * turn);
            const keep = if (turn == 0) 0 else entry.items.len - @as(usize, if (turn == 1) 2 else 20);
            const gen: usize = if (turn == 0) 1 else 20;
            const target = 4357 + 176 * turn;
            prompt.clearRetainingCapacity();
            try prompt.appendSlice(a, entry.items[0..keep]);
            while (prompt.items.len < target - gen) try prompt.append(a, fresh + @as(u32, @intCast(prompt.items.len)));
            if (turn == 0) continue;
            var dst = try KVCache.init(a, 1);
            defer dst.deinit();
            var off: usize = 0;
            const hit = try cache.lookupAndRestore(&dst, &off, null, s, prompt.items, false, &.{}, null, null);
            try testing.expectEqual(keep, hit.matched);
        }
        for (&entries, &prompts, 0..) |*entry, *prompt, c| {
            const gen: usize = if (turn == 0) 1 else 20;
            entry.clearRetainingCapacity();
            try entry.appendSlice(a, prompt.items);
            for (0..gen) |j| try entry.append(a, @intCast(1_000_000 * (c + 1) + 100_000 * turn + 90_000 + j));
            try testArcTurnCommit(&cache, s, entry.items);
            try testing.expect(cache.residentBytes() <= cache.max_kv_bytes);
        }
    }
    const target = cache.arc_recent_target;

    var round: [5][6909]u32 = undefined;
    for (&round, 0..) |*ids, k| {
        for (ids, 0..) |*t, i| t.* = @intCast(20_000_000 + k * 100_000 + i);
        try testArcTurnCommit(&cache, s, ids);
        try testing.expect(cache.residentBytes() <= cache.max_kv_bytes);
    }
    var found: [5]bool = undefined;
    for (&found, &round) |*f, *ids| f.* = cache.peekMatchedTokens(ids[0 .. ids.len - 2], false, dense, false) > ids.len / 2;
    return .{ .start = cache.arcStartTarget(), .target = target, .found = found };
}

test "prefix_cache ARC: a ghost whose conversation is resident in a newer turn does not move the recent target" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const r = try testArcBurstTurns(true);
    try testing.expectEqual(r.start, r.target);
    try testing.expectEqual([5]bool{ true, true, true, true, true }, r.found);
    // Without the cold floor the half-capacity target alone lets the round evict its oldest member.
    try testing.expectEqual([5]bool{ false, true, true, true, true }, (try testArcBurstTurns(false)).found);
}

/// The same burst in the orders a loaded server logged it, one token per logged MB, the budget scaled to what a
/// 6909-token test entry bills (a test entry bills its buffer, which grows in steps): a round looks up the eight conversations in one order and
/// commits them in another, so a commit's budget eviction can take the entry another conversation was served from
/// before that conversation commits. From the second turn on, a turn shares less with the last entry than that
/// entry's ghost anchor, as a re-rendered 512-token answer does. The recent target before the round of five, and
/// which of the five stay findable for their next turn.
fn testArcBurstServed() !ArcBurstTurns {
    const s = mlx.gpuStream();
    const a = testing.allocator;
    const budget = blk: {
        var probe = HotPrefixCache.initWithMem(a, 1, 0);
        defer probe.deinit();
        var ids: [6909]u32 = undefined;
        for (&ids, 0..) |*t, i| t.* = @intCast(i + 1);
        try testArcTurnCommit(&probe, s, &ids);
        break :blk (try testEntryFor(&probe, &ids)).kv_bytes * 49152 / ids.len;
    };
    var cache = HotPrefixCache.initWithMem(a, 32, budget);
    defer cache.deinit();

    for ([_]u32{ 227, 254 }, 0..) |len, k| {
        const ids = try a.alloc(u32, len);
        defer a.free(ids);
        for (ids, 0..) |*t, i| t.* = @intCast(9_000_000 + k * 10_000 + i);
        try testArcTurnCommit(&cache, s, ids);
    }

    const lookups = [4][8]u8{
        .{ 0, 1, 2, 3, 4, 5, 6, 7 },
        .{ 5, 2, 1, 7, 4, 6, 3, 0 },
        .{ 7, 3, 4, 5, 6, 1, 2, 0 },
        .{ 5, 2, 4, 6, 3, 0, 1, 7 },
    };
    const commits = [4][8]u8{
        .{ 0, 1, 2, 3, 4, 5, 6, 7 },
        .{ 1, 5, 7, 2, 4, 6, 3, 0 },
        .{ 5, 4, 6, 3, 7, 1, 2, 0 },
        .{ 6, 4, 2, 5, 3, 0, 1, 7 },
    };
    const sizes = [4]usize{ 4357, 4533, 4715, 4775 };
    var entries: [8]std.ArrayList(u32) = @splat(.empty);
    defer for (&entries) |*e| e.deinit(a);
    var prompts: [8]std.ArrayList(u32) = @splat(.empty);
    defer for (&prompts) |*p| p.deinit(a);
    for (0..4) |turn| {
        const gen: usize = if (turn == 0) 1 else 80;
        for (lookups[turn]) |c| {
            const entry = &entries[c];
            const prompt = &prompts[c];
            const fresh: u32 = @intCast(1_000_000 * (@as(usize, c) + 1) + 100_000 * turn);
            const keep = switch (turn) {
                0 => 0,
                1 => entry.items.len - 2,
                else => entry.items.len - 81,
            };
            prompt.clearRetainingCapacity();
            try prompt.appendSlice(a, entry.items[0..keep]);
            while (prompt.items.len < sizes[turn] - gen) try prompt.append(a, fresh + @as(u32, @intCast(prompt.items.len)));
            if (turn == 0) continue;
            var dst = try KVCache.init(a, 1);
            defer dst.deinit();
            var off: usize = 0;
            const hit = try cache.lookupAndRestore(&dst, &off, null, s, prompt.items, false, &.{}, null, null);
            try testing.expectEqual(keep, hit.matched);
        }
        for (commits[turn]) |c| {
            const entry = &entries[c];
            entry.clearRetainingCapacity();
            try entry.appendSlice(a, prompts[c].items);
            for (0..gen) |j| try entry.append(a, @intCast(1_000_000 * (@as(usize, c) + 1) + 100_000 * turn + 90_000 + j));
            try testArcTurnCommit(&cache, s, entry.items);
            try testing.expect(cache.residentBytes() <= cache.max_kv_bytes);
        }
    }
    const target = cache.arc_recent_target;

    var round: [5][6909]u32 = undefined;
    for (&round, 0..) |*ids, k| {
        for (ids, 0..) |*t, i| t.* = @intCast(20_000_000 + k * 100_000 + i);
        try testArcTurnCommit(&cache, s, ids);
        try testing.expect(cache.residentBytes() <= cache.max_kv_bytes);
    }
    var found: [5]bool = undefined;
    for (&found, &round) |*f, *ids| f.* = cache.peekMatchedTokens(ids[0 .. ids.len - 2], false, kv_quant.KVQuantConfig.dense, false) > ids.len / 2;
    return .{ .start = cache.arcStartTarget(), .target = target, .found = found };
}

test "prefix_cache ARC: a ghost met by a commit its lookup served is no miss, though the budget evicted the entry" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const r = try testArcBurstServed();
    try testing.expectEqual(r.start, r.target);
    try testing.expectEqual([5]bool{ true, true, true, true, true }, r.found);
}

/// The same burst through module snapshots, in MB: eight conversations whose prompt each turn extends, over four
/// turns, then a round of five new prompts. The budget evicts a conversation's older rungs, and its next turn meets
/// their ghosts while its newest rung is resident.
fn testArcModuleBurstTurns(cold_floor: bool) !ArcBurstTurns {
    var fake: ModuleFake = .{ .text_key = 7 };
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const dense = kv_quant.KVQuantConfig.dense;
    var ids: [8][512]u32 = undefined;
    var snaps: [8][4]ModuleFake.Snap = undefined;
    var round: [5][321]u32 = undefined;
    var round_snaps: [5]ModuleFake.Snap = undefined;
    var cache = HotPrefixCache.initWithMem(testing.allocator, 32, 49152);
    defer cache.deinit();
    if (!cold_floor) cache.arc_cold_floor = null;
    for (&ids, 0..) |*conv, c| {
        for (conv, 0..) |*t, i| t.* = @intCast(1_000_000 * (c + 1) + i);
    }
    for (0..4) |turn| for (&ids, &snaps) |*conv, *turns| {
        const prompt = conv[0 .. 320 + 64 * turn];
        if (turn > 0) {
            const hit = cache.findModuleMatch(binding, prompt, false, &.{}, null, dense) orelse return error.TestExpectedHit;
            try testing.expectEqual(prompt.len - 64, cache.restoreModule(binding, hit.entry_id, 0));
        }
        turns[turn] = .{ .owner = &fake, .ids = prompt, .key = 7, .bytes = 4357 + 176 * turn };
        _ = try turns[turn].put(&cache, binding, &.{});
        try testing.expect(cache.residentBytes() <= 49152);
    };
    const target = cache.arc_recent_target;
    for (&round, &round_snaps, 0..) |*prompt, *snap, k| {
        for (prompt, 0..) |*t, i| t.* = @intCast(20_000_000 + k * 100_000 + i);
        snap.* = .{ .owner = &fake, .ids = prompt[0..320], .key = 7, .bytes = 6909 };
        _ = try snap.put(&cache, binding, &.{});
        try testing.expect(cache.residentBytes() <= 49152);
    }
    var found: [5]bool = undefined;
    for (&found, &round) |*f, *prompt| f.* = cache.findModuleMatch(binding, prompt, false, &.{}, null, dense) != null;
    return .{ .start = cache.arcStartTarget(), .target = target, .found = found };
}

test "prefix_cache ARC: a module ghost whose conversation is resident in a newer rung does not move the recent target" {
    const r = try testArcModuleBurstTurns(true);
    try testing.expectEqual(r.start, r.target);
    try testing.expectEqual([5]bool{ true, true, true, true, true }, r.found);
    try testing.expectEqual([5]bool{ false, true, true, true, true }, (try testArcModuleBurstTurns(false)).found);
}

/// The module burst with each round's restores and commits in the orders of the token burst above, each turn 800 MB
/// larger so every round outgrows the budget: a commit's eviction can take the rung another conversation was restored
/// from before that conversation commits.
fn testArcModuleBurstServed() !ArcBurstTurns {
    var fake: ModuleFake = .{ .text_key = 7 };
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const dense = kv_quant.KVQuantConfig.dense;
    var ids: [8][512]u32 = undefined;
    var snaps: [8][4]ModuleFake.Snap = undefined;
    var round: [5][321]u32 = undefined;
    var round_snaps: [5]ModuleFake.Snap = undefined;
    var cache = HotPrefixCache.initWithMem(testing.allocator, 32, 49152);
    defer cache.deinit();
    for (&ids, 0..) |*conv, c| {
        for (conv, 0..) |*t, i| t.* = @intCast(1_000_000 * (c + 1) + i);
    }
    const lookups = [4][8]u8{
        .{ 0, 1, 2, 3, 4, 5, 6, 7 },
        .{ 5, 2, 1, 7, 4, 6, 3, 0 },
        .{ 7, 3, 4, 5, 6, 1, 2, 0 },
        .{ 5, 2, 4, 6, 3, 0, 1, 7 },
    };
    const commits = [4][8]u8{
        .{ 0, 1, 2, 3, 4, 5, 6, 7 },
        .{ 1, 5, 7, 2, 4, 6, 3, 0 },
        .{ 5, 4, 6, 3, 7, 1, 2, 0 },
        .{ 6, 4, 2, 5, 3, 0, 1, 7 },
    };
    for (0..4) |turn| {
        if (turn > 0) for (lookups[turn]) |c| {
            const prompt = ids[c][0 .. 320 + 64 * turn];
            const hit = cache.findModuleMatch(binding, prompt, false, &.{}, null, dense) orelse return error.TestExpectedHit;
            try testing.expectEqual(prompt.len - 64, cache.restoreModule(binding, hit.entry_id, 0));
        };
        for (commits[turn]) |c| {
            snaps[c][turn] = .{ .owner = &fake, .ids = ids[c][0 .. 320 + 64 * turn], .key = 7, .bytes = 4357 + 800 * turn };
            _ = try snaps[c][turn].put(&cache, binding, &.{});
            try testing.expect(cache.residentBytes() <= 49152);
        }
    }
    const target = cache.arc_recent_target;
    for (&round, &round_snaps, 0..) |*prompt, *snap, k| {
        for (prompt, 0..) |*t, i| t.* = @intCast(20_000_000 + k * 100_000 + i);
        snap.* = .{ .owner = &fake, .ids = prompt[0..320], .key = 7, .bytes = 6909 };
        _ = try snap.put(&cache, binding, &.{});
        try testing.expect(cache.residentBytes() <= 49152);
    }
    var found: [5]bool = undefined;
    for (&found, &round) |*f, *prompt| f.* = cache.findModuleMatch(binding, prompt, false, &.{}, null, dense) != null;
    return .{ .start = cache.arcStartTarget(), .target = target, .found = found };
}

test "prefix_cache ARC: a module ghost met by a commit its restore served is no miss, though the budget evicted the rung" {
    const r = try testArcModuleBurstServed();
    try testing.expectEqual(r.start, r.target);
    try testing.expectEqual([5]bool{ true, true, true, true, true }, r.found);
}

test "prefix_cache ARC protects a growing native prefix from its own capacity eviction" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const tokens = testThreeSessions();
    var small = try KVCache.init(testing.allocator, 1);
    defer small.deinit();
    try testFillCache(&small, s, 1, 64);
    var grown = try KVCache.init(testing.allocator, 1);
    defer grown.deinit();
    try testFillCache(&grown, s, 1, 400);
    var small_snap = try small.snapshot();
    defer small_snap.deinit();
    var grown_snap = try grown.snapshot();
    defer grown_snap.deinit();
    const budget = @max(HotPrefixCache.snapshotBytes(&small_snap) * 2, HotPrefixCache.snapshotBytes(&grown_snap));

    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, budget);
    defer hc.deinit();
    for (&tokens) |*ids| _ = try hc.commit(&small, ids[0..64], false);
    _ = try hc.commit(&small, tokens[0][0..64], false);
    try testing.expectEqual(@as(usize, 2), hc.entryCount());

    const status = try hc.commit(&grown, tokens[0][0..400], false);
    try testing.expectEqual(@as(usize, 400), status.ok);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expectEqualSlices(u32, tokens[0][0..400], hc.entries.items[0].tokens);
    try testing.expect(hc.residentBytes() <= budget);
}

test "prefix_cache ARC readmits a native ghost through a resident shorter prefix" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const tokens = testThreeSessions();
    var source = try KVCache.init(testing.allocator, 1);
    defer source.deinit();
    try testFillCache(&source, s, 1, 64);

    var hc = HotPrefixCache.init(testing.allocator, 2);
    defer hc.deinit();
    hc.arc_recent_target = 0;
    for (&tokens) |*ids| _ = try hc.commit(&source, ids[0..64], false);
    _ = try hc.commit(&source, tokens[0][0..32], false);
    _ = try hc.commit(&source, tokens[0][0..64], false);
    try testing.expectEqual(@as(u64, 1), hc.arc_recent_target);
    const key = boundary_mod.id(0, tokens[0][0..64], &.{}, false, source.config);
    for (hc.arc_ghosts.items) |ghost| try testing.expect(ghost.key.boundary != key);
}

fn testArcTouch(hc: *HotPrefixCache, s: mlx.mlx_stream, ids: []const u32) !void {
    var restored = try KVCache.init(testing.allocator, 1);
    defer restored.deinit();
    var offset: usize = 0;
    const hit = try hc.lookupAndRestore(&restored, &offset, null, s, ids, false, &.{}, null, null);
    try testing.expectEqual(ids.len - 1, hit.matched);
}

test "prefix_cache ARC adapts to both native ghost lists" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var source = try KVCache.init(testing.allocator, 1);
    defer source.deinit();
    try testFillCache(&source, s, 1, 64);
    var ids: [5][64]u32 = undefined;
    for (&ids, 0..) |*tokens, i| @memset(tokens, @intCast(i + 1));

    var hc = HotPrefixCache.init(testing.allocator, 2);
    defer hc.deinit();
    _ = try hc.commit(&source, &ids[0], false);
    try testArcTouch(&hc, s, &ids[0]);
    for ([_]usize{ 1, 2, 1, 0 }, 1..) |i, step| {
        _ = try hc.commit(&source, &ids[i], false);
        if (step == 3) _ = try testEntryFor(&hc, &ids[2]);
    }
    for (ids[3..]) |*tokens| _ = try hc.commit(&source, tokens, false);
    _ = try testEntryFor(&hc, &ids[0]);
    try testing.expectError(error.EntryGone, testEntryFor(&hc, &ids[3]));
}

test "prefix_cache ARC readmits growing multi-turn sessions via prefix-anchored ghosts under one-shot scans" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = testing.allocator;
    const n_sessions = 4;
    const base_len = 512;
    const turn_grow = 32;
    const oneshot_len = 640;
    const rounds = 6;

    // 1 layer KV cache: measure exact KV bytes at final session length and one-shot length so the
    // budget holds all 4 sessions plus 1 one-shot (cannot hold 4 sessions + 2 one-shots).
    var probe = try KVCache.init(alloc, 1);
    defer probe.deinit();
    try testFillCache(&probe, s, 1, base_len + turn_grow * rounds);
    var probe_snap = try probe.snapshot();
    defer probe_snap.deinit();
    const bytes_per_sess = HotPrefixCache.snapshotBytes(&probe_snap);
    var probe_os = try KVCache.init(alloc, 1);
    defer probe_os.deinit();
    try testFillCache(&probe_os, s, 1, oneshot_len);
    var probe_os_snap = try probe_os.snapshot();
    defer probe_os_snap.deinit();
    const bytes_per_os = HotPrefixCache.snapshotBytes(&probe_os_snap);
    const budget = bytes_per_sess * 4 + bytes_per_os;

    var sess_toks: [n_sessions][base_len + turn_grow * rounds]u32 = undefined;
    for (0..n_sessions) |si| {
        for (0..sess_toks[si].len) |j| {
            // Shared 20-token chat template preamble, then session-distinct body.
            sess_toks[si][j] = if (j < 20) @intCast(j + 1) else @intCast(10_000 + si * 100_000 + j);
        }
    }
    var os_toks: [oneshot_len]u32 = undefined;

    var shares: [2]f64 = .{ 0.0, 0.0 };
    for ([_]bool{ true, false }, 0..) |lru_only, arm| {
        var hc = HotPrefixCache.init(alloc, 64);
        defer hc.deinit();
        hc.max_kv_bytes = budget;
        hc.ssd_first = lru_only;

        var matched_toks: u64 = 0;
        var prompt_toks: u64 = 0;
        var os_seq: u32 = 1;
        for (0..rounds) |rd| {
            const cur_len = base_len + rd * turn_grow;
            for (0..n_sessions) |si| {
                const toks = sess_toks[si][0..cur_len];
                var restored = try KVCache.init(alloc, 1);
                defer restored.deinit();
                var off: usize = 0;
                const hit = try hc.lookupAndRestore(&restored, &off, null, s, toks, false, &.{}, null, null);
                if (rd >= 1) {
                    matched_toks += hit.matched;
                    prompt_toks += cur_len;
                }
                var full = try KVCache.init(alloc, 1);
                defer full.deinit();
                try testFillCache(&full, s, 1, @intCast(cur_len));
                _ = try hc.commit(&full, toks, false);

                // Interleaved fresh one-shot prompt after every session turn.
                for (0..oneshot_len) |j| {
                    os_toks[j] = if (j < 20) @intCast(j + 1) else @intCast(900_000 + os_seq * 10_000 + j);
                }
                os_seq += 1;
                var os_cache = try KVCache.init(alloc, 1);
                defer os_cache.deinit();
                try testFillCache(&os_cache, s, 1, oneshot_len);
                _ = try hc.commit(&os_cache, &os_toks, false);
            }
        }
        shares[arm] = @as(f64, @floatFromInt(matched_toks)) / @as(f64, @floatFromInt(prompt_toks));
    }
    // LRU thrashes under interleaved scans; prefix-anchored ARC readmits the 4 sessions to .frequent and protects them.
    if (!(shares[1] > shares[0] + 0.30 and shares[1] > 0.55)) {
        std.debug.print("ARC-SCAN lru={d:.3} arc={d:.3}\n", .{ shares[0], shares[1] });
        return error.TestUnexpectedResult;
    }
}

test "prefix_cache ARC leaves admission and SSD-first capacity eviction in LRU order" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ids = testThreeSessions();
    var source = try KVCache.init(testing.allocator, 1);
    defer source.deinit();
    try testFillCache(&source, s, 1, 64);
    const Fits = struct {
        fn call(ctx: ?*anyopaque) bool {
            const hc: *HotPrefixCache = @ptrCast(@alignCast(ctx.?));
            return hc.entryCount() == 1;
        }
    };

    for ([_]bool{ false, true }) |ssd_first| {
        var hc = HotPrefixCache.init(testing.allocator, 2);
        defer hc.deinit();
        hc.ssd_first = ssd_first;
        _ = try hc.commit(&source, ids[0][0..64], false);
        try testArcTouch(&hc, s, ids[0][0..64]);
        _ = try hc.commit(&source, ids[1][0..64], false);
        if (ssd_first) {
            _ = try hc.commit(&source, ids[2][0..64], false);
        } else {
            const rep = hc.evictLruToAdmit(64, &hc, Fits.call, false);
            try testing.expect(rep.admitted);
        }
        try testing.expectError(error.EntryGone, testEntryFor(&hc, ids[0][0..64]));
        _ = try testEntryFor(&hc, ids[1][0..64]);
    }
}

test "prefix_cache ARC leaves native writes at the LRU eviction boundary" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ids = testThreeSessions();
    var source = try KVCache.init(testing.allocator, 1);
    defer source.deinit();
    try testFillCache(&source, s, 1, 600);

    for ([_]bool{ false, true }) |lru_dirty| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var path: [512]u8 = undefined;
        const base = path[0..try tmp.dir.realPath(testing.io, &path)];
        var hc = HotPrefixCache.init(testing.allocator, 2);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, testing.io, base, "arc-eviction", 0, 128);
        defer hc.deinit();

        _ = try hc.commit(&source, &ids[0], false);
        try testArcTouch(&hc, s, &ids[0]);
        if (!lru_dirty) hc.flushPendingDisk(s);
        _ = try hc.commit(&source, &ids[1], false);
        if (lru_dirty) hc.flushPendingDisk(s);
        hc.native_quiet_ms = 60_000;

        const dirty = &ids[@intFromBool(!lru_dirty)];
        try testing.expect(!testWholeOnDisk(&hc.disk.?, &source, dirty));
        _ = try hc.commit(&source, &ids[2], false);
        try testing.expectEqual(lru_dirty, testWholeOnDisk(&hc.disk.?, &source, dirty));
        try testing.expectError(error.EntryGone, testEntryFor(&hc, &ids[0]));
        _ = try testEntryFor(&hc, &ids[1]);

        var now: i64 = 0;
        const tally = shutdownPersist(&.{.{ .hc = &hc, .s = s }}, TestStepClock{ .now = &now, .step = 0 }, 1_000_000);
        try testing.expectEqual(@as(u32, if (lru_dirty) 1 else 2), tally.written);
        for (&ids) |*tokens| try testing.expect(testWholeOnDisk(&hc.disk.?, &source, tokens));
    }
}

test "prefix_cache ARC lets an LRU eviction uncover a native record owed to SSD" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const ids = testThreeSessions();
    var covering = ids[0];
    @memcpy(covering[0..500], ids[1][0..500]);
    var source = try KVCache.init(testing.allocator, 1);
    defer source.deinit();
    try testFillCache(&source, s, 1, 600);
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path: [512]u8 = undefined;
    const base = path[0..try tmp.dir.realPath(testing.io, &path)];
    var hc = HotPrefixCache.init(testing.allocator, 3);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, testing.io, base, "arc-uncover", 0, 128);
    defer hc.deinit();

    _ = try hc.commit(&source, &ids[1], false);
    _ = try hc.commitWithMediaState(&source, &covering, false, &.{}, 1, null, null, null, covering.len, null);
    try testArcTouch(&hc, s, &covering);
    hc.flushPendingDisk(s);
    _ = try hc.commitWithMediaState(&source, &ids[0], false, &.{}, 1, null, null, null, ids[0].len, null);
    hc.flushPendingDisk(s);
    hc.native_quiet_ms = 60_000;
    try testing.expect(!testWholeOnDisk(&hc.disk.?, &source, &ids[1]));

    _ = try hc.commitWithMediaState(&source, &ids[2], false, &.{}, 1, null, null, null, ids[2].len, null);
    var now: i64 = 0;
    const tally = shutdownPersist(&.{.{ .hc = &hc, .s = s }}, TestStepClock{ .now = &now, .step = 0 }, 1_000_000);
    try testing.expectEqual(@as(u32, 2), tally.written);
    try testing.expect(testWholeOnDisk(&hc.disk.?, &source, &ids[1]));
}

test "prefix_cache ARC preserves the native quiet flush when a clean entry covers an owed turn" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path: [512]u8 = undefined;
    const base = path[0..try tmp.dir.realPath(testing.io, &path)];

    const unrelated = testThreeSessions();
    var covering: [800]u32 = undefined;
    for (&covering, 0..) |*t, i| t.* = @intCast(400_000 + i);
    var owed = unrelated[1][0..512].*;
    @memcpy(owed[0..400], covering[0..400]);

    var source = try KVCache.init(testing.allocator, 1);
    defer source.deinit();
    try testFillCache(&source, s, 1, covering.len);

    {
        var hc = HotPrefixCache.init(testing.allocator, 3);
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, testing.io, base, "arc-native", 0, 128);
        defer hc.deinit();
        var restored = try KVCache.init(testing.allocator, 1);
        defer restored.deinit();
        var offset: usize = 0;

        _ = try hc.commit(&source, &unrelated[0], false);
        const reused = try hc.lookupAndRestore(&restored, &offset, null, s, &unrelated[0], false, &.{}, null, null);
        try testing.expectEqual(@as(usize, 599), reused.matched);
        hc.flushPendingDisk(s);
        _ = try hc.commit(&source, &covering, false);
        hc.flushPendingDisk(s);
        try testing.expectEqual(@as(usize, 2), hc.disk.?.entryCount());

        hc.native_quiet_ms = 60_000;
        _ = try hc.commit(&source, &owed, false);
        const partial = try hc.lookupAndRestore(&restored, &offset, null, s, covering[0..500], false, &.{}, null, null);
        try testing.expectEqual(@as(usize, 499), partial.matched);
        _ = try hc.commit(&source, &unrelated[2], false);

        var now: i64 = 0;
        const tally = shutdownPersist(&.{.{ .hc = &hc, .s = s }}, TestStepClock{ .now = &now, .step = 0 }, 1_000_000);
        try testing.expectEqual(@as(u32, 1), tally.written);
        try testing.expect(!hc.diskOwed());
    }

    var reopened = try kv_disk_cache.DiskTier.init(testing.allocator, testing.io, base, "arc-native", 0, 128);
    defer reopened.deinit();
    try testing.expectEqual(@as(usize, 3), reopened.entryCount());
    for ([_][]const u32{ &unrelated[0], &covering, &unrelated[2] }) |ids| {
        try testing.expect(testWholeOnDisk(&reopened, &source, ids));
    }
}

test "a module tip is written once it has gone quiet, not after every turn; a shutdown writes it at once" {
    // Bar: the idle flush leaves a tip alone inside its quiet period, lands it after, and a shutdown does not wait.
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 4);
    defer hc.deinit();
    hc.module_quiet_ms = 60_000;
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    const ids = ModuleDiskTest.ids(7);
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try snap.put(&hc, binding, &.{});
    try testing.expectEqual(FlushResult.quiet, hc.flushOwedSlice(cpu));
    try testing.expect(hc.disk.?.pending_module == null);
    try testing.expectEqual(@as(u64, 0), hc.disk.?.bytes_persisted);
    try testing.expectEqual(@as(u32, 0), hc.moduleCommittedCount());
    hc.entries.items[0].touched_ms -= 60_001;
    try ModuleDiskTest.finish(&hc, cpu);
    try testing.expectEqual(@as(u32, 1), hc.moduleCommittedCount());

    // A second conversation's fresh tip: quiet for the idle flush, written by the shutdown.
    const other = ModuleDiskTest.ids(9000);
    var snap2 = ModuleDiskTest.snap(&fake, other[0..512]);
    _ = try snap2.put(&hc, binding, &.{});
    try testing.expectEqual(FlushResult.quiet, hc.flushOwedSlice(cpu));
    var now: i64 = 0;
    const tally = shutdownPersist(&.{.{ .hc = &hc, .s = cpu }}, TestStepClock{ .now = &now, .step = 0 }, 1_000_000);
    try testing.expectEqual(@as(u32, 1), tally.written);
    try testing.expectEqual(@as(u64, 0), hc.module_export_losses_total);
}

test "a turn's commit drops the unwritten export of the state it supersedes" {
    // Bar: only a conversation's latest state is owed to the SSD; the one a new turn extends is neither written
    // nor counted as a loss, and thinning its ladder parks nothing.
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 16);
    defer hc.deinit();
    hc.module_quiet_ms = 60_000;
    var ids: [517]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = 7 + @as(u32, @intCast(i));
    var snaps: [6]ModuleFake.Snap = undefined;
    for (&snaps, 0..) |*sn, i| {
        sn.* = ModuleDiskTest.snap(&fake, ids[0 .. 512 + i]);
        _ = try sn.put(&hc, binding, &.{});
    }
    var owed: usize = 0;
    for (hc.entries.items) |*e| {
        if (!e.disk_dirty) continue;
        owed += 1;
        try testing.expectEqual(@as(usize, 517), e.tokens.len);
    }
    try testing.expectEqual(@as(usize, 1), owed);
    try testing.expect(hc.pending_disk == null and hc.finishing_disk == null);
    try testing.expectEqual(@as(u64, 0), hc.disk.?.bytes_persisted);
    try testing.expectEqual(@as(u64, 0), hc.module_export_losses_total);
}

test "a module snapshot over the byte budget is held for the SSD tier: served from RAM until it is written, from disk after" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 4);
    defer hc.deinit();
    hc.max_kv_bytes = 3 << 20;
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    const ids = ModuleDiskTest.ids(7);
    var small = ModuleDiskTest.snap(&fake, ids[0..512]);
    small.bytes = 1 << 20;
    _ = try small.put(&hc, binding, &.{});

    // Over the budget: it takes the cache whole, is billed (admission sees it) and the next turn restores it.
    var huge = ModuleDiskTest.snap(&fake, &ids);
    huge.bytes = 4 << 20;
    try testing.expectEqual(@as(usize, 513), (try huge.put(&hc, binding, &.{})).ok.n);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expectEqual(@as(u64, 4 << 20), hc.residentBytes());
    var longer: [520]u32 = undefined;
    for (&longer, 0..) |*id, i| id.* = 7 + @as(u32, @intCast(i));
    const ram = hc.findModuleMatch(binding, &longer, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
    try testing.expectEqual(.ram, ram.source);
    try testing.expectEqual(@as(usize, 513), ram.n);

    // Once the writer has it the RAM copy goes, and the SSD tier serves the same prefix.
    try ModuleDiskTest.finish(&hc, cpu);
    _ = hc.flushOwedSlice(cpu);
    try testing.expectEqual(@as(usize, 0), hc.entryCount());
    try testing.expectEqual(@as(u64, 0), hc.residentBytes());
    const disk = hc.findModuleMatch(binding, &longer, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
    try testing.expectEqual(.disk, disk.source);
    try testing.expectEqual(@as(usize, 513), disk.n);
    try testing.expectEqual(@as(u64, 0), hc.module_export_losses_total);

    // Under the tier's persist floor there is nowhere to hold it for: declined, as without a tier.
    var stub = ModuleDiskTest.snap(&fake, ids[0..8]);
    stub.bytes = 4 << 20;
    try testing.expectEqual(ModuleCommitStatus.declined, try stub.put(&hc, binding, &.{}));
    try testing.expectEqual(@as(usize, 0), hc.entryCount());
}

test "under-floor module commits remain RAM-only" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 2);
    defer hc.deinit();
    try testing.expectEqual(ModuleCommitStatus.declined, try hc.commitModule(binding, null, &.{ 1, 2 }, 3, &.{}, false, kv_quant.KVQuantConfig.dense, 0, 0));
    var snap = ModuleDiskTest.snap(&fake, &.{ 1, 2 });
    try testing.expectEqual(@as(usize, 2), (try snap.put(&hc, binding, &.{})).ok.n);
    try testing.expectEqual(@as(usize, 0), fake.exports);
    try testing.expectEqual(@as(usize, 0), hc.disk.?.entryCount());
    const hit = hc.findModuleMatch(binding, &.{ 1, 2, 3 }, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
    try testing.expectEqual(.ram, hit.source);
    try testing.expectEqual(@as(usize, 2), hc.restoreModule(binding, hit.entry_id, 0));
    try testing.expectEqual(@as(u64, 0), hc.module_export_losses_total);
}

test "module registration OOM preserves RAM" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 2);
    defer hc.deinit();
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    hc.disk.?.allocator = failing.allocator();
    const ids = ModuleDiskTest.ids(7);
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    const result = try snap.put(&hc, binding, &.{});
    hc.disk.?.allocator = testing.allocator;
    try testing.expectEqual(@as(usize, 512), result.ok.n);
    try testing.expect(failing.has_induced_failure);
    try testing.expectEqual(@as(usize, 0), snap.frees);
    try testing.expectEqual(@as(usize, 0), hc.disk.?.entryCount());
    const hit = hc.findModuleMatch(binding, &ids, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
    try testing.expectEqual(@as(usize, 512), hc.restoreModule(binding, hit.entry_id, 0));
    try testing.expectEqual(@as(u64, 0), hc.module_export_losses_total);
}

test "a count eviction preserves the evicted tip's export; a state its own conversation supersedes is not written" {
    for ([_]bool{ false, true }) |replacement| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var fake: ModuleFake = .{};
        var bound: plugin_driver.Bound = undefined;
        var xfm: transformer_mod.Transformer = undefined;
        const binding = fake.bind(&bound, &xfm);
        var hc = try ModuleDiskTest.init(&tmp, 1);
        defer hc.deinit();
        const ids = ModuleDiskTest.ids(7);
        const other = ModuleDiskTest.ids(1000);
        var old = ModuleDiskTest.snap(&fake, ids[0..512]);
        var next = ModuleDiskTest.snap(&fake, if (replacement) &ids else other[0..512]);
        _ = try old.put(&hc, binding, &.{});
        const disk_id = hc.entries.items[0].module.?.disk_id.?;
        const cpu = mlx.weightLoadStream();
        defer _ = mlx.mlx_stream_free(cpu);
        _ = hc.flushOwedSlice(cpu);
        _ = try next.put(&hc, binding, &.{});
        try testing.expectEqual(@as(usize, 1), hc.entryCount());
        // Another conversation's tip is parked until its record lands; a superseded state is freed at once.
        try testing.expectEqual(@as(usize, if (replacement) 1 else 0), old.frees);
        try testing.expectEqual(@as(u64, if (replacement) 40 else 80), hc.residentBytes());
        try testing.expectEqual(@as(u64, 40), hc.current_kv_bytes);
        try testing.expectEqual(@as(u64, if (replacement) 0 else 40), hc.reclaimableBytes());
        try ModuleDiskTest.finish(&hc, cpu);
        try testing.expectEqual(!replacement, hc.disk.?.entryWholeOnDisk(disk_id));
        try testing.expect(hc.disk.?.entryWholeOnDisk(hc.entries.items[0].module.?.disk_id.?));
        try testing.expectEqual(@as(usize, 1), old.frees);
        try testing.expectEqual(@as(u64, 40), hc.residentBytes());
        try testing.expectEqual(@as(u64, 0), hc.module_export_losses_total);
    }
}

test "full holders cancel the evicted module export" {
    for ([_]bool{ false, true }) |replacement| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var fake: ModuleFake = .{};
        var bound: plugin_driver.Bound = undefined;
        var xfm: transformer_mod.Transformer = undefined;
        const binding = fake.bind(&bound, &xfm);
        var hc = try ModuleDiskTest.init(&tmp, 1);
        defer hc.deinit();
        const ids = [_][513]u32{ ModuleDiskTest.ids(7), ModuleDiskTest.ids(1000), ModuleDiskTest.ids(2000), ModuleDiskTest.ids(3000) };
        var snaps: [4]ModuleFake.Snap = undefined;
        var disk_ids: [3]u64 = undefined;
        for (&snaps, 0..) |*snap, i| {
            const tokens: []const u32 = if (i == 3 and replacement) &ids[2] else ids[i][0..512];
            snap.* = ModuleDiskTest.snap(&fake, tokens);
            _ = try snap.put(&hc, binding, &.{});
            if (i < 3) disk_ids[i] = hc.entries.items[0].module.?.disk_id.?;
        }
        try testing.expectEqual(@as(usize, 0), snaps[0].frees);
        try testing.expectEqual(@as(usize, 0), snaps[1].frees);
        try testing.expectEqual(@as(usize, 1), snaps[2].frees);
        try testing.expect(!hc.disk.?.entryWholeOnDisk(disk_ids[2]));
        // With both holders full another conversation's tip is lost; a superseded state was never owed.
        try testing.expectEqual(@as(u64, if (replacement) 0 else 1), hc.module_export_losses_total);
        const cpu = mlx.weightLoadStream();
        defer _ = mlx.mlx_stream_free(cpu);
        try ModuleDiskTest.finish(&hc, cpu);
        for (disk_ids[0..2]) |id| try testing.expect(hc.disk.?.entryWholeOnDisk(id));
    }
}

test "module failures preserve ownership and error latches" {
    defer mlx.dropLatchedErrorUnless(false);
    const Case = enum { export_arrays, existing_error, allocation, submit };
    for ([_]Case{ .export_arrays, .existing_error, .allocation, .submit }) |case| {
        mlx.dropLatchedErrorUnless(false);
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var fake: ModuleFake = .{};
        var bound: plugin_driver.Bound = undefined;
        var xfm: transformer_mod.Transformer = undefined;
        const binding = fake.bind(&bound, &xfm);
        var hc = try ModuleDiskTest.init(&tmp, 1);
        defer hc.deinit();
        const ids = ModuleDiskTest.ids(7);
        var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
        _ = try snap.put(&hc, binding, &.{});
        const id = hc.entries.items[0].module.?.disk_id.?;
        // An under-floor commit evicts it by count, moving its export into a holder.
        var under_floor = ModuleDiskTest.snap(&fake, &.{ 1, 2 });
        _ = try under_floor.put(&hc, binding, &.{});
        const cpu = mlx.weightLoadStream();
        defer _ = mlx.mlx_stream_free(cpu);
        _ = hc.flushOwedSlice(cpu);
        hc.disk.?.drainWriter();
        _ = hc.flushOwedSlice(cpu);
        hc.disk.?.drainWriter();
        var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
        switch (case) {
            .export_arrays, .existing_error => fake.fail_export = true,
            .allocation => hc.disk.?.allocator = failing.allocator(),
            .submit => hc.disk.?.writer.?.injectFailure("m000.", .submit),
        }
        if (case == .existing_error) mlx.latchErrorForTest("module export pre-existing failure");
        _ = hc.flushOwedSlice(cpu);
        hc.disk.?.allocator = testing.allocator;
        try testing.expectEqual(case == .existing_error, mlx.errorPending());
        try testing.expect(!hc.disk_dirty);
        try testing.expectEqual(@as(usize, 1), snap.frees);
        try testing.expectEqual(.failed, hc.disk.?.moduleState(id).?);
        try testing.expectEqual(@as(u64, 1), hc.module_export_losses_total);
    }
}

test "module lookup ranks disk boundaries and prefers RAM ties" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 2);
    defer hc.deinit();
    const ids = ModuleDiskTest.ids(7);
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try snap.put(&hc, binding, &.{});
    const id = hc.entries.items[0].module.?.disk_id.?;
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    try ModuleDiskTest.finish(&hc, cpu);
    const ram = hc.findModuleMatch(binding, &ids, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
    try testing.expectEqual(.ram, ram.source);
    hc.evictAt(0, "test: drop the RAM copy");
    const disk = hc.findModuleMatch(binding, &ids, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
    try testing.expectEqual(.disk, disk.source);
    try testing.expectEqual(id, disk.disk_id);
    try testing.expectEqual(@as(usize, 512), disk.n);
    try testing.expect(hc.findModuleMatch(binding, ids[0..512], false, &.{}, null, kv_quant.KVQuantConfig.dense) == null);
    try testing.expect(hc.findModuleMatch(binding, &ids, true, &.{}, null, kv_quant.KVQuantConfig.dense) == null);
    try testing.expect(hc.findModuleMatch(binding, &ids, false, &.{}, null, kv_quant.KVQuantConfig.affine(4)) == null);
    fake.fail_key_at = 512;
    try testing.expect(hc.findModuleMatch(binding, &ids, false, &.{}, null, kv_quant.KVQuantConfig.dense) == null);
    try testing.expect(!mlx.errorPending());
    fake.fail_key_at = 0;
    var short = ModuleDiskTest.snap(&fake, ids[0..2]);
    _ = try short.put(&hc, binding, &.{});
    const longer = hc.findModuleMatch(binding, &ids, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
    try testing.expectEqual(.disk, longer.source);
    try testing.expectEqual(id, longer.disk_id);
    try testing.expectEqual(snap.key, longer.prefix_key);
}

test "invalidation retires queued module exports" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 1);
    defer hc.deinit();
    const ids = ModuleDiskTest.ids(7);
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try snap.put(&hc, binding, &.{});
    const hit = hc.findModuleMatch(binding, &ids, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
    _ = hc.restoreModule(binding, hit.entry_id, 0);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    hc.disk.?.writer.?.setPaused(true);
    _ = hc.flushOwedSlice(cpu);
    try testing.expect(hc.stagedHostBytes() > 0);
    hc.invalidateAll("test invalidation");
    try testing.expectEqual(@as(usize, 1), snap.frees);
    try testing.expectEqual(@as(u64, 0), hc.residentBytes());
    try testing.expectEqual(@as(u64, 0), hc.stagedHostBytes());
    try testing.expectEqual(@as(u64, 1), hc.module_export_losses_total);
    hc.disk.?.writer.?.setPaused(false);
    hc.disk.?.drainWriter();
    try testing.expect(hc.findModuleMatch(binding, &ids, false, &.{}, null, kv_quant.KVQuantConfig.dense) == null);
    hc.invalidateAll("again");
    try testing.expectEqual(@as(u64, 1), hc.module_export_losses_total);
}

test "a dropped module boundary leaves no SSD record, written or still owed, in RAM or evicted" {
    for ([_][2]bool{ .{ false, false }, .{ true, false }, .{ false, true }, .{ true, true } }) |case| {
        const written, const evicted = case;
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var fake: ModuleFake = .{};
        var bound: plugin_driver.Bound = undefined;
        var xfm: transformer_mod.Transformer = undefined;
        const binding = fake.bind(&bound, &xfm);
        var hc = try ModuleDiskTest.init(&tmp, 2);
        defer hc.deinit();
        const ids = ModuleDiskTest.ids(7);
        var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
        const put = (try snap.put(&hc, binding, &.{})).ok;
        const cpu = mlx.weightLoadStream();
        defer _ = mlx.mlx_stream_free(cpu);
        if (written) try ModuleDiskTest.finish(&hc, cpu);
        try testing.expectEqual(written, hc.disk.?.moduleState(put.disk_id.?).? == .committed);
        if (evicted) hc.evictAt(0, "test");
        hc.dropModuleBoundary(.{ .entry_id = put.entry_id, .disk_id = put.disk_id }, "test");
        try testing.expectEqual(@as(usize, 1), snap.frees);
        try ModuleDiskTest.finish(&hc, cpu);
        try testing.expect(hc.findModuleMatch(binding, &ids, false, &.{}, null, kv_quant.KVQuantConfig.dense) == null);
    }
}

test "expired shutdown starts no module files" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 1);
    defer hc.deinit();
    const ids = ModuleDiskTest.ids(7);
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try snap.put(&hc, binding, &.{});
    const id = hc.entries.items[0].module.?.disk_id.?;
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    var now: i64 = 0;
    const t = shutdownPersist(&.{.{ .hc = &hc, .s = cpu }}, TestStepClock{ .now = &now, .step = 1 }, 0);
    try testing.expectEqual(@as(u32, 0), t.written);
    try testing.expectEqual(@as(u32, 1), t.left_deadline);
    try testing.expectEqual(@as(u64, 0), hc.disk.?.bytes_persisted);
    try testing.expectEqual(@as(u64, 1), hc.module_export_losses_total);
    try testing.expectEqual(.cancelled, hc.disk.?.moduleState(id).?);
    try testing.expect(!hc.disk_dirty);
}

test "shutdown stops after one overdue module file" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 1);
    defer hc.deinit();
    const ids = ModuleDiskTest.ids(7);
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try snap.put(&hc, binding, &.{});
    hc.disk.?.writer.?.setPaused(true);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    var now: i64 = 0;
    const t = shutdownPersist(&.{.{ .hc = &hc, .s = cpu }}, TestStepClock{ .now = &now, .step = 10 }, 15);
    try testing.expectEqual(@as(u32, 0), t.written);
    try testing.expectEqual(@as(u32, 1), t.left_deadline);
    try testing.expectEqual(@as(u64, 512 * 4), hc.disk.?.bytes_persisted);
    try testing.expectEqual(@as(u64, 1), hc.module_export_losses_total);
    try testing.expect(!hc.disk_dirty);
    hc.disk.?.writer.?.setPaused(false);
}

test "busy module slices retain blob and cursor" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 1);
    defer hc.deinit();
    const ids = ModuleDiskTest.ids(7);
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try snap.put(&hc, binding, &.{});
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    const w = hc.disk.?.writer.?;
    w.setPaused(true);
    w.permit_bytes = 1;
    try testing.expectEqual(.progress, hc.flushOwedSlice(cpu));
    try testing.expectEqual(.busy, hc.flushOwedSlice(cpu));
    const blob = hc.disk.?.pending_module.?.bytes;
    const exports = fake.exports;
    const bill = hc.stagedHostBytes();
    try testing.expectEqual(.busy, hc.flushOwedSlice(cpu));
    try testing.expectEqual(blob.ptr, hc.disk.?.pending_module.?.bytes.ptr);
    try testing.expectEqual(exports, fake.exports);
    try testing.expectEqual(bill, hc.stagedHostBytes());
    try testing.expect(hc.disk_dirty);
    w.setPaused(false);
    hc.disk.?.drainWriter();
    w.permit_bytes = 1024 * 1024;
    try ModuleDiskTest.finish(&hc, cpu);
    try testing.expectEqual(@as(u64, 0), hc.module_export_losses_total);
}

test "busy module shutdown expires without fencing" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 1);
    defer hc.deinit();
    const ids = ModuleDiskTest.ids(7);
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try snap.put(&hc, binding, &.{});
    hc.disk.?.writer.?.setPaused(true);
    hc.disk.?.writer.?.permit_bytes = 1;
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    var now: i64 = 0;
    const t = shutdownPersist(&.{.{ .hc = &hc, .s = cpu }}, TestStepClock{ .now = &now, .step = 1 }, 12);
    // The writer runs in real time against this stepped clock: on a loaded machine the record lands before the
    // deadline. It is written, or it expired as one loss; never both, never neither.
    try testing.expectEqual(@as(u32, 1), t.written + t.left_deadline);
    try testing.expectEqual(@as(u64, t.left_deadline), hc.module_export_losses_total);
    // The shutdown drain unpauses the writer, so the one accepted file may still be in flight: expiry
    // fences only queued files and lets a started write finish. Nothing is left queued or unsent.
    try testing.expectEqual(@as(u64, 0), hc.disk.?.writer.?.queuedBytes());
    try testing.expect(hc.disk.?.pending_module == null);
    hc.disk.?.writer.?.drain();
    try testing.expectEqual(@as(u64, 0), hc.stagedHostBytes());
    hc.disk.?.writer.?.setPaused(false);
}

test "unload frees module snapshots before binding destruction" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 1);
    const ids = ModuleDiskTest.ids(7);
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try snap.put(&hc, binding, &.{});
    const hit = hc.findModuleMatch(binding, &ids, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
    _ = hc.restoreModule(binding, hit.entry_id, 0);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    hc.disk.?.writer.?.setPaused(true);
    _ = hc.flushOwedSlice(cpu);
    hc.deinit();
    fake.loaded = false;
    try testing.expectEqual(@as(usize, 1), snap.frees);
    try testing.expectEqual(@as(u64, 1), hc.module_export_losses_total);
    var reopened = try ModuleDiskTest.init(&tmp, 1);
    defer reopened.deinit();
    try testing.expectEqual(@as(usize, 0), reopened.disk.?.entryCount());
}

test "failed and cancelled requests keep the restored module entry and its export owed" {
    for ([_]bool{ false, true }) |cancelled| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var fake: ModuleFake = .{};
        var bound: plugin_driver.Bound = undefined;
        var xfm: transformer_mod.Transformer = undefined;
        const binding = fake.bind(&bound, &xfm);
        var hc = try ModuleDiskTest.init(&tmp, 1);
        defer hc.deinit();
        const ids = ModuleDiskTest.ids(7);
        var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
        _ = try snap.put(&hc, binding, &.{});
        const id = hc.entries.items[0].module.?.disk_id.?;
        const hit = hc.findModuleMatch(binding, &ids, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
        _ = hc.restoreModule(binding, hit.entry_id, 0);
        var model: @import("../../../host/registry/registry.zig").LoadedModel = undefined;
        model.prefix_cache = &hc;
        model.transformer = &xfm;
        var slot: @import("../slot.zig").Slot = undefined;
        slot.model = &model;
        slot.prefix_cache = &hc;
        slot.module_boundary = null;
        slot.module_start = null;
        slot.error_code = if (cancelled) null else "test_failed_request";
        slot.cancelled = std.atomic.Value(bool).init(cancelled);
        slot.legacy_gen = null;
        slot.ctx.plugin_slot = 1;
        slot.cached_tokens = 512;
        const commit_mod = @import("server_root").mlx_scheduler.commit;
        var scheduler = commit_mod.cacheScheduler(testing.allocator);
        commit_mod.commitSlotIfApplicable(&scheduler, &slot);
        try testing.expectEqual(@as(usize, 0), snap.frees);
        const cpu = mlx.weightLoadStream();
        defer _ = mlx.mlx_stream_free(cpu);
        try ModuleDiskTest.finish(&hc, cpu);
        try testing.expectEqual(@as(usize, 0), snap.frees);
        try testing.expect(hc.disk.?.entryWholeOnDisk(id));
        const again = hc.findModuleMatch(binding, &ids, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
        try testing.expectEqual(.ram, again.source);
        try testing.expectEqual(hit.entry_id, again.entry_id);
        try testing.expectEqual(@as(u64, 0), hc.module_export_losses_total);
    }
}

test "HotPrefixCache module: a restore that runs out of memory keeps the SSD record" {
    const a = testing.allocator;
    const prefill = @import("../prefill.zig");
    const registry = @import("../../../host/registry/registry.zig");
    for ([_]bool{ false, true }) |at_prompt_setup| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var fake: ModuleFake = .{};
        var bound: plugin_driver.Bound = undefined;
        var xfm = try @import("../modules/shell.zig").moduleShell(a, .{ .num_hidden_layers = 0 }, mlx.mlx_default_cpu_stream_new());
        defer xfm.deinit();
        const binding = fake.bind(&bound, &xfm);
        defer xfm.plugin = null;
        var hc = try ModuleDiskTest.init(&tmp, 1);
        defer hc.deinit();
        var ids = ModuleDiskTest.ids(7);
        var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
        _ = try snap.put(&hc, binding, &.{});
        const cpu = mlx.weightLoadStream();
        defer _ = mlx.mlx_stream_free(cpu);
        try ModuleDiskTest.finish(&hc, cpu);
        hc.evictAt(0, "test: only the SSD record is left");
        const id = hc.disk.?.entries.items[0].id;

        var model: registry.LoadedModel = undefined;
        model.transformer = &xfm;
        model.config = &xfm.config;
        var slot: @import("../slot.zig").Slot = undefined;
        slot.model = &model;
        slot.prefix_cache = &hc;
        slot.cache = try KVCache.init(a, 0);
        defer slot.cache.deinit();
        slot.moe_seq_offset = 0;
        slot.full_prompt = &ids;
        slot.vision_embeddings = null;
        slot.mrope_pos = null;
        slot.media = &.{};
        slot.has_tools = false;
        slot.skip_prefix_cache = false;
        slot.cache_variant = 0;
        slot.cache_key = 0;
        slot.session = 0;
        slot.module_start = null;
        slot.ctx = .{ .cache = &slot.cache, .moe_seq_offset = &slot.moe_seq_offset, .capture_hidden = null, .vision_embeddings = null, .ssm_entries = null };
        var sch = @import("../commit.zig").cacheScheduler(a);
        sch.registry = try registry.ModelRegistry.init(a, testing.io, null, 4, 0, null);
        defer sch.registry.deinit();

        fake.starve = if (at_prompt_setup) .begin else .import;
        try testing.expectEqual(0, try prefill.restoreModulePrompt(&sch, &slot, binding));
        try testing.expect(!mlx.errorPending());
        try testing.expectEqual(.committed, hc.disk.?.moduleState(id).?);
        fake.starve = .none;
        try testing.expectEqual(512, try prefill.restoreModulePrompt(&sch, &slot, binding));
    }
}

test "budget shrink cancels pending module sources" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 1);
    defer hc.deinit();
    const ids = ModuleDiskTest.ids(7);
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try snap.put(&hc, binding, &.{});
    const hit = hc.findModuleMatch(binding, &ids, false, &.{}, null, kv_quant.KVQuantConfig.dense).?;
    _ = hc.restoreModule(binding, hit.entry_id, 0);
    try testing.expectEqual(@as(u64, 40), hc.residentBytes());
    hc.setBudget(20);
    try testing.expectEqual(@as(u64, 0), hc.residentBytes());
    try testing.expectEqual(@as(usize, 1), snap.frees);
    try testing.expectEqual(@as(u64, 1), hc.module_export_losses_total);
}

test "module slices materialize one tensor part" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{ .large_export = true };
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 1);
    defer hc.deinit();
    const ids = ModuleDiskTest.ids(7);
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try snap.put(&hc, binding, &.{});
    const id = hc.entries.items[0].module.?.disk_id.?;
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    const evals = kv_disk_cache.serialize_eval_count.load(.monotonic);
    for (0..4) |i| {
        try testing.expectEqual(.progress, hc.flushOwedSlice(cpu));
        hc.disk.?.drainWriter();
        try testing.expectEqual(evals + (if (i < 2) @as(u64, 0) else i - 1), kv_disk_cache.serialize_eval_count.load(.monotonic));
        try testing.expect(!hc.disk.?.entryWholeOnDisk(id));
    }
    _ = hc.flushOwedSlice(cpu);
    hc.disk.?.drainWriter();
    try testing.expectEqual(.done, hc.flushOwedSlice(cpu));
    try testing.expect(hc.disk.?.entryWholeOnDisk(id));
    try testing.expectEqual(@as(u64, 0), hc.module_export_losses_total);
}

test "the finish flush never stages a module part" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{ .large_export = true };
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 1);
    defer hc.deinit();
    const ids = ModuleDiskTest.ids(7);
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try snap.put(&hc, binding, &.{});
    const id = hc.entries.items[0].module.?.disk_id.?;
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    const evals = kv_disk_cache.serialize_eval_count.load(.monotonic);
    const staged = hc.stagedHostBytes();
    // Staging bypasses the idle loop's admission gate here, so the finish path leaves it owed.
    for (0..3) |_| hc.flushPendingDisk(cpu);
    try testing.expect(hc.disk.?.pending_module == null);
    try testing.expectEqual(evals, kv_disk_cache.serialize_eval_count.load(.monotonic));
    try testing.expectEqual(staged, hc.stagedHostBytes());
    try testing.expect(hc.diskOwed());
    try testing.expect(!hc.disk.?.entryWholeOnDisk(id));
    try testing.expectEqual(.progress, hc.flushOwedSlice(cpu));
}

test "busy tensor retries avoid another readback" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 1);
    defer hc.deinit();
    const ids = ModuleDiskTest.ids(7);
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try snap.put(&hc, binding, &.{});
    const id = hc.entries.items[0].module.?.disk_id.?;
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    const w = hc.disk.?.writer.?;
    w.setPaused(true);
    w.permit_bytes = 512 * 4 + 13;
    try testing.expectEqual(.progress, hc.flushOwedSlice(cpu));
    try testing.expectEqual(.progress, hc.flushOwedSlice(cpu));
    try testing.expect(hc.nextModuleStagingBytes() > 0);
    const evals = kv_disk_cache.serialize_eval_count.load(.monotonic);
    try testing.expectEqual(.busy, hc.flushOwedSlice(cpu));
    const ptr = hc.disk.?.pending_module.?.bytes.ptr;
    const exports = fake.exports;
    try testing.expectEqual(evals + 1, kv_disk_cache.serialize_eval_count.load(.monotonic));
    try testing.expectEqual(@as(u32, 0), hc.disk.?.modulePartIndex(id).?);
    try testing.expectEqual(@as(u64, 0), hc.nextModuleStagingBytes());
    try testing.expectEqual(.busy, hc.flushOwedSlice(cpu));
    try testing.expectEqual(ptr, hc.disk.?.pending_module.?.bytes.ptr);
    try testing.expectEqual(exports, fake.exports);
    try testing.expectEqual(evals + 1, kv_disk_cache.serialize_eval_count.load(.monotonic));
    w.setPaused(false);
    hc.disk.?.drainWriter();
    w.permit_bytes = 1024 * 1024;
    try ModuleDiskTest.finish(&hc, cpu);
    try testing.expect(hc.disk.?.entryWholeOnDisk(id));
}

test "shutdown counts published module records" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 1);
    defer hc.deinit();
    const ids = ModuleDiskTest.ids(7);
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try snap.put(&hc, binding, &.{});
    const id = hc.entries.items[0].module.?.disk_id.?;
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    var now: i64 = 0;
    const t = shutdownPersist(&.{.{ .hc = &hc, .s = cpu }}, TestStepClock{ .now = &now, .step = 1 }, 1_000_000);
    try testing.expectEqual(@as(u32, 1), t.written);
    try testing.expectEqual(@as(u32, 0), t.left_deadline);
    try testing.expectEqual(@as(u64, 0), t.failures);
    try testing.expectEqual(@as(u64, 0), hc.module_export_losses_total);
    try testing.expect(hc.disk.?.entryWholeOnDisk(id));
}

test "module eviction under byte budget and count cap prefers non-exporting entries over in-flight exports" {
    // Bar: a non-exporting entry (e.g. already committed on SSD) is evicted before an older entry whose module export is still in progress.
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 2);
    defer hc.deinit();
    hc.max_kv_bytes = 80;

    const ids_a = ModuleDiskTest.ids(100);
    const ids_b = ModuleDiskTest.ids(200);
    const ids_c = ModuleDiskTest.ids(300);
    var snap_a = ModuleDiskTest.snap(&fake, ids_a[0..512]);
    var snap_b = ModuleDiskTest.snap(&fake, ids_b[0..512]);
    var snap_c = ModuleDiskTest.snap(&fake, ids_c[0..512]);

    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);

    // Commit A and finish persisting it to SSD, then commit B (export stays in progress).
    _ = try snap_a.put(&hc, binding, &.{});
    const id_a = hc.entries.items[0].module.?.disk_id.?;
    try ModuleDiskTest.finish(&hc, cpu);
    try testing.expect(hc.disk.?.entryWholeOnDisk(id_a));

    _ = try snap_b.put(&hc, binding, &.{});
    const id_b = hc.entries.items[1].module.?.disk_id.?;
    // Touch A so A has a newer last_used than B; plain LRU would pick exporting B.
    hc.entries.items[0].last_used = hc.bumpCounter();
    try testing.expect(hc.entries.items[0].last_used > hc.entries.items[1].last_used);

    // Commit C (40 B) at capacity 2 / 80 B: must evict persisted A, never cancelling B's export.
    _ = try snap_c.put(&hc, binding, &.{});
    const id_c = hc.entries.items[hc.entries.items.len - 1].module.?.disk_id.?;
    try testing.expectEqual(@as(u64, 0), hc.module_export_losses_total);
    try testing.expectEqual(@as(usize, 1), snap_a.frees);
    try testing.expectEqual(@as(usize, 0), snap_b.frees);
    try ModuleDiskTest.finish(&hc, cpu);
    try testing.expect(hc.disk.?.entryWholeOnDisk(id_b));
    try testing.expect(hc.disk.?.entryWholeOnDisk(id_c));
}

test "another model's work leaves what the SSD still owes, and neither its plan nor the guard counts it; the model's own prompt takes it" {
    const budget = @import("budget.zig");
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var ids = [_][513]u32{ ModuleDiskTest.ids(700), ModuleDiskTest.ids(1700) };
    @memcpy(ids[1][0..300], ids[0][0..300]);
    var snaps = [_]ModuleFake.Snap{ ModuleDiskTest.snap(&fake, ids[0][0..512]), ModuleDiskTest.snap(&fake, ids[1][0..512]) };
    var t: budget.TwoModels = .{};
    try t.init(0);
    defer t.deinit();
    const hc = t.model[0].prefix_cache.?;
    hc.deinit();
    hc.* = try ModuleDiskTest.init(&tmp, 4);
    for (&snaps) |*snap| _ = try snap.put(hc, binding, &.{});
    try testing.expectEqual(hc.residentBytes() / 2, hc.leavingBytes(false)); // of two opaque states with one start one counts
    hc.evictAt(1, "test: park exporting entry");
    for ([_]bool{ false, true }) |owed| { // one that is written may share its start with the parked one
        hc.entries.items[0].disk_dirty = owed;
        budget.publishHotCacheResidency(&t.sch);
        try testing.expectEqual(0, t.model[0].cache_leaves.load(.monotonic));
    }
    for ([_]u64{ hc.residentBytes(), 0 }, &t.cfg) |bytes, *cfg| try testing.expectEqual(bytes, budget.hotCacheRoomFor(&t.sch, cfg, &.{1}).reclaimable);
    for ([_]usize{ 1, 0 }, [_]usize{ 1, 0 }) |m, left| {
        const asks = try t.request(m, &.{1});
        defer asks.deinit();
        try testing.expectEqual(0, budget.yieldCaches(&t.sch, 1, asks));
        while (m == 0 and hc.evictForAdmission(null)) {}
        try testing.expectEqual(left, hc.entries.items.len);
        try testing.expectEqual(left, @intFromBool(hc.finishing_disk != null));
    }
}

test "budget shrink and byte-budget commit keep parked exports when persisted entries cover the room" {
    // Bar: parked exports in finishing_disk/pending_disk are cancelled only after non-exporting entries are exhausted.
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 2);
    defer hc.deinit();
    hc.max_kv_bytes = 120;

    const ids_p = ModuleDiskTest.ids(400);
    const ids_a = ModuleDiskTest.ids(500);
    const ids_b = ModuleDiskTest.ids(600);
    var snap_p = ModuleDiskTest.snap(&fake, ids_p[0..512]);
    var snap_a = ModuleDiskTest.snap(&fake, ids_a[0..512]);
    var snap_b = ModuleDiskTest.snap(&fake, ids_b[0..512]);

    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);

    // Commit A and B and persist both on SSD.
    _ = try snap_a.put(&hc, binding, &.{});
    _ = try snap_b.put(&hc, binding, &.{});
    try ModuleDiskTest.finish(&hc, cpu);

    // Park P into finishing_disk while one committed entry stays in RAM.
    _ = try snap_p.put(&hc, binding, &.{});
    const p_idx = hc.entries.items.len - 1;
    const id_p = hc.entries.items[p_idx].module.?.disk_id.?;
    hc.evictAt(p_idx, "test: park exporting entry");
    try testing.expect(hc.finishing_disk != null);
    try testing.expectEqual(@as(u64, 80), hc.residentBytes());

    // Budget shrink to 40 B must evict the committed entry in RAM and keep P parked.
    hc.setBudget(40);
    try testing.expectEqual(@as(u64, 40), hc.residentBytes());
    try testing.expect(hc.finishing_disk != null);
    try testing.expectEqual(@as(u64, 0), hc.module_export_losses_total);
    try ModuleDiskTest.finish(&hc, cpu);
    try testing.expect(hc.disk.?.entryWholeOnDisk(id_p));

    // Byte-budget commit (makeModuleRoom): parked export survives when a persisted entry covers the room.
    hc.max_kv_bytes = 80;
    const ids_c = ModuleDiskTest.ids(650);
    const ids_d = ModuleDiskTest.ids(660);
    var snap_c = ModuleDiskTest.snap(&fake, ids_c[0..512]);
    var snap_d = ModuleDiskTest.snap(&fake, ids_d[0..512]);
    var snap_p2 = ModuleDiskTest.snap(&fake, ids_p[0..512]);
    _ = try snap_c.put(&hc, binding, &.{});
    try ModuleDiskTest.finish(&hc, cpu);
    _ = try snap_p2.put(&hc, binding, &.{});
    const id_p2 = hc.entries.items[hc.entries.items.len - 1].module.?.disk_id.?;
    hc.evictAt(hc.entries.items.len - 1, "test: park second exporting entry");
    try testing.expect(hc.finishing_disk != null);
    try testing.expectEqual(@as(u64, 80), hc.residentBytes());
    _ = try snap_d.put(&hc, binding, &.{});
    try testing.expect(hc.finishing_disk != null);
    try testing.expectEqual(@as(u64, 0), hc.module_export_losses_total);
    try ModuleDiskTest.finish(&hc, cpu);
    try testing.expect(hc.disk.?.entryWholeOnDisk(id_p2));
}

test "evictForAdmission cancels parked holders first, then prefers non-exporting live entries" {
    // Bar: admission drops already-evicted parked holders before reusable RAM entries,
    // and among live entries evicts non-exporting ones before in-flight exports.
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 3);
    defer hc.deinit();

    const ids_a = ModuleDiskTest.ids(700);
    const ids_b = ModuleDiskTest.ids(750);
    const ids_p = ModuleDiskTest.ids(800);
    var snap_a = ModuleDiskTest.snap(&fake, ids_a[0..512]);
    var snap_b = ModuleDiskTest.snap(&fake, ids_b[0..512]);
    var snap_p = ModuleDiskTest.snap(&fake, ids_p[0..512]);

    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);

    // Persist A on SSD, leave B exporting in RAM, and park P in finishing_disk.
    _ = try snap_a.put(&hc, binding, &.{});
    try ModuleDiskTest.finish(&hc, cpu);
    _ = try snap_b.put(&hc, binding, &.{});
    const id_b = hc.entries.items[1].module.?.disk_id.?;
    hc.entries.items[0].last_used = hc.bumpCounter();
    _ = try snap_p.put(&hc, binding, &.{});
    const id_p = hc.entries.items[2].module.?.disk_id.?;
    hc.evictAt(2, "test: park exporting entry");
    try testing.expect(hc.finishing_disk != null);

    // First admission eviction frees parked P before touching reusable RAM entries.
    try testing.expect(hc.evictForAdmission(null));
    try testing.expect(hc.finishing_disk == null);
    try testing.expectEqual(@as(usize, 2), hc.entries.items.len);
    try testing.expect(!hc.disk.?.entryWholeOnDisk(id_p));

    // Second admission eviction takes non-exporting A even though B has an older last_used.
    try testing.expect(hc.evictForAdmission(null));
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(usize, 1), snap_a.frees);
    try testing.expectEqual(@as(usize, 0), snap_b.frees);
    try ModuleDiskTest.finish(&hc, cpu);
    try testing.expect(hc.disk.?.entryWholeOnDisk(id_b));
}

const PromptCheckpoints = @import("../ssm/checkpoint.zig").PromptCheckpoints;
const engine_cache_ops = @import("../kv/cache_ops.zig");

// Bar: a checkpoint that a whole-prompt plugin stores restores the slot state that the chunk loop's own checkpoint does.
test "HotPrefixCache: a whole-prompt plugin's checkpoint, stored through CacheOps.checkpoint, restores the slot state the chunk loop's checkpoint does" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const next = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 70, 71, 72 };
    // The slot after 6 tokens: a conv and scan layer, a conv-only layer and an attention layer.
    var live = pcBuildHybrid(s, 100.0, 500.0);
    defer pcFreeHybrid(&live);
    const states = [_]plugin_abi.LayerState{
        .{ .layer = 0, .conv = .{ .ctx = live[0].conv_state.ctx }, .ssm = .{ .ctx = live[0].ssm_state.ctx } },
        .{ .layer = 1, .conv = .{ .ctx = live[1].conv_state.ctx } },
    };
    var restored: [2][3]SSMCacheEntry = .{ pcEmptySsm(), pcEmptySsm() };
    defer for (&restored) |*r| pcFreeHybrid(r);
    for (&restored, 0..) |*r, arm| {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        defer hc.deinit();
        var cache = try KVCache.init(testing.allocator, 3);
        defer cache.deinit();
        try testFillCache(&cache, s, 3, prompt.len);
        var list: std.ArrayList(SSMCheckpoint) = .empty;
        defer list.deinit(testing.allocator);
        if (arm == 0) {
            // The chunk loop: its own capture of the slot at 6.
            try list.append(testing.allocator, try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 6, s));
        } else {
            // A whole-prompt plugin: the same states at the planned position, through the slot's CacheOps.
            var pc: PromptCheckpoints = .{ .allocator = testing.allocator, .list = &list, .positions = &.{6}, .layers = 3, .s = s };
            const sink = pc.sink();
            var slot: engine_cache_ops.Slot = .{ .kv = &cache, .checkpoints = &sink };
            const op = engine_cache_ops.ops.checkpointOp() orelse return error.TestExpectedCheckpointOp;
            try testing.expect(op(slot.handle(), 6, .of(&states)).isOk());
        }
        _ = try hc.commitWithState(&cache, &prompt, false, &.{}, try list.toOwnedSlice(testing.allocator), null, null);
        var kv = try KVCache.init(testing.allocator, 3);
        defer kv.deinit();
        var off: usize = 0;
        const hit = try hc.lookupAndRestore(&kv, &off, r, s, &next, false, &.{}, null, null);
        try testing.expectEqual(@as(usize, 6), hit.matched);
    }
    try testing.expectEqualStrings("", try pcSsmDiffField(s, &restored[0], &restored[1]));
}

test "HotPrefixCache module: a session's tip is its newest committed entry, never a rung or another session's" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    var a_short: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
    var a_long: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    var b_fork: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 5 }, .key = 11 };
    _ = try a_short.putSession(&cache, binding, &.{}, 7);
    _ = try a_long.putSession(&cache, binding, &.{}, 7);
    _ = try b_fork.putSession(&cache, binding, &.{}, 8);

    const tip_a = cache.findSessionTip(7).?;
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, tip_a.tokens);
    try testing.expectEqual(@as(u64, 7), tip_a.session);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 5 }, cache.findSessionTip(8).?.tokens);
    try testing.expectEqual(@as(?HotPrefixCache.RamModuleHit, null), cache.findSessionTip(9));
    try testing.expectEqual(@as(?HotPrefixCache.RamModuleHit, null), cache.findSessionTip(0));
}

test "HotPrefixCache module: a session tip keeps its image spans and an untagged commit is no tip" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 4);
    defer cache.deinit();
    const media = [_]MediaSpan{.{ .start = 1, .key = 0xA11CE }};
    var image: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    var plain: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 7, 8 }, .key = 15 };
    _ = try image.putSession(&cache, binding, &media, 5);
    _ = try plain.put(&cache, binding, &.{});
    try testing.expectEqualSlices(MediaSpan, &media, cache.findSessionTip(5).?.media);
    try testing.expectEqual(@as(?HotPrefixCache.RamModuleHit, null), cache.findSessionTip(6));
}

test "HotPrefixCache module: the same tokens under a changed image are not covered by the entry" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 4);
    defer cache.deinit();
    const media = [_]MediaSpan{.{ .start = 1, .key = 8 }};
    const changed = [_]MediaSpan{.{ .start = 1, .key = 9 }};
    var snap: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    _ = try snap.put(&cache, binding, &media);
    const dense = kv_quant.KVQuantConfig.dense;
    try testing.expect(cache.hasModuleCovering(binding, &.{ 1, 2, 3, 4 }, &media, false, dense));
    try testing.expect(cache.hasModuleCovering(binding, &.{ 1, 2 }, &media, false, dense));
    try testing.expect(!cache.hasModuleCovering(binding, &.{ 1, 2, 3, 4 }, &changed, false, dense));
    try testing.expect(!cache.hasModuleCovering(binding, &.{ 1, 2, 3, 4 }, &.{}, false, dense));
}

test "HotPrefixCache module: a session's tip is its prompt boundary, not the decode-end tail that follows it" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    const dense = kv_quant.KVQuantConfig.dense;
    var rung: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
    var boundary: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    var tail: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 6 }, .key = 21 };
    _ = try rung.putSession(&cache, binding, &.{}, 7);
    _ = try boundary.putSession(&cache, binding, &.{}, 7);
    _ = try cache.commitModuleTail(binding, &tail, tail.ids, tail.key, &.{}, false, dense, 0, 7, 4, 0);

    const tip = cache.findSessionTip(7).?;
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, tip.tokens);
    try testing.expectEqual(@as(usize, 0), tip.payload.tail_from);
}

test "HotPrefixCache module: a session export's tail is its own decode-end entry past its tip, else none" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    const dense = kv_quant.KVQuantConfig.dense;
    var other: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 5 }, .key = 11 };
    var boundary: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    var tail: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 6 }, .key = 21 };
    var stray: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 9, 9, 9 }, .key = 27 };
    // A longer prompt's tail on the same conversation: another turn's or session's reply.
    var longer: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, .key = 36 };
    _ = try other.putSession(&cache, binding, &.{}, 8);
    const seq_7 = (try boundary.putSession(&cache, binding, &.{}, 7)).ok.seq;
    _ = try cache.commitModuleTail(binding, &longer, longer.ids, longer.key, &.{}, false, dense, 0, 9, 7, 0);
    _ = try cache.commitModuleTail(binding, &tail, tail.ids, tail.key, &.{}, false, dense, 0, 7, 5, seq_7);
    _ = try cache.commitModuleTail(binding, &stray, stray.ids, stray.key, &.{}, false, dense, 0, 0, 2, 0);
    try testing.expectEqual(@as(usize, 0), longer.frees);

    // A same-box continuation restores the tail; the export sends it too, so a move loses no reply.
    const sent = cache.ramTailOfTip(cache.sessionTip(7).?, 7).?;
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 6 }, sent.tokens);
    try testing.expectEqual(@as(u64, 7), sent.session);
    // The tip itself stays the prompt boundary.
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, cache.findSessionTip(7).?.tokens);
    // A session with no tail past its boundary has none.
    try testing.expectEqual(@as(?HotPrefixCache.RamModuleHit, null), cache.ramTailOfTip(cache.sessionTip(8).?, 8));
}

test "HotPrefixCache module: a session's tail must match its boundary's context and its request's boundary commit" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    const dense = kv_quant.KVQuantConfig.dense;
    var boundary: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    const seq_1 = (try boundary.putSession(&cache, binding, &.{}, 7)).ok.seq;
    try testing.expect(seq_1 != 0);
    // Another tools setting, quant config or variant on the same tokens is another context: never the tail.
    var tools: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 6 }, .key = 21 };
    _ = try cache.commitModuleTail(binding, &tools, tools.ids, tools.key, &.{}, true, dense, 0, 7, 5, seq_1);
    try testing.expectEqual(@as(?HotPrefixCache.RamModuleHit, null), cache.ramTailOfTip(cache.sessionTip(7).?, 7));
    var quant: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 7 }, .key = 22 };
    _ = try cache.commitModuleTail(binding, &quant, quant.ids, quant.key, &.{}, false, kv_quant.KVQuantConfig.affine(4), 0, 7, 5, seq_1);
    try testing.expectEqual(@as(?HotPrefixCache.RamModuleHit, null), cache.ramTailOfTip(cache.sessionTip(7).?, 7));
    var other_variant = binding;
    other_variant.variant = 99;
    var variant: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 8 }, .key = 23 };
    _ = try cache.commitModuleTail(other_variant, &variant, variant.ids, variant.key, &.{}, false, dense, 0, 7, 5, seq_1);
    try testing.expectEqual(@as(?HotPrefixCache.RamModuleHit, null), cache.ramTailOfTip(cache.sessionTip(7).?, 7));

    // A retry commits the boundary again (seq 2) and its tail; the cancelled first request's tail lands later.
    var again: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    const seq_2 = (try again.putSession(&cache, binding, &.{}, 7)).ok.seq;
    try testing.expect(seq_2 > seq_1);
    var retry_tail: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 9, 9 }, .key = 28 };
    _ = try cache.commitModuleTail(binding, &retry_tail, retry_tail.ids, retry_tail.key, &.{}, false, dense, 0, 7, 5, seq_2);
    var late_tail: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 5 }, .key = 20 };
    _ = try cache.commitModuleTail(binding, &late_tail, late_tail.ids, late_tail.key, &.{}, false, dense, 0, 7, 5, seq_1);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 9, 9 }, cache.ramTailOfTip(cache.sessionTip(7).?, 7).?.tokens);
}

test "HotPrefixCache module: two sessions that share a boundary and diverge after it each export their own tail" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    const dense = kv_quant.KVQuantConfig.dense;
    // Session 7 sends 1 2 3 4 5 and gets 6; session 8 sends 1 2 3 4 9 and gets 7. Both boundaries are 1 2 3 4.
    var boundary_7: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    var tail_7: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 6 }, .key = 21 };
    var boundary_8: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    var tail_8: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 9, 7 }, .key = 26 };
    // An untagged request on the same boundary, newest of all.
    var boundary_0: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    var tail_0: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 8, 8 }, .key = 26 };
    const seq_7 = (try boundary_7.putSession(&cache, binding, &.{}, 7)).ok.seq;
    _ = try cache.commitModuleTail(binding, &tail_7, tail_7.ids, tail_7.key, &.{}, false, dense, 0, 7, 5, seq_7);
    const seq_8 = (try boundary_8.putSession(&cache, binding, &.{}, 8)).ok.seq;
    _ = try cache.commitModuleTail(binding, &tail_8, tail_8.ids, tail_8.key, &.{}, false, dense, 0, 8, 5, seq_8);
    _ = try boundary_0.put(&cache, binding, &.{});
    _ = try cache.commitModuleTail(binding, &tail_0, tail_0.ids, tail_0.key, &.{}, false, dense, 0, 0, 5, 0);

    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 6 }, cache.ramTailOfTip(cache.sessionTip(7).?, 7).?.tokens);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 9, 7 }, cache.ramTailOfTip(cache.sessionTip(8).?, 8).?.tokens);

    // A tip forgotten from memory and read back from the index still finds its resident tail.
    const tip_8 = cache.sessionTip(8).?;
    _ = cache.session_tips.remove(8);
    _ = cache.noteSessionTip(8, .{ .id = tip_8.id, .n = tip_8.n, .variant = tip_8.variant, .seq = tip_8.seq }, false);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 9, 7 }, cache.ramTailOfTip(cache.sessionTip(8).?, 8).?.tokens);

    // Once a session's own tail is gone, it has none, never another request's tail.
    for (cache.entries.items, 0..) |e, i| if (std.mem.eql(u32, e.tokens, tail_7.ids)) {
        cache.evictAt(i, "test");
        break;
    };
    try testing.expectEqual(@as(?HotPrefixCache.RamModuleHit, null), cache.ramTailOfTip(cache.sessionTip(7).?, 7));
}

test "HotPrefixCache module: another session's longer boundary does not hide a session's own tip" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    var a: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
    var b: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    _ = try a.putSession(&cache, binding, &.{}, 7);
    _ = try b.putSession(&cache, binding, &.{}, 8);
    try testing.expectEqualSlices(u32, &.{ 1, 2 }, cache.findSessionTip(7).?.tokens);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, cache.findSessionTip(8).?.tokens);
}

test "HotPrefixCache module: two sessions that commit one prompt both keep their tip" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    var a: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3 }, .key = 6 };
    var b: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3 }, .key = 6 };
    _ = try a.putSession(&cache, binding, &.{}, 7);
    _ = try b.putSession(&cache, binding, &.{}, 8);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, cache.findSessionTip(7).?.tokens);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, cache.findSessionTip(8).?.tokens);
}

test "HotPrefixCache module: a session's tip is its newest commit, not its longest" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    var long: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    var shorter: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3 }, .key = 6 };
    _ = try long.putSession(&cache, binding, &.{}, 7);
    _ = try shorter.putSession(&cache, binding, &.{}, 7);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, cache.findSessionTip(7).?.tokens);
}

test "HotPrefixCache module: a tip keeps the variant it was committed under, and a declined commit moves nothing" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var ablated = binding;
    ablated.variant = 5;
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    var first: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
    _ = try first.putSession(&cache, ablated, &.{}, 7);
    try testing.expectEqual(@as(u64, 5), cache.findSessionTip(7).?.payload.binding.variant);

    var mismatched: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    const declined = try cache.commitModule(ablated, &mismatched, &.{ 1, 2, 3 }, mismatched.key, &.{}, false, kv_quant.KVQuantConfig.dense, 0, 7);
    try testing.expectEqual(ModuleCommitStatus.declined, declined);
    try testing.expectEqualSlices(u32, &.{ 1, 2 }, cache.findSessionTip(7).?.tokens);
}

test "HotPrefixCache module: a thinned ladder never drops the rung another session's tip is" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 16);
    defer cache.deinit();
    var held: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3 }, .key = 6 };
    var r2: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
    var r4: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    var r6: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 6 }, .key = 21 };
    var r8: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, .key = 36 };
    _ = try held.putSession(&cache, binding, &.{}, 7);
    for ([_]*ModuleFake.Snap{ &r2, &r4, &r6, &r8 }) |snap| _ = try snap.putSession(&cache, binding, &.{}, 8);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, cache.findSessionTip(7).?.tokens);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, cache.findSessionTip(8).?.tokens);
}

test "HotPrefixCache module: an import of a boundary an entry holds exactly claims that entry for its session" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    const dense = kv_quant.KVQuantConfig.dense;
    var owner: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    _ = try owner.putSession(&cache, binding, &.{}, 7);

    try testing.expect(cache.claimCovering(binding, &.{ 1, 2, 3, 4 }, &.{}, false, dense, 8) != null);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, cache.findSessionTip(8).?.tokens);
    try testing.expect(cache.claimCovering(binding, &.{ 1, 2 }, &.{}, false, dense, 9) == null);
    try testing.expect(cache.findSessionTip(9) == null);
    try testing.expect(cache.claimCovering(binding, &.{ 9, 9 }, &.{}, false, dense, 10) == null);
    try testing.expect(cache.findSessionTip(10) == null);
    try testing.expect(cache.claimCovering(binding, &.{ 1, 2, 3, 4 }, &.{}, false, dense, 0) != null);
    try testing.expect(cache.findSessionTip(0) == null);
}

test "HotPrefixCache module: a commit that extends another session's tip keeps that tip's SSD write" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 4);
    defer hc.deinit();
    const ids = ModuleDiskTest.ids(7);
    var held = ModuleDiskTest.snap(&fake, ids[0..512]);
    var extension = ModuleDiskTest.snap(&fake, ids[0..513]);
    _ = try held.putSession(&hc, binding, &.{}, 7);
    const held_disk_id = hc.entries.items[0].module.?.disk_id.?;
    _ = try extension.putSession(&hc, binding, &.{}, 8);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    try ModuleDiskTest.finish(&hc, cpu);
    try testing.expect(hc.disk.?.entryWholeOnDisk(held_disk_id));
}

test "HotPrefixCache module: a session's tip survives a restart, and a commit after it outranks the persisted record" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const ids = ModuleDiskTest.ids(7);
    const other = ModuleDiskTest.ids(9000);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    var persisted_seq: u64 = 0;
    {
        var hc = try ModuleDiskTest.init(&tmp, 4);
        defer hc.deinit();
        var first = ModuleDiskTest.snap(&fake, ids[0..512]);
        var second = ModuleDiskTest.snap(&fake, ids[0..513]);
        _ = try first.putSession(&hc, binding, &.{}, 7);
        _ = try second.putSession(&hc, binding, &.{}, 7);
        try ModuleDiskTest.finish(&hc, cpu);
        persisted_seq = hc.sessionTip(7).?.seq;
    }
    var hc = try ModuleDiskTest.init(&tmp, 4);
    defer hc.deinit();
    const restored = hc.sessionTip(7).?;
    try testing.expectEqual(@as(usize, 513), restored.n);
    try testing.expectEqual(persisted_seq, restored.seq);
    try testing.expect(hc.findSessionTip(7) == null);
    try testing.expect(hc.disk.?.moduleByBoundary(restored.id, restored.n) != null);

    var fresh = ModuleDiskTest.snap(&fake, other[0..512]);
    _ = try fresh.putSession(&hc, binding, &.{}, 7);
    try testing.expect(hc.sessionTip(7).?.seq > persisted_seq);
    try testing.expectEqual(@as(usize, 512), hc.findSessionTip(7).?.tokens.len);
}

test "HotPrefixCache module: sessions on equal-length prompts under one prefix key each keep their own tokens" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    var a: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 0 };
    var b: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 5, 6, 7, 8 }, .key = 0 };
    _ = try a.putSession(&cache, binding, &.{}, 7);
    _ = try b.putSession(&cache, binding, &.{}, 8);
    const first = cache.findSessionTip(7) orelse return error.TestExpectedTip;
    const second = cache.findSessionTip(8) orelse return error.TestExpectedTip;
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, first.tokens);
    try testing.expectEqualSlices(u32, &.{ 5, 6, 7, 8 }, second.tokens);
}

test "HotPrefixCache module: a tagged import a longer boundary covers is no import of its own boundary, and commits as one" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    const dense = kv_quant.KVQuantConfig.dense;
    var long: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    _ = try long.putSession(&cache, binding, &.{}, 7);

    try testing.expect(cache.claimCovering(binding, &.{ 1, 2 }, &.{}, false, dense, 8) == null);
    var own: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
    _ = try own.putSession(&cache, binding, &.{}, 8);
    const exported = cache.findSessionTip(8) orelse return error.TestExpectedTip;
    try testing.expectEqualSlices(u32, &.{ 1, 2 }, exported.tokens);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, (cache.findSessionTip(7) orelse return error.TestExpectedTip).tokens);
    try testing.expect(cache.claimCovering(binding, &.{ 1, 2, 3 }, &.{}, false, dense, 0) != null);
}

test "HotPrefixCache module: a tagged import only a decode-end tail covers still commits its own boundary" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    const dense = kv_quant.KVQuantConfig.dense;
    var boundary: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2 }, .key = 3 };
    var tail: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    _ = try boundary.putSession(&cache, binding, &.{}, 7);
    _ = try cache.commitModuleTail(binding, &tail, tail.ids, tail.key, &.{}, false, dense, 0, 7, 2, 0);

    try testing.expect(cache.claimCovering(binding, &.{ 1, 2, 3 }, &.{}, false, dense, 8) == null);
    var own: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3 }, .key = 6 };
    _ = try own.putSession(&cache, binding, &.{}, 8);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, (cache.findSessionTip(8) orelse return error.TestExpectedTip).tokens);
}

test "HotPrefixCache module: two sessions that share one checkpoint both keep their tip across a restart" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const ids = ModuleDiskTest.ids(7);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    {
        var hc = try ModuleDiskTest.init(&tmp, 4);
        defer hc.deinit();
        var first = ModuleDiskTest.snap(&fake, ids[0..512]);
        var second = ModuleDiskTest.snap(&fake, ids[0..512]);
        _ = try first.putSession(&hc, binding, &.{}, 7);
        _ = try second.putSession(&hc, binding, &.{}, 8);
        try ModuleDiskTest.finish(&hc, cpu);
    }
    var hc = try ModuleDiskTest.init(&tmp, 4);
    defer hc.deinit();
    const a = hc.sessionTip(7) orelse return error.TestExpectedTip;
    const b = hc.sessionTip(8) orelse return error.TestExpectedTip;
    try testing.expectEqual(a.id, b.id);
    const record = hc.disk.?.moduleByBoundary(a.id, a.n) orelse return error.TestExpectedRecord;
    try testing.expectEqual(@as(usize, 512), record.tokens.len);
}

test "HotPrefixCache module: a session past the in-memory index still resolves from the persisted one" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    var hc = try ModuleDiskTest.init(&tmp, 8);
    defer hc.deinit();
    hc.session_tip_cap = 2;
    const first_ids = ModuleDiskTest.ids(7);
    const second_ids = ModuleDiskTest.ids(3000);
    const third_ids = ModuleDiskTest.ids(6000);
    var first = ModuleDiskTest.snap(&fake, first_ids[0..512]);
    var second = ModuleDiskTest.snap(&fake, second_ids[0..512]);
    var third = ModuleDiskTest.snap(&fake, third_ids[0..512]);
    _ = try first.putSession(&hc, binding, &.{}, 7);
    _ = try second.putSession(&hc, binding, &.{}, 8);
    _ = try third.putSession(&hc, binding, &.{}, 9);
    try ModuleDiskTest.finish(&hc, cpu);
    _ = hc.flushOwedSlice(cpu);

    try testing.expectEqual(@as(u32, 2), hc.session_tips.count());
    const oldest = hc.sessionTip(7) orelse return error.TestExpectedTip;
    try testing.expectEqual(@as(usize, 512), oldest.n);
    try testing.expect(hc.disk.?.moduleByBoundary(oldest.id, oldest.n) != null);
    try testing.expect(hc.sessionTip(10) == null);
}

test "HotPrefixCache module: a tip whose record is gone resolves to nothing" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    const ids = ModuleDiskTest.ids(7);
    {
        var hc = try ModuleDiskTest.init(&tmp, 4);
        defer hc.deinit();
        var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
        _ = try snap.putSession(&hc, binding, &.{}, 7);
        try ModuleDiskTest.finish(&hc, cpu);
    }
    var hc = try ModuleDiskTest.init(&tmp, 4);
    defer hc.deinit();
    const tip = hc.sessionTip(7) orelse return error.TestExpectedTip;
    try testing.expect(hc.findSessionTip(7) == null);
    try testing.expect(hc.disk.?.moduleByBoundary(tip.id +% 1, tip.n) == null);
    try testing.expect(hc.disk.?.moduleByBoundary(tip.id, tip.n + 1) == null);
}

test "HotPrefixCache module: a restart before a tip's record lands keeps the session's previous durable tip" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const ids = ModuleDiskTest.ids(7);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    {
        var hc = try ModuleDiskTest.init(&tmp, 4);
        defer hc.deinit();
        var first = ModuleDiskTest.snap(&fake, ids[0..512]);
        var second = ModuleDiskTest.snap(&fake, ids[0..513]);
        _ = try first.putSession(&hc, binding, &.{}, 7);
        try ModuleDiskTest.finish(&hc, cpu);
        _ = hc.flushOwedSlice(cpu);
        _ = try second.putSession(&hc, binding, &.{}, 7);
    }
    var hc = try ModuleDiskTest.init(&tmp, 4);
    defer hc.deinit();
    const tip = hc.sessionTip(7) orelse return error.TestExpectedTip;
    try testing.expectEqual(@as(usize, 512), tip.n);
    try testing.expect(hc.disk.?.moduleByBoundary(tip.id, tip.n) != null);
}

test "HotPrefixCache module: a tip reaches the persisted index only once its record is on the SSD" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const ids = ModuleDiskTest.ids(7);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    var hc = try ModuleDiskTest.init(&tmp, 4);
    defer hc.deinit();
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try snap.putSession(&hc, binding, &.{}, 7);
    const index = hc.tipIndex() orelse return error.TestExpectedIndex;
    try testing.expect(index.find(7) == null);
    try ModuleDiskTest.finish(&hc, cpu);
    _ = hc.flushOwedSlice(cpu);
    try testing.expect(index.find(7) != null);
}

test "HotPrefixCache module: a tip whose record is gone falls back to the session's previous tip" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const ids = ModuleDiskTest.ids(7);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    var hc = try ModuleDiskTest.init(&tmp, 4);
    defer hc.deinit();
    var first = ModuleDiskTest.snap(&fake, ids[0..512]);
    var second = ModuleDiskTest.snap(&fake, ids[0..513]);
    _ = try first.putSession(&hc, binding, &.{}, 7);
    try ModuleDiskTest.finish(&hc, cpu);
    _ = hc.flushOwedSlice(cpu);
    _ = try second.putSession(&hc, binding, &.{}, 7);
    try ModuleDiskTest.finish(&hc, cpu);
    _ = hc.flushOwedSlice(cpu);

    const newest = hc.sessionTip(7) orelse return error.TestExpectedTip;
    try testing.expectEqual(@as(usize, 513), newest.n);
    const record = hc.disk.?.moduleByBoundary(newest.id, newest.n) orelse return error.TestExpectedRecord;
    hc.disk.?.retireModule(record.id);
    try testing.expect(hc.disk.?.moduleByBoundary(newest.id, newest.n) == null);
    const older = hc.sessionTipExcluding(7, &.{newest.id}) orelse return error.TestExpectedTip;
    try testing.expectEqual(@as(usize, 512), older.n);
    try testing.expect(hc.disk.?.moduleByBoundary(older.id, older.n) != null);
}

test "HotPrefixCache module: claiming one checkpoint again and again never costs the session its previous tip" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const ids = ModuleDiskTest.ids(7);
    const dense = kv_quant.KVQuantConfig.dense;
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    {
        var hc = try ModuleDiskTest.init(&tmp, 8);
        defer hc.deinit();
        var a = ModuleDiskTest.snap(&fake, ids[0..512]);
        var b = ModuleDiskTest.snap(&fake, ids[0..513]);
        _ = try a.putSession(&hc, binding, &.{}, 7);
        try ModuleDiskTest.finish(&hc, cpu);
        _ = hc.flushOwedSlice(cpu);
        _ = try b.putSession(&hc, binding, &.{}, 9);
        try ModuleDiskTest.finish(&hc, cpu);
        _ = hc.flushOwedSlice(cpu);
        for (0..3) |_| try testing.expect(hc.claimCovering(binding, ids[0..513], &.{}, false, dense, 7) != null);

        const newest = hc.sessionTip(7) orelse return error.TestExpectedTip;
        try testing.expectEqual(@as(usize, 513), newest.n);
        const record = hc.disk.?.moduleByBoundary(newest.id, newest.n) orelse return error.TestExpectedRecord;
        hc.disk.?.retireModule(record.id);
        const older = hc.sessionTipExcluding(7, &.{newest.id}) orelse return error.TestExpectedTip;
        try testing.expectEqual(@as(usize, 512), older.n);
    }
    var hc = try ModuleDiskTest.init(&tmp, 8);
    defer hc.deinit();
    const newest = hc.sessionTip(7) orelse return error.TestExpectedTip;
    try testing.expectEqual(@as(usize, 513), newest.n);
    try testing.expect(hc.disk.?.moduleByBoundary(newest.id, newest.n) == null);
    const older = hc.sessionTipExcluding(7, &.{newest.id}) orelse return error.TestExpectedTip;
    try testing.expectEqual(@as(usize, 512), older.n);
    try testing.expect(hc.disk.?.moduleByBoundary(older.id, older.n) != null);
}

fn expectWalkVisitsEachBoundaryOnce(compact: bool) !void {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var hc = try ModuleDiskTest.init(&tmp, 4);
    defer hc.deinit();
    hc.session_tips_seeded = true;
    const index = hc.tipIndex() orelse return error.TestExpectedIndex;
    const written = [_]u64{ 100, 200, 300, 200 };
    for (written, 1..) |id, seq| try index.append(.{ .session = 7, .id = id, .n = 512, .variant = 0, .seq = seq });
    if (compact) {
        var kept = std.ArrayList(session_index_mod.Tip).empty;
        defer kept.deinit(testing.allocator);
        try index.load(&kept);
    }
    var visited: [8]u64 = undefined;
    var count: usize = 0;
    var walk: HotPrefixCache.TipWalk = .{ .session = 7 };
    while (walk.next(&hc)) |tip| : (count += 1) {
        if (count == visited.len) break;
        visited[count] = tip.id;
    }
    try testing.expectEqualSlices(u64, &.{ 200, 300, 100 }, visited[0..count]);
}

test "HotPrefixCache module: a session's fallback walk visits each boundary once, so a boundary written twice never hides an older one" {
    try expectWalkVisitsEachBoundaryOnce(false);
}

test "HotPrefixCache module: the same walk after the index compacted keeps the older boundary" {
    try expectWalkVisitsEachBoundaryOnce(true);
}

test "HotPrefixCache module: a checkpoint parked for its SSD write keeps its session's tip while the cap makes room" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    var hc = try ModuleDiskTest.init(&tmp, 2);
    defer hc.deinit();
    hc.session_tip_cap = 2;
    const first_ids = ModuleDiskTest.ids(7);
    const second_ids = ModuleDiskTest.ids(3000);
    const third_ids = ModuleDiskTest.ids(6000);
    var first = ModuleDiskTest.snap(&fake, first_ids[0..512]);
    var second = ModuleDiskTest.snap(&fake, second_ids[0..512]);
    var third = ModuleDiskTest.snap(&fake, third_ids[0..512]);
    _ = try first.putSession(&hc, binding, &.{}, 7);
    _ = try second.putSession(&hc, binding, &.{}, 8);
    _ = try third.putSession(&hc, binding, &.{}, 9);
    try ModuleDiskTest.finish(&hc, cpu);

    const tip = hc.sessionTip(7) orelse return error.TestExpectedTip;
    try testing.expect(hc.disk.?.moduleByBoundary(tip.id, tip.n) != null);
}

test "HotPrefixCache module: when the idle flush reports done, every tip whose record landed is in the file" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    var hc = try ModuleDiskTest.init(&tmp, 8);
    defer hc.deinit();
    const first_ids = ModuleDiskTest.ids(7);
    const second_ids = ModuleDiskTest.ids(3000);
    const third_ids = ModuleDiskTest.ids(6000);
    var first = ModuleDiskTest.snap(&fake, first_ids[0..512]);
    var second = ModuleDiskTest.snap(&fake, second_ids[0..512]);
    var third = ModuleDiskTest.snap(&fake, third_ids[0..512]);
    _ = try first.putSession(&hc, binding, &.{}, 7);
    _ = try second.putSession(&hc, binding, &.{}, 8);
    _ = try third.putSession(&hc, binding, &.{}, 9);
    var calls: usize = 0;
    while (hc.flushOwedSlice(cpu) != .done and calls < 64) : (calls += 1) hc.disk.?.drainWriter();
    try testing.expect(calls < 64);
    const index = hc.tipIndex() orelse return error.TestExpectedIndex;
    for ([_]u64{ 7, 8, 9 }) |session| try testing.expect(index.find(session) != null);
}

test "HotPrefixCache module: sessions that commit one prompt under different cache configurations each export their own entry" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    const dense = kv_quant.KVQuantConfig.dense;
    const kv8 = kv_quant.KVQuantConfig.affine(8);
    var plain: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    var quantized: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    var tooled: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    _ = try plain.putAs(&cache, binding, &.{}, 7, false, dense);
    _ = try quantized.putAs(&cache, binding, &.{}, 8, false, kv8);
    _ = try tooled.putAs(&cache, binding, &.{}, 9, true, dense);

    const first = cache.findSessionTip(7) orelse return error.TestExpectedTip;
    const second = cache.findSessionTip(8) orelse return error.TestExpectedTip;
    const third = cache.findSessionTip(9) orelse return error.TestExpectedTip;
    try testing.expect(std.meta.eql(first.quant_config, dense) and !first.has_tools);
    try testing.expect(std.meta.eql(second.quant_config, kv8) and !second.has_tools);
    try testing.expect(std.meta.eql(third.quant_config, dense) and third.has_tools);
}

test "HotPrefixCache module: a session's SSD record is its own cache configuration's, and another configuration's is no proof its tip is durable" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    const dense = kv_quant.KVQuantConfig.dense;
    const kv8 = kv_quant.KVQuantConfig.affine(8);
    const ids = ModuleDiskTest.ids(7);
    var hc = try ModuleDiskTest.init(&tmp, 8);
    defer hc.deinit();
    var plain = ModuleDiskTest.snap(&fake, ids[0..512]);
    var quantized = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try plain.putAs(&hc, binding, &.{}, 7, false, dense);
    try ModuleDiskTest.finish(&hc, cpu);
    _ = hc.flushOwedSlice(cpu);
    _ = try quantized.putAs(&hc, binding, &.{}, 8, false, kv8);

    const tip_8 = hc.sessionTip(8) orelse return error.TestExpectedTip;
    try testing.expect(hc.disk.?.moduleByBoundary(tip_8.id, tip_8.n) == null);
    const index = hc.tipIndex() orelse return error.TestExpectedIndex;
    try testing.expect(index.find(8) == null);
    try ModuleDiskTest.finish(&hc, cpu);
    _ = hc.flushOwedSlice(cpu);

    const tip_7 = hc.sessionTip(7) orelse return error.TestExpectedTip;
    const own_7 = hc.disk.?.moduleByBoundary(tip_7.id, tip_7.n) orelse return error.TestExpectedRecord;
    const own_8 = hc.disk.?.moduleByBoundary(tip_8.id, tip_8.n) orelse return error.TestExpectedRecord;
    try testing.expect(std.meta.eql(own_7.quant, dense));
    try testing.expect(std.meta.eql(own_8.quant, kv8));
    try testing.expect(index.find(8) != null);
}

test "HotPrefixCache module: a tip whose index append failed stays unpersisted and persists on the next flush after the failure clears" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    const ids = ModuleDiskTest.ids(7);
    var hc = try ModuleDiskTest.init(&tmp, 4);
    defer hc.deinit();
    const index = hc.tipIndex() orelse return error.TestExpectedIndex;
    try std.Io.Dir.cwd().createDirPath(testing.io, index.path);
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try snap.putSession(&hc, binding, &.{}, 7);
    const tip = hc.sessionTip(7) orelse return error.TestExpectedTip;
    var calls: usize = 0;
    while (hc.disk.?.moduleByBoundaryNow(tip.id, tip.n) == null and calls < 32) : (calls += 1) {
        _ = hc.flushOwedSlice(cpu);
        hc.disk.?.drainWriter();
    }
    try testing.expect(calls < 32);
    try testing.expect(!hc.session_tips.get(7).?.persisted);
    try testing.expect(hc.tips_unpersisted);

    // The idle loop (`step.zig`) comes back to a cache while its flush does not say `.done`.
    try testing.expect(hc.flushOwedSlice(cpu) != .done);
    try testing.expect(hc.disk_dirty);

    try std.Io.Dir.cwd().deleteTree(testing.io, index.path);
    var owed = true;
    calls = 0;
    while (owed and calls < 4) : (calls += 1) owed = hc.flushOwedSlice(cpu) != .done;
    try testing.expect(!owed);
    try testing.expect(hc.session_tips.get(7).?.persisted);
    try testing.expect(index.find(7) != null);
}

test "HotPrefixCache module: a claim whose index append fails leaves the cache owing a retry" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    const ids = ModuleDiskTest.ids(7);
    var hc = try ModuleDiskTest.init(&tmp, 4);
    defer hc.deinit();
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try snap.putSession(&hc, binding, &.{}, 7);
    try ModuleDiskTest.finish(&hc, cpu);
    try testing.expect(!hc.disk_dirty);

    const index = hc.tipIndex() orelse return error.TestExpectedIndex;
    try std.Io.Dir.cwd().deleteFile(testing.io, index.path);
    try std.Io.Dir.cwd().createDirPath(testing.io, index.path);
    try testing.expect(hc.claimCovering(binding, ids[0..512], &.{}, false, kv_quant.KVQuantConfig.dense, 8) != null);
    try testing.expect(!hc.session_tips.get(8).?.persisted);
    try testing.expect(hc.disk_dirty);
}

test "HotPrefixCache module: sessions that claim one resident checkpoint below the persistence floor all keep their export" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    cache.session_tip_cap = 4;
    const dense = kv_quant.KVQuantConfig.dense;
    var owner: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    _ = try owner.putSession(&cache, binding, &.{}, 7);
    for (8..20) |session| try testing.expect(cache.claimCovering(binding, &.{ 1, 2, 3, 4 }, &.{}, false, dense, session) != null);
    for (7..20) |session| try testing.expect(cache.findSessionTip(session) != null);
}

test "HotPrefixCache module: unloadPersist flushes a quiet-window tip to SSD so it survives unload and reload" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    const ids = ModuleDiskTest.ids(7);

    {
        var hc = try ModuleDiskTest.init(&tmp, 4);
        defer hc.deinit();
        hc.module_quiet_ms = 60_000;
        var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
        _ = try snap.putSession(&hc, binding, &.{}, 7);
        try testing.expectEqual(FlushResult.quiet, hc.flushOwedSlice(cpu));
        try testing.expectEqual(@as(u32, 0), hc.moduleCommittedCount());

        var now: i64 = 0;
        const t = unloadPersist(&hc, cpu, TestStepClock{ .now = &now, .step = 0 }, 1_000_000, null);
        try testing.expectEqual(@as(u32, 1), t.written);
        try testing.expectEqual(@as(u64, 0), t.failures);
        try testing.expect(!hc.diskOwed());
    }

    var reopened = try ModuleDiskTest.init(&tmp, 4);
    defer reopened.deinit();
    try testing.expectEqual(@as(u32, 1), reopened.moduleCommittedCount());
    const restored = reopened.sessionTip(7) orelse return error.TestExpectedTip;
    try testing.expectEqual(@as(usize, 512), restored.n);
    try testing.expect(reopened.disk.?.moduleByBoundary(restored.id, restored.n) != null);
}

test "HotPrefixCache: unloadPersist flushes a quiet-window native entry to SSD so it survives unload" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];

    const toks = testThreeSessions();
    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testFillCache(&cache, s, 2, 600);

    {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 8, 0);
        hc.native_quiet_ms = 60_000;
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-unload-native", 0, 128);
        defer hc.deinit();
        try testOwedSessions(&hc, &cache, &toks, s);
        try testing.expectEqual(FlushResult.quiet, hc.flushOwedSlice(s));

        var now: i64 = 0;
        const t = unloadPersist(&hc, s, TestStepClock{ .now = &now, .step = 1 }, 1_000_000, null);
        try testing.expectEqual(@as(u32, 3), t.written);
        try testing.expectEqual(@as(u64, 0), t.failures);
        try testing.expect(!hc.diskOwed());
    }

    var reopened = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "fp-unload-native", 0, 128);
    defer reopened.deinit();
    for (&toks) |*k| try testing.expect(testWholeOnDisk(&reopened, &cache, k));
}

test "unload stops after a shutdown deadline arrives mid-flush" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var hc = try ModuleDiskTest.init(&tmp, 1);
    defer hc.deinit();
    const ids = ModuleDiskTest.ids(7);
    var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
    _ = try snap.put(&hc, binding, &.{});
    hc.disk.?.writer.?.setPaused(true);
    const cpu = mlx.weightLoadStream();
    defer _ = mlx.mlx_stream_free(cpu);
    var deadline = std.atomic.Value(i64).init(0);
    const Clock = struct {
        now: i64 = 0,
        deadline: *std.atomic.Value(i64),

        pub fn nowMs(self: *@This()) i64 {
            defer self.now += 10;
            if (self.now == 10) self.deadline.store(15, .release);
            return self.now;
        }
    };
    var clock: Clock = .{ .deadline = &deadline };
    const t = unloadPersist(&hc, cpu, &clock, 45_000, &deadline);
    try testing.expect(clock.now < 100);
    try testing.expectEqual(@as(u32, 0), t.written);
    try testing.expectEqual(@as(u32, 1), t.left_deadline);
    try testing.expectEqual(@as(u64, 512 * 4), hc.disk.?.bytes_persisted);
    try testing.expectEqual(@as(u64, 1), hc.module_export_losses_total);
    try testing.expect(!hc.disk_dirty);
    hc.disk.?.writer.?.setPaused(false);
}

test "HotPrefixCache module: dropSupersededTails is scoped to session and newer boundary_seq" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 8);
    defer cache.deinit();
    const dense = kv_quant.KVQuantConfig.dense;

    // Two sessions with identical prompt 1..5 (e.g. shared chat-template token at tail_from - 1).
    var b_77: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    var tail_77: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 6 }, .key = 21 };
    var b_78: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    var tail_78: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 9 }, .key = 24 };
    const seq_77 = (try b_77.putSession(&cache, binding, &.{}, 77)).ok.seq;
    _ = try cache.commitModuleTail(binding, &tail_77, tail_77.ids, tail_77.key, &.{}, false, dense, 0, 77, 5, seq_77);
    const seq_78 = (try b_78.putSession(&cache, binding, &.{}, 78)).ok.seq;
    _ = try cache.commitModuleTail(binding, &tail_78, tail_78.ids, tail_78.key, &.{}, false, dense, 0, 78, 5, seq_78);

    // Session 78's tail must not drop session 77's live decode-end tail.
    try testing.expectEqual(@as(usize, 0), tail_77.frees);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 6 }, cache.ramTailOfTip(cache.sessionTip(77).?, 77).?.tokens);

    // Session 77's own newer boundary + tail supersedes 77's older tail, and an out-of-order older tail does not drop it.
    var b_77_2: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    const seq_77_2 = (try b_77_2.putSession(&cache, binding, &.{}, 77)).ok.seq;
    var tail_77_2: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 8 }, .key = 23 };
    _ = try cache.commitModuleTail(binding, &tail_77_2, tail_77_2.ids, tail_77_2.key, &.{}, false, dense, 0, 77, 5, seq_77_2);
    try testing.expectEqual(@as(usize, 1), tail_77.frees);
    try testing.expectEqual(@as(usize, 0), tail_78.frees);

    var late_77: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 7 }, .key = 22 };
    _ = try cache.commitModuleTail(binding, &late_77, late_77.ids, late_77.key, &.{}, false, dense, 0, 77, 5, seq_77);
    try testing.expectEqual(@as(usize, 0), tail_77_2.frees);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 8 }, cache.ramTailOfTip(cache.sessionTip(77).?, 77).?.tokens);

    // Identical generated tokens across sessions or out-of-order seqs must not evict via same-length replacement.
    var b_79: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
    var tail_79_same: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 8 }, .key = 23 };
    const seq_79 = (try b_79.putSession(&cache, binding, &.{}, 79)).ok.seq;
    _ = try cache.commitModuleTail(binding, &tail_79_same, tail_79_same.ids, tail_79_same.key, &.{}, false, dense, 0, 79, 5, seq_79);
    try testing.expectEqual(@as(usize, 0), tail_77_2.frees);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 8 }, cache.ramTailOfTip(cache.sessionTip(77).?, 77).?.tokens);

    var late_77_same: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 8 }, .key = 23 };
    _ = try cache.commitModuleTail(binding, &late_77_same, late_77_same.ids, late_77_same.key, &.{}, false, dense, 0, 77, 5, seq_77);
    try testing.expectEqual(@as(usize, 0), tail_77_2.frees);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5, 8 }, cache.ramTailOfTip(cache.sessionTip(77).?, 77).?.tokens);
}

test "HotPrefixCache module: prompt ladder thinning never evicts another session's decode-end tail" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    var cache = HotPrefixCache.init(testing.allocator, 16);
    defer cache.deinit();
    const dense = kv_quant.KVQuantConfig.dense;

    var seq_ids: [50]u32 = undefined;
    for (&seq_ids, 0..) |*id, i| id.* = @intCast(i + 1);
    var key20: u64 = 0;
    for (seq_ids[0..20]) |id| key20 += id;
    var key28: u64 = 0;
    for (seq_ids[0..28]) |id| key28 += id;
    var key29: u64 = 0;
    for (seq_ids[0..29]) |id| key29 += id;
    var key30: u64 = 0;
    for (seq_ids[0..30]) |id| key30 += id;
    var key40: u64 = 0;
    for (seq_ids[0..40]) |id| key40 += id;
    var key50: u64 = 0;
    for (seq_ids[0..50]) |id| key50 += id;

    var b78_20: ModuleFake.Snap = .{ .owner = &fake, .ids = seq_ids[0..20], .key = key20 };
    var b78_29: ModuleFake.Snap = .{ .owner = &fake, .ids = seq_ids[0..29], .key = key29 };
    var b78_40: ModuleFake.Snap = .{ .owner = &fake, .ids = seq_ids[0..40], .key = key40 };
    _ = try b78_20.putSession(&cache, binding, &.{}, 78);
    _ = try b78_29.putSession(&cache, binding, &.{}, 78);
    _ = try b78_40.putSession(&cache, binding, &.{}, 78);

    var b77_28: ModuleFake.Snap = .{ .owner = &fake, .ids = seq_ids[0..28], .key = key28 };
    var t77_30: ModuleFake.Snap = .{ .owner = &fake, .ids = seq_ids[0..30], .key = key30 };
    const seq_77 = (try b77_28.putSession(&cache, binding, &.{}, 77)).ok.seq;
    _ = try cache.commitModuleTail(binding, &t77_30, t77_30.ids, t77_30.key, &.{}, false, dense, 0, 77, 29, seq_77);

    // Session 78's 50-token boundary triggers ladder thinning across 20, 29, 40; 77's 30-token tail must survive.
    var b78_50: ModuleFake.Snap = .{ .owner = &fake, .ids = seq_ids[0..50], .key = key50 };
    _ = try b78_50.putSession(&cache, binding, &.{}, 78);
    try testing.expectEqual(@as(usize, 0), t77_30.frees);
    try testing.expectEqualSlices(u32, seq_ids[0..30], cache.ramTailOfTip(cache.sessionTip(77).?, 77).?.tokens);
}

test "HotPrefixCache module: claimCovering checks session tip even when older boundary left RAM or lives on SSD" {
    var fake: ModuleFake = .{};
    var bound: plugin_driver.Bound = undefined;
    var xfm: transformer_mod.Transformer = undefined;
    const binding = fake.bind(&bound, &xfm);
    const dense = kv_quant.KVQuantConfig.dense;

    // Subcase A: B1 evicted from RAM while session tip is B2 in RAM.
    {
        var cache = HotPrefixCache.init(testing.allocator, 8);
        defer cache.deinit();
        var b1: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4 }, .key = 10 };
        var b2: ModuleFake.Snap = .{ .owner = &fake, .ids = &.{ 1, 2, 3, 4, 5, 6 }, .key = 21 };
        _ = try b1.putSession(&cache, binding, &.{}, 7);
        const seq_2 = (try b2.putSession(&cache, binding, &.{}, 7)).ok.seq;
        const tip_2 = cache.sessionTip(7).?;
        for (cache.entries.items, 0..) |e, i| if (e.tokens.len == 4) {
            cache.evictAt(i, "test");
            break;
        };
        const claim = cache.claimCovering(binding, b1.ids, &.{}, false, dense, 7) orelse return error.TestExpectedClaim;
        try testing.expectEqual(@as(u64, 0), claim.seq);
        try testing.expectEqual(tip_2.id, cache.sessionTip(7).?.id);
        try testing.expectEqual(seq_2, cache.sessionTip(7).?.seq);
    }

    // Subcase B: current tip persisted to SSD and evicted from RAM; repeat import must not bump seq.
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        const cpu = mlx.weightLoadStream();
        defer _ = mlx.mlx_stream_free(cpu);
        var hc = try ModuleDiskTest.init(&tmp, 4);
        defer hc.deinit();
        const ids = ModuleDiskTest.ids(7);
        var snap = ModuleDiskTest.snap(&fake, ids[0..512]);
        _ = try snap.putSession(&hc, binding, &.{}, 7);
        const tip_before = hc.sessionTip(7).?;
        try ModuleDiskTest.finish(&hc, cpu);
        for (hc.entries.items, 0..) |e, i| if (e.tokens.len == 512) {
            hc.evictAt(i, "test");
            break;
        };
        const claim = hc.claimCovering(binding, ids[0..512], &.{}, false, dense, 7) orelse return error.TestExpectedClaim;
        try testing.expectEqual(@as(u64, 0), claim.seq);
        try testing.expectEqual(tip_before.seq, hc.sessionTip(7).?.seq);
        var other_variant = binding;
        other_variant.variant = 99;
        try testing.expectEqual(@as(?ModuleCommit, null), hc.claimCovering(other_variant, ids[0..512], &.{}, false, dense, 7));
        try testing.expectEqual(tip_before.seq, hc.sessionTip(7).?.seq);
    }
}

test "SSD spec sidecar: decode-end MTP restores the missing row after restart" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const io = testing.io;
    const s = mlx.gpuStream();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i);
    const row = [_]f32{ 1.25, -3.5, 2, 7 };
    // Upgrade a legacy sidecar only with a carry for the same history.
    for ([_]u32{ 600, 550, 600 }, 0..) |len, pass| {
        var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        defer hc.deinit();
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, root, "carry", 0, 128);
        var trunk = try KVCache.init(testing.allocator, 1);
        defer trunk.deinit();
        try testFillCache(&trunk, s, 1, len);
        var hist = try KVCache.init(testing.allocator, 1);
        defer hist.deinit();
        try testFillCache(&hist, s, 1, len - 1);
        const tail = mlx.mlx_array_new_data(&row, &[_]c_int{ 1, 1, 4 }, 3, .float32);
        defer _ = mlx.mlx_array_free(tail);
        _ = try hc.commitWithSsm(&trunk, tokens[0..len], false, null, null, .{ .cache = &hist, .base_pos = 0, .tail_hidden = if (pass == 0) null else tail });
        hc.flushPendingDisk(s);
        try testing.expect(!hc.disk_dirty);
        try testing.expectEqual(599, hc.disk.?.entries.items[0].spec_mtp.?.step);
    }
    var tier = try kv_disk_cache.DiskTier.init(testing.allocator, io, root, "carry", 0, 128);
    defer tier.deinit();
    var dst = try KVCache.init(testing.allocator, 1);
    defer dst.deinit();
    var base: usize = 99;
    var tail: mlx.mlx_array = .{ .ctx = null };
    defer if (tail.ctx != null) {
        _ = mlx.mlx_array_free(tail);
    };
    const idx = tier.bestMatch(&tokens, false, dst.config, &.{}).?.idx;
    const target = DflashTarget{ .cache = &dst, .base_pos = &base, .tail_hidden = &tail };
    try testing.expectEqual(@as(?usize, 0), HotPrefixCache.diskRestoreSpec(&tier, idx, target, 600, s, .mtp));
    try testing.expectEqual(599, dst.step);
    try testing.expect(tail.ctx != null);
    try testing.expectEqualSlices(c_int, &.{ 1, 1, 4 }, mlx.getShape(tail));
    const got = mlx.mlx_array_data_float32(tail) orelse return error.NoData;
    try testing.expectEqualSlices(f32, &row, got[0..row.len]);

    _ = mlx.mlx_array_free(tail);
    tail = .{ .ctx = null };
    tier.entries.items[idx].spec_mtp.?.tail_width += 1;
    try testing.expectEqual(@as(?usize, null), HotPrefixCache.diskRestoreSpec(&tier, idx, target, 600, s, .mtp));
    try testing.expectEqual(@as(?usize, 0), HotPrefixCache.diskRestoreSpec(&tier, idx, target, 599, s, .mtp));
}

test "Qwen4 canonical short checkpoint: donor and replace inherit only actual short restore provenance" {
    const s = mlx.gpuStream();
    const a = testing.allocator;
    var shared: [20]u32 = undefined;
    for (&shared, 0..) |*t, i| t.* = @intCast(i + 1);
    const first = shared ++ [_]u32{ 200, 201 };
    const fork = shared ++ [_]u32{ 210, 211 };
    const extension = first ++ [_]u32{ 220, 221 };
    var src = pcBuildHybrid(s, 100.0, 500.0);
    defer pcFreeHybrid(&src);
    for ([_]bool{ false, true }) |replace| {
        for ([_]usize{ 0, 8, 16, 20 }) |matched| {
            var hc = HotPrefixCache.initWithMem(a, 4, 0);
            defer hc.deinit();
            hc.require_short_checkpoint_provenance = true;
            hc.ssm_checkpoint_max = 8;
            var original = try KVCache.init(a, 3);
            defer original.deinit();
            try testFillCache(&original, s, 3, first.len);
            const old_cps = try a.alloc(SSMCheckpoint, 3);
            for ([_]usize{ 8, 16, 20 }, old_cps) |pos, *cp|
                cp.* = try transformer_mod.captureSsmCheckpoint(a, &src, pos, s);
            _ = try hc.commitWithMediaStateRestored(&original, &first, false, &.{}, 0, old_cps, null, null, first.len, null, .{});
            const donor_id = hc.entries.items[0].id;
            const next_ids: []const u32 = if (replace) &extension else &fork;
            var next_cache = try KVCache.init(a, 3);
            defer next_cache.deinit();
            try testFillCache(&next_cache, s, 3, @intCast(next_ids.len));
            const new_cps = try a.alloc(SSMCheckpoint, 1);
            new_cps[0] = try transformer_mod.captureSsmCheckpoint(a, &src, next_ids.len, s);
            _ = try hc.commitWithMediaStateRestored(&next_cache, next_ids, false, &.{}, 0, new_cps, null, null, next_ids.len, null, .{
                .entry_id = if (matched > 0) donor_id else 0,
                .matched = matched,
            });
            const entry = for (hc.entries.items) |*e| {
                if (std.mem.eql(u32, e.tokens, next_ids)) break e;
            } else return error.TestUnexpectedResult;
            const cps = entry.ssm_checkpoints orelse return error.TestUnexpectedResult;
            // No short state inherited from cold or long-restored KV. A known short
            // restore preserves only positions it actually restored. Long checkpoints
            // and the new checkpoint are unaffected on both donor and replace paths.
            const want: []const usize = switch (matched) {
                8 => &.{ 8, 20, next_ids.len },
                16 => &.{ 8, 16, 20, next_ids.len },
                else => &.{ 20, next_ids.len },
            };
            try testing.expectEqual(want.len, cps.len);
            for (want, cps) |p, cp| try testing.expectEqual(p, cp.pos);
        }
    }
}

test "Qwen4 canonical short checkpoint: unproven incoming short state is stripped, longer state preserved" {
    const s = mlx.gpuStream();
    const a = testing.allocator;
    var ids: [32]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast(i + 1);
    var src = pcBuildHybrid(s, 100.0, 500.0);
    defer pcFreeHybrid(&src);
    for ([_]bool{ false, true }) |guard| {
        for ([_]bool{ false, true }) |has_long| {
            var hc = HotPrefixCache.initWithMem(a, 4, 0);
            defer hc.deinit();
            hc.require_short_checkpoint_provenance = guard;
            var cache = try KVCache.init(a, 3);
            defer cache.deinit();
            try testFillCache(&cache, s, 3, ids.len);
            const cps = try a.alloc(SSMCheckpoint, if (has_long) 2 else 1);
            cps[0] = try transformer_mod.captureSsmCheckpoint(a, &src, 8, s);
            if (has_long) cps[1] = try transformer_mod.captureSsmCheckpoint(a, &src, 20, s);
            _ = try hc.commitWithMediaState(&cache, &ids, false, &.{}, 0, cps, null, null, ids.len, null);
            const want: []const usize = if (guard)
                (if (has_long) &.{20} else &.{})
            else
                (if (has_long) &.{ 8, 20 } else &.{8});
            const kept = hc.entries.items[0].ssm_checkpoints orelse &.{};
            try testing.expectEqual(want.len, kept.len);
            for (want, kept) |p, cp| try testing.expectEqual(p, cp.pos);
        }
    }
}


test "Qwen4 canonical short checkpoint: allocation failures release every cloned share" {
    const a = testing.allocator;
    const s = mlx.gpuStream();
    var src = pcBuildHybrid(s, 100.0, 500.0);
    defer pcFreeHybrid(&src);
    var cps: [2]SSMCheckpoint = undefined;
    cps[0] = try transformer_mod.captureSsmCheckpoint(a, &src, 8, s);
    defer cps[0].deinit(a);
    cps[1] = try transformer_mod.captureSsmCheckpoint(a, &src, 20, s);
    defer cps[1].deinit(a);
    const Run = struct {
        fn run(alloc: std.mem.Allocator, input: []const SSMCheckpoint) !void {
            const out = (try HotPrefixCache.cloneCheckpointsFilteredUpTo(alloc, input, 32, null, 8)).?;
            defer {
                for (out) |*cp| cp.deinit(alloc);
                alloc.free(out);
            }
            try testing.expectEqual(@as(usize, 2), out.len);
        }
    };
    try testing.checkAllAllocationFailures(a, Run.run, .{ @as([]const SSMCheckpoint, &cps) });
}

test "Qwen4 canonical short checkpoint: allocation failures preserve cache ownership on replace" {
    const a = testing.allocator;
    const s = mlx.gpuStream();
    var src = pcBuildHybrid(s, 100.0, 500.0);
    defer pcFreeHybrid(&src);
    var ids: [24]u32 = undefined;
    for (&ids, 0..) |*token, i| token.* = @intCast(i + 1);
    var failures: usize = 0;
    var reached_success = false;
    for (0..32) |fail_index| {
        var hc = HotPrefixCache.initWithMem(a, 4, 0);
        defer hc.deinit();
        hc.require_short_checkpoint_provenance = true;
        hc.ssm_checkpoint_max = 8;
        var old_cache = try KVCache.init(a, 3);
        defer old_cache.deinit();
        try testFillCache(&old_cache, s, 3, 22);
        const old = try a.alloc(SSMCheckpoint, 2);
        old[0] = try transformer_mod.captureSsmCheckpoint(a, &src, 8, s);
        old[1] = try transformer_mod.captureSsmCheckpoint(a, &src, 20, s);
        _ = try hc.commitWithMediaStateRestored(&old_cache, ids[0..22], false, &.{}, 0, old, null, null, 22, null, .{});
        const prior_bytes = hc.current_kv_bytes;
        var next_cache = try KVCache.init(a, 3);
        defer next_cache.deinit();
        try testFillCache(&next_cache, s, 3, 24);
        const next = try a.alloc(SSMCheckpoint, 1);
        next[0] = try transformer_mod.captureSsmCheckpoint(a, &src, 24, s);
        var failing = testing.FailingAllocator.init(a, .{ .fail_index = fail_index, .resize_fail_index = 0 });
        hc.allocator = failing.allocator();
        const result = hc.commitWithMediaStateRestored(&next_cache, &ids, false, &.{}, 0, next, null, null, 24, null, .{});
        hc.allocator = a;
        try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
        const entry = &hc.entries.items[0];
        if (result) |status| {
            try testing.expectEqual(CommitStatus{ .ok = 24 }, status);
            try testing.expectEqualSlices(u32, &ids, entry.tokens);
            var cp_bytes: u64 = 0;
            if (entry.ssm_checkpoints) |cps| for (cps) |*cp| {
                try testing.expect(cp.pos > 16);
                cp_bytes += ssmCheckpointBytes(cp);
            };
            try testing.expectEqual(cp_bytes, entry.ssm_bytes);
            try testing.expectEqual(entry.kv_bytes, hc.current_kv_bytes);
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            try testing.expectEqualSlices(u32, ids[0..22], entry.tokens);
            try testing.expectEqual(prior_bytes, hc.current_kv_bytes);
            try testing.expectEqual(@as(usize, 2), entry.ssm_checkpoints.?.len);
        }
        if (!failing.has_induced_failure) {
            reached_success = true;
            break;
        }
        failures += 1;
    }
    try testing.expect(reached_success and failures >= 3);
}
