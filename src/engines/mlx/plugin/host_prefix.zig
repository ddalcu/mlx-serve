//! Prompt states of a model whose KV and recurrent layers the host keeps, behind the `AuxHooks` a module plugin
//! supplies itself. A tensor group's ranks each hold their own part, so the prefix cache mirrors both the same way.
const std = @import("std");
const abi = @import("../../../abi/plugin.zig");
const mlx = @import("../../../mlx/ffi.zig");
const cache_ops = @import("../kv/cache_ops.zig");
const KVCacheSnapshot = @import("../kv/cache.zig").KVCacheSnapshot;
const ssm = @import("../ssm/entry.zig");
const checkpoint = @import("../ssm/checkpoint.zig");
const log = @import("../../../sdk/util/log.zig");
const ssmSnapshotBackoff = @import("../generate/prefill_chunk.zig").ssmSnapshotBackoff;

const HostPrefix = @This();

allocator: std.mem.Allocator,
s: mlx.mlx_stream,
live: std.AutoHashMapUnmanaged(u32, Live) = .empty,
/// Every rank's model reads a prompt's end in one step and files the state it passes on the way (`Caps.folds_prompt_tail`).
folds: bool = false,

const Live = struct {
    at: cache_ops.Slot,
    /// The prompt whose state is wanted; empty once it is handed over, or for none.
    prompt: []u32 = &.{},
    /// Where that state stands, 0 before a step reached it. The KV rows up to here stay in the live cache, so only what
    /// the next step replaces is held: the recurrent states, and the whole cache where a ring may drop rows.
    n: usize = 0,
    states: []ssm.SSMCacheEntrySnapshot = &.{},
    rings: ?KVCacheSnapshot = null,
};

const Snapshot = struct {
    allocator: std.mem.Allocator,
    ids: []u32,
    kv: KVCacheSnapshot,
    ssm: []ssm.SSMCacheEntrySnapshot,

    fn from(h: abi.Handle) *Snapshot {
        return @ptrCast(@alignCast(h.?));
    }

    fn destroy(snap: *Snapshot) void {
        const a = snap.allocator;
        snap.kv.deinit();
        for (snap.ssm) |*e| ssm.ssmSnapshotDeinit(e);
        a.free(snap.ssm);
        a.free(snap.ids);
        a.destroy(snap);
    }

    /// KV rows can be dropped off the end. A recurrent state or a ring stands only where it was taken.
    fn holds(snap: *const Snapshot, pos: u64) bool {
        if (pos == snap.ids.len) return true;
        for (snap.kv.entries) |e| if (e.window != 0) return false;
        return pos > 0 and pos < snap.ids.len and snap.ssm.len == 0;
    }

    fn bytes(snap: *const Snapshot) u64 {
        var total = snap.kv.bytes();
        for (snap.ssm) |e| for ([_]mlx.mlx_array{ e.conv_state, e.ssm_state, e.aux_state, e.qsa_pooled }) |a| {
            total += ssm.arrayBytes(a);
        };
        return total;
    }
};

pub fn deinit(h: *HostPrefix) void {
    var it = h.live.valueIterator();
    while (it.next()) |l| h.disarm(l);
    h.live.deinit(h.allocator);
}

fn disarm(h: *HostPrefix, l: *Live) void {
    h.allocator.free(l.prompt);
    for (l.states) |*e| ssm.ssmSnapshotDeinit(e);
    h.allocator.free(l.states);
    if (l.rings) |*kv| kv.deinit();
    l.* = .{ .at = l.at };
}

/// Names the caches `slot` runs in, before its prompt is restored or begun.
pub fn bind(h: *HostPrefix, slot: u32, at: cache_ops.Slot) !void {
    const e = try h.live.getOrPut(h.allocator, slot);
    if (e.found_existing) e.value_ptr.at = at else e.value_ptr.* = .{ .at = at };
}

pub fn release(h: *HostPrefix, slot: u32) void {
    var e = h.live.fetchRemove(slot) orelse return;
    h.disarm(&e.value);
}

/// Where a prompt's state is wanted: as far before its end as the generator holds a recurrent model's checkpoint, since
/// the next turn often leaves the prompt within its last tokens.
pub fn target(prompt_len: usize) usize {
    return prompt_len - 1 - ssmSnapshotBackoff(true, prompt_len - 1, false);
}

/// Called before every step of `slot`, which starts at `pos`. The first one at or past the target fixes the state: a KV
/// cache can be cut back to it, a recurrent layer or a ring stands where it is.
pub fn reach(h: *HostPrefix, slot: u32, at: *const cache_ops.Slot, pos: usize) void {
    const l = h.live.getPtr(slot) orelse return;
    if (l.prompt.len == 0 or l.n != 0) return;
    const want = target(l.prompt.len);
    if (pos < want) return;
    if (pos >= l.prompt.len) return h.disarm(l);
    h.fix(l, at, want, pos) catch h.disarm(l);
}

/// One step of a model that `folds` past its prompt's target, and the state the model files there.
pub const Fold = struct {
    l: *Live,
    spans: [2]u64,
    at: cache_ops.Slot,
    handles: [1]abi.Handle = undefined,
    filed: std.ArrayList(checkpoint.SSMCheckpoint) = .empty,
    files: checkpoint.PromptCheckpoints = undefined,
    sink: cache_ops.CheckpointSink = undefined,
};

/// Where the step `f` runs past its prompt's target and to the prompt's end, asks the model for the state at the target;
/// `keep` takes it after the step. Each rank holds the prompt and sees the same steps, so all of them ask for the same
/// place, and none does when rank zero reads the last token alone.
pub fn fold(h: *HostPrefix, f: *abi.Forward, into: *Fold) bool {
    f.prompt_spans = .{};
    f.ssm_checkpoints = .{};
    const l = h.live.getPtr(f.slots.slice()[0]) orelse return false;
    const pos: usize = f.positions.slice()[0];
    if (l.prompt.len <= pos + 1 or l.n != 0) return false;
    // The end of the generator's chunk loop, which reads a restored rest within the backoff as one span.
    const rest = l.prompt.len - 1 - pos;
    const want = pos + rest - ssmSnapshotBackoff(true, rest, pos != 0);
    const end = pos + f.rows;
    if (want == pos or want >= end or end != l.prompt.len) return false;
    const at: *const cache_ops.Slot = @ptrCast(@alignCast(f.caches.slice()[0].?));
    into.* = .{ .l = l, .spans = .{ want, end }, .at = at.* };
    f.prompt_spans = .of(&into.spans);
    // KV rows alone are cut back to the target.
    if (at.ssm.len == 0) return true;
    into.files = .{ .allocator = h.allocator, .list = &into.filed, .positions = into.spans[0..1], .layers = at.ssm.len, .s = h.s };
    into.sink = into.files.sink();
    into.at.checkpoints = &into.sink;
    into.handles = .{into.at.handle()};
    f.caches = .of(&into.handles);
    f.ssm_checkpoints = .of(into.spans[0..1]);
    return true;
}

/// Ends a `fold`'s step. A prompt whose state the model did not file is not kept, nor one whose step failed.
pub fn keep(h: *HostPrefix, from: *Fold, ok: bool) void {
    defer {
        for (from.filed.items) |*cp| cp.deinit(h.allocator);
        from.filed.deinit(h.allocator);
    }
    if (!ok) return h.disarm(from.l);
    if (from.at.ssm.len != 0) {
        const cp = from.filed.pop() orelse {
            log.warn("[prefill] no state was filed at {d}: the prompt is not saved\n", .{from.spans[0]});
            return h.disarm(from.l);
        };
        from.l.states = cp.layers;
    }
    from.l.n = @intCast(from.spans[0]);
}

fn fix(h: *HostPrefix, l: *Live, at: *const cache_ops.Slot, want: usize, pos: usize) !void {
    const ringed = for (at.kv.entries) |e| {
        if (e.window != 0) break true;
    } else false;
    if (ringed) l.rings = try at.kv.snapshot();
    l.states = try h.allocator.alloc(ssm.SSMCacheEntrySnapshot, at.ssm.len);
    for (l.states, at.ssm) |*d, *e| d.* = ssm.ssmSnapshot(e);
    l.n = if (ringed or at.ssm.len != 0) pos else want;
}

/// The state of `l`'s prompt, which it gives up. It shares the live KV buffers: the slot's next append copies them.
fn take(h: *HostPrefix, l: *Live) !*Snapshot {
    const a = h.allocator;
    const snap = try a.create(Snapshot);
    errdefer a.destroy(snap);
    const ids = try a.dupe(u32, l.prompt[0..l.n]);
    errdefer a.free(ids);
    snap.* = .{ .allocator = a, .ids = ids, .kv = l.rings orelse try l.at.kv.snapshot(), .ssm = l.states };
    l.rings = null;
    l.states = &.{};
    return snap;
}

fn install(h: *HostPrefix, at: cache_ops.Slot, snap: *const Snapshot, pos: usize) !void {
    if (at.kv.entries.len != snap.kv.entries.len or at.ssm.len != snap.ssm.len) return error.CacheShapeMismatch;
    try at.kv.restore(&snap.kv);
    try at.kv.truncate(pos, h.s);
    for (at.ssm, snap.ssm) |*e, *from| {
        ssm.ssmFreeSpecCapture(e);
        try ssm.ssmRestore(e, from);
    }
}

fn clear(at: cache_ops.Slot) !void {
    try at.kv.reinit(@intCast(at.kv.entries.len), at.kv.config);
    const empty: ssm.SSMCacheEntrySnapshot = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
    for (at.ssm) |*e| {
        ssm.ssmFreeSpecCapture(e);
        try ssm.ssmRestore(e, &empty);
    }
}

fn keyOf(ids: []const u32) u64 {
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ids));
}

const Hooks = struct {
    const Verdict = abi.Verdict;

    fn host(m: *anyopaque) *HostPrefix {
        return @ptrCast(@alignCast(m));
    }

    fn unsupported() Verdict {
        return .refuse(.unsupported, "the host's prompt states stay in memory");
    }

    fn reserve(_: *anyopaque, _: u32, _: u64) callconv(.c) Verdict {
        return .ok;
    }

    fn commit(_: *anyopaque, _: u32, _: u64) callconv(.c) Verdict {
        return .ok;
    }

    fn snapshot(m: *anyopaque, slot: u32, out: *abi.Handle) callconv(.c) Verdict {
        out.* = null;
        const h = host(m);
        const l = h.live.getPtr(slot) orelse return .ok;
        if (l.n == 0) return .ok;
        defer h.disarm(l);
        out.* = h.take(l) catch return .refuse(.failed, "no memory for the prompt state");
        return .ok;
    }

    fn restoreAt(m: *anyopaque, slot: u32, snap: abi.Handle, pos: u64) callconv(.c) Verdict {
        const h = host(m);
        const from = Snapshot.from(snap);
        const l = h.live.getPtr(slot) orelse return .refuse(.unsupported, "no caches are named for this slot");
        if (!from.holds(pos)) return .refuse(.unsupported, "a prompt state is restored where it was taken");
        h.install(l.at, from, pos) catch return .refuse(.unsupported, "the caches did not take the prompt state");
        return .ok;
    }

    fn slice(_: *anyopaque, _: abi.Handle, _: u64, out: *abi.Handle) callconv(.c) Verdict {
        out.* = null;
        return unsupported();
    }

    fn handoff(_: *anyopaque, _: u32, _: u32) callconv(.c) Verdict {
        return unsupported();
    }

    fn free(_: *anyopaque, snap: abi.Handle) callconv(.c) void {
        Snapshot.from(snap).destroy();
    }

    fn bytes(_: *anyopaque, snap: abi.Handle) callconv(.c) u64 {
        return Snapshot.from(snap).bytes();
    }

    fn enabled(_: *anyopaque) callconv(.c) bool {
        return true;
    }

    fn describe(_: *anyopaque, snap: abi.Handle, out: *abi.AuxSnapshotInfo) callconv(.c) Verdict {
        const ids = Snapshot.from(snap).ids;
        out.* = .{ .n = ids.len, .ids = .of(ids), .prefix_key = keyOf(ids) };
        return .ok;
    }

    fn prefixKey(_: *anyopaque, ids: abi.Span(u32), media: abi.Array, out: *u64) callconv(.c) Verdict {
        if (media.ctx != null) return .refuse(.unsupported, "a prompt with media is not kept");
        out.* = keyOf(ids.slice());
        return .ok;
    }

    fn beginPrompt(m: *anyopaque, slot: u32, prompt: abi.Span(u32), _: abi.Array, restored_at: u64, capture: bool) callconv(.c) Verdict {
        const h = host(m);
        const l = h.live.getPtr(slot) orelse return .refuse(.unsupported, "no caches are named for this slot");
        h.disarm(l);
        if (restored_at == 0) {
            clear(l.at) catch return .refuse(.unsupported, "the caches were not reset");
        } else if (l.at.kv.step != restored_at) return .refuse(.unsupported, "the caches do not stand where the prompt resumes");
        // Without a copy of the prompt its state is not taken; it is read all the same.
        if (capture and prompt.len > 1) l.prompt = h.allocator.dupe(u32, prompt.slice()) catch &.{};
        return .ok;
    }

    fn importPlan(_: *anyopaque, _: abi.Str, _: *u64) callconv(.c) Verdict {
        return unsupported();
    }

    fn exportArrays(_: *anyopaque, _: abi.Handle, _: *abi.AuxExport) callconv(.c) Verdict {
        return unsupported();
    }

    fn importArrays(_: *anyopaque, _: abi.Span(u32), _: abi.Str, _: abi.Span(abi.AuxTensor), out: *abi.Handle) callconv(.c) Verdict {
        out.* = null;
        return unsupported();
    }
};

pub const hooks: abi.AuxHooks = .{
    .reserve = &Hooks.reserve,
    .commit = &Hooks.commit,
    .snapshot = &Hooks.snapshot,
    .restore_at = &Hooks.restoreAt,
    .slice = &Hooks.slice,
    .handoff = &Hooks.handoff,
    .free = &Hooks.free,
    .bytes = &Hooks.bytes,
    .enabled = &Hooks.enabled,
    .describe = &Hooks.describe,
    .prefix_key = &Hooks.prefixKey,
    .begin_prompt = &Hooks.beginPrompt,
    .import_plan = &Hooks.importPlan,
    .export_arrays = &Hooks.exportArrays,
    .import_arrays = &Hooks.importArrays,
};
