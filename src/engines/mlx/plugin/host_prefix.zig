//! Prompt states of a model whose KV and recurrent layers the host keeps, behind the `AuxHooks` a module plugin
//! supplies itself. A tensor group's ranks each hold their own part, so the prefix cache mirrors both the same way.
const std = @import("std");
const abi = @import("../../../abi/plugin.zig");
const mlx = @import("../../../mlx/ffi.zig");
const cache_ops = @import("../kv/cache_ops.zig");
const kv_cache = @import("../../../sdk/kv/cache.zig");
const KVCache = kv_cache.KVCache;
const KVCacheSnapshot = kv_cache.KVCacheSnapshot;
const ssm = @import("../ssm/entry.zig");
const checkpoint = @import("../ssm/checkpoint.zig");
const log = @import("../../../sdk/util/log.zig");
const sliding_ring = @import("../../../sdk/config/sliding_ring.zig");
const ssmSnapshotBackoff = @import("../generate/prefill_chunk.zig").ssmSnapshotBackoff;

const HostPrefix = @This();

allocator: std.mem.Allocator,
s: mlx.mlx_stream,
live: std.AutoHashMapUnmanaged(u32, Live) = .empty,
/// Every rank's model reads a prompt's end in one step and files the state it passes on the way (`Caps.folds_prompt_tail`).
folds: bool = false,
/// `sliding_ring.mark_spacing`; a field so a test can use short prompts.
spacing: usize = sliding_ring.mark_spacing,
/// `MOVE_BYTES`; a field for the same reason.
move_bytes: u64 = MOVE_BYTES,

const Live = struct {
    at: cache_ops.Slot,
    /// The prompt whose state is wanted; empty once it is handed over, or for none.
    prompt: []u32 = &.{},
    /// Where that state stands, 0 before a step reached it. The KV rows up to here stay in the live cache, so only what
    /// the next step replaces is held: the recurrent states, and the rings, which may drop rows. Holding a full layer's
    /// rows as well would have the next step copy the whole text, and keep both copies until the answer ends.
    n: usize = 0,
    states: []ssm.SSMCacheEntrySnapshot = &.{},
    rings: ?KVCacheSnapshot = null,
    /// The prompt and its answer, which the next snapshot covers instead of the prompt alone (`extend`). The prompt's
    /// own state stays until the slot goes: where the longer one is declined, it is saved after all.
    answered: []u32 = &.{},
    /// The rings at places along the tokens read so far, in order, those of the prompt it was restored from first. They
    /// outlive the prompt's own state: the answer's is saved with them too.
    marks: std.ArrayList(*Mark) = .empty,
    /// Where another saved prompt parts from this one, 0 for nowhere: the next prompt that shares as much starts there.
    branch: usize = 0,
    /// The most marks it may hold (`plan`).
    most: usize = max_marks,
    /// Where the last step began, or the prompt was restored.
    read: usize = 0,
    /// Where `restoreAt` last put the caches, until the prompt that goes on from there begins.
    restored: usize = 0,
    /// The prompt's `target`, kept once its state is handed over, or was not to be had.
    asked: usize = 0,

    fn unmark(l: *Live) void {
        for (l.marks.items) |m| m.drop();
        l.marks.clearRetainingCapacity();
    }
    /// No more marks: one left out would move those after it away from the other ranks'.
    fn full(l: *Live) void {
        l.most = l.marks.items.len;
    }
};

/// The rings as they stood after `n` tokens, the other layers left empty. The live rings drop those rows as they go on,
/// while the full layers keep theirs, so with a mark a prompt can be cut back to `n`. Prompts that share a start share
/// its marks.
const Mark = struct {
    allocator: std.mem.Allocator,
    n: usize,
    kv: KVCacheSnapshot,
    /// The whole buffers of the rings at a prompt's end, not a copy of the rows a cut reads: with as much slack before
    /// `n` as a ring has, and as large.
    end: bool = false,
    holders: usize = 1,

    /// Takes `kv` over, also where it fails.
    fn init(a: std.mem.Allocator, n: usize, kv: KVCacheSnapshot, end: bool) !*Mark {
        var own = kv;
        errdefer own.deinit();
        const m = try a.create(Mark);
        m.* = .{ .allocator = a, .n = n, .kv = own, .end = end };
        return m;
    }

    fn hold(m: *Mark) *Mark {
        m.holders += 1;
        return m;
    }

    fn drop(m: *Mark) void {
        m.holders -= 1;
        if (m.holders > 0) return;
        m.kv.deinit();
        m.allocator.destroy(m);
    }

    /// The furthest place at or before `pos` its rings hold the window for, 0 for none.
    fn stand(m: *const Mark, pos: usize) usize {
        const at = @min(pos, m.n);
        return if (at >= m.kv.ringFloor()) at else 0;
    }
};

/// The most marks one prompt keeps, those where prompts part included.
pub const max_marks = 64;

pub const Snapshot = struct {
    allocator: std.mem.Allocator,
    ids: []u32,
    kv: KVCacheSnapshot,
    ssm: []ssm.SSMCacheEntrySnapshot,
    /// In order; the last may be the prompt's end in an entry that goes on with its answer.
    marks: []*Mark = &.{},
    /// The prompt's `target`: what follows is its last tokens and its answer.
    asked: usize,

    fn from(h: abi.Handle) *Snapshot {
        return @ptrCast(@alignCast(h.?));
    }

    fn destroy(snap: *Snapshot) void {
        const a = snap.allocator;
        snap.kv.deinit();
        for (snap.marks) |m| m.drop();
        a.free(snap.marks);
        for (snap.ssm) |*e| ssm.ssmSnapshotDeinit(e);
        a.free(snap.ssm);
        a.free(snap.ids);
        a.destroy(snap);
    }

    /// The furthest place at or before `pos` this restores to, 0 for none. KV rows can be dropped off the end, as far
    /// back as a ring still holds the window; past that the marks serve. A recurrent state stands only where it was
    /// taken.
    fn stand(snap: *const Snapshot, pos: usize) usize {
        if (pos >= snap.ids.len) return snap.ids.len;
        if (snap.ssm.len != 0) return 0;
        if (pos >= snap.kv.ringFloor()) return pos;
        var best: usize = 0;
        for (snap.marks) |m| best = @max(best, m.stand(pos));
        return best;
    }

    /// Whether a request restored at `pos` leaves this prompt to others and copies the rows it shares: one that parts
    /// before `asked` is another conversation, and past an eighth left out the copy beats reading that again. A
    /// prompt without rings is moved.
    fn splits(snap: *const Snapshot, pos: usize) bool {
        const ringed = for (snap.kv.entries) |e| {
            if (e.window != 0) break true;
        } else false;
        return ringed and pos < snap.asked and snap.ids.len - pos > pos / 8;
    }

    /// Whether one of its states restores to every place from `low` to `high`.
    fn spans(snap: *const Snapshot, low: usize, high: usize) bool {
        if (snap.ssm.len != 0) return false;
        if (snap.kv.ringFloor() <= low and high <= snap.ids.len) return true;
        for (snap.marks) |m| if (m.kv.ringFloor() <= low and high <= m.n) return true;
        return false;
    }

    /// Tokens its full layers hold before a buffer grows. A ring drops rows and grows on its own.
    fn capacity(snap: *const Snapshot) u64 {
        var least: ?u64 = null;
        for (snap.kv.entries) |e| if (e.initialized and e.window == 0) {
            const n = e.prefix_len + KVCache.bufferCapacity(e.keys);
            least = @min(least orelse n, n);
        };
        return least orelse 0;
    }

    fn bytes(snap: *const Snapshot) u64 {
        var total = snap.kv.bytes();
        // Each prompt that shares a mark is billed for it: which of them goes last is not known.
        for (snap.marks) |m| total += m.kv.bytes();
        for (snap.ssm) |e| for ([_]mlx.mlx_array{ e.conv_state, e.ssm_state, e.aux_state, e.qsa_pooled }) |a| {
            total += ssm.arrayBytes(a);
        };
        return total;
    }
};

/// A saved prompt of at least this many bytes goes to the request that restores it instead of being copied for it,
/// unless that request parts from it early (`splits`).
pub const MOVE_BYTES: u64 = 1 << 30;

pub fn deinit(h: *HostPrefix) void {
    var it = h.live.valueIterator();
    while (it.next()) |l| h.forget(l);
    h.live.deinit(h.allocator);
}

fn disarm(h: *HostPrefix, l: *Live) void {
    h.allocator.free(l.prompt);
    for (l.states) |*e| ssm.ssmSnapshotDeinit(e);
    h.allocator.free(l.states);
    if (l.rings) |*kv| kv.deinit();
    h.allocator.free(l.answered);
    l.* = .{ .at = l.at, .marks = l.marks, .read = l.read, .restored = l.restored, .asked = l.asked };
}

/// `disarm`, with the marks along what the slot holds.
fn forget(h: *HostPrefix, l: *Live) void {
    h.disarm(l);
    l.unmark();
    l.marks.deinit(h.allocator);
    l.* = .{ .at = l.at };
}

/// Names the caches `slot` runs in, before its prompt is restored or begun.
pub fn bind(h: *HostPrefix, slot: u32, at: cache_ops.Slot) !void {
    const e = try h.live.getOrPut(h.allocator, slot);
    if (e.found_existing) e.value_ptr.at = at else e.value_ptr.* = .{ .at = at };
    at.kv.grow_at_once = true;
}

pub fn release(h: *HostPrefix, slot: u32) void {
    var e = h.live.fetchRemove(slot) orelse return;
    h.forget(&e.value);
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
    h.markTo(l, at, pos);
    const want = target(l.prompt.len);
    if (pos < want) return;
    if (pos >= l.prompt.len) return h.disarm(l);
    h.fix(l, at, want, pos) catch h.disarm(l);
}

/// Has the prompt just begun in `slot` leave a mark at `branch`, where another saved prompt parts from it, and hold `most`
/// marks, its first ones: a start is shared more often than what follows it. Every rank is told the same.
pub fn plan(h: *HostPrefix, slot: u32, branch: usize, most: usize) void {
    const l = h.live.getPtr(slot) orelse return;
    l.branch = branch;
    l.most = @min(most, max_marks);
    while (l.marks.items.len > l.most) l.marks.pop().?.drop();
}

/// Leaves the marks due up to `pos`, where the next step starts; the rings still hold every row of the last one. The
/// ranks see the same steps, so they leave the same marks. One without memory for a mark leaves no more in this prompt,
/// and a later restore there is refused on every rank.
fn markTo(h: *HostPrefix, l: *Live, at: *const cache_ops.Slot, pos: usize) void {
    defer l.read = pos;
    // A recurrent state is not cut.
    if (at.ssm.len != 0) return;
    const had_error = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_error);
    var low = l.read;
    while (l.marks.items.len < l.most) {
        const last = if (l.marks.getLastOrNull()) |m| m.n else 0;
        var want = last + sliding_ring.markGap(h.spacing, last);
        if (l.branch != 0) want = @min(want, l.branch);
        // Tokens read before this prompt began, or answered, left none.
        const n = @max(want, low);
        if (n > pos) return;
        const kv = (at.kv.ringTail(n, h.s) catch return l.full()) orelse {
            // Without rings, or a little after a restore in the slack of a mark: that left the window and less behind it.
            if (n >= l.read + sliding_ring.tail_slack) return;
            low = l.read + sliding_ring.tail_slack;
            continue;
        };
        if (n >= l.branch) l.branch = 0;
        const m = Mark.init(h.allocator, n, kv, false) catch return l.full();
        l.marks.append(h.allocator, m) catch {
            m.drop();
            return l.full();
        };
    }
}

/// Gives `l`, restored from `snap` at `pos`, the marks up to there, but none at a prompt's end: every turn would add one,
/// its buffers are several times larger, and the others leave no gap before it.
fn inherit(h: *HostPrefix, l: *Live, snap: *const Snapshot, pos: usize) void {
    l.unmark();
    for (snap.marks) |m| {
        if (m.n > pos or l.marks.items.len == max_marks) return;
        if (m.end) continue;
        l.marks.append(h.allocator, m) catch return;
        _ = m.hold();
    }
}

/// `l`'s marks, held once more, with room for one after them.
fn sharedMarks(h: *HostPrefix, l: *const Live, more: usize) ![]*Mark {
    const out = try h.allocator.alloc(*Mark, l.marks.items.len + more);
    for (l.marks.items, out[0..l.marks.items.len]) |m, *o| o.* = m.hold();
    return out;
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
    if (ringed) {
        const kv = try at.kv.snapshot();
        for (kv.entries) |*e| if (e.window == 0) {
            kv_cache.freeKVEntry(e);
            e.* = kv_cache.newEmptyKVEntry();
        };
        l.rings = kv;
    }
    l.states = try h.allocator.alloc(ssm.SSMCacheEntrySnapshot, at.ssm.len);
    for (l.states, at.ssm) |*d, *e| d.* = ssm.ssmSnapshot(e);
    l.n = if (ringed or at.ssm.len != 0) pos else want;
}

/// Has the next snapshot of `slot` end with its answer: `ids`, the prompt and what was read after it. Rows past them,
/// drafts that missed or a stop token, leave the caches. False, with nothing changed, where the caches hold less, or
/// hold a recurrent state, which has no way back to that end.
pub fn extend(h: *HostPrefix, slot: u32, ids: []const u32) bool {
    const l = h.live.getPtr(slot) orelse return false;
    if (l.at.ssm.len != 0) return false;
    if (l.prompt.len != 0 and (l.n == 0 or l.n > ids.len or !std.mem.eql(u32, l.prompt[0..l.n], ids[0..l.n]))) return false;
    for (l.at.kv.entries) |*e| if (e.initialized and e.offset < ids.len) return false;
    const own = h.allocator.dupe(u32, ids) catch return false;
    l.at.kv.truncate(ids.len, h.s) catch {
        h.allocator.free(own);
        return false;
    };
    h.allocator.free(l.answered);
    l.answered = own;
    return true;
}

/// Has the next snapshot of `slot` end at its prompt again, unless it is to hold `n` tokens and does with the answer.
pub fn settle(h: *HostPrefix, slot: u32, n: usize) void {
    const l = h.live.getPtr(slot) orelse return;
    if (l.answered.len == n) return;
    h.allocator.free(l.answered);
    l.answered = &.{};
}

/// Whether `snap` restores wherever `other` does, an earlier end of the same tokens.
pub fn covers(snap: abi.Handle, other: abi.Handle) bool {
    const a = Snapshot.from(snap);
    const b = Snapshot.from(other);
    for (b.marks) |m| if (!a.spans(m.kv.ringFloor(), m.n)) return false;
    return a.spans(b.kv.ringFloor(), b.ids.len);
}

/// `Snapshot.splits`.
pub fn splits(snap: abi.Handle, pos: usize) bool {
    return Snapshot.from(snap).splits(pos);
}

/// The furthest place at or before `pos` that `snap` restores to, 0 for none.
pub fn reaches(snap: abi.Handle, pos: usize) usize {
    return Snapshot.from(snap).stand(pos);
}

/// The state of `l`'s prompt, which it gives up. It shares the live KV buffers: the slot's next append copies them.
fn take(h: *HostPrefix, l: *Live) !*Snapshot {
    const a = h.allocator;
    const snap = try a.create(Snapshot);
    errdefer a.destroy(snap);
    const ids = try a.dupe(u32, l.prompt[0..l.n]);
    errdefer a.free(ids);
    const marks = try h.sharedMarks(l, 0);
    errdefer {
        for (marks) |m| m.drop();
        a.free(marks);
    }
    var kv = try l.at.kv.snapshot();
    // The full layers end at the prompt too: counted to the answer's end, a long one has the next turn take the buffer
    // for one much too large, and copy it (`restoredOversized`).
    for (kv.entries) |*e| if (e.initialized and e.window == 0 and l.n >= e.prefix_len) {
        e.offset = @min(e.offset, l.n);
    };
    kv.step = @min(kv.step, l.n);
    // The rings as they stood at the prompt's end.
    if (l.rings) |*held| {
        for (kv.entries, held.entries) |*e, *r| if (r.window != 0) std.mem.swap(kv_cache.KVCacheEntry, e, r);
        held.deinit();
    }
    snap.* = .{ .allocator = a, .ids = ids, .kv = kv, .ssm = l.states, .marks = marks, .asked = l.asked };
    l.rings = null;
    l.states = &.{};
    return snap;
}

/// `take` of the prompt with its answer. The live request keeps its prompt's own state.
fn takeAnswered(h: *HostPrefix, l: *Live) !*Snapshot {
    const a = h.allocator;
    const snap = try a.create(Snapshot);
    errdefer a.destroy(snap);
    // The answer moves the live rings on, and a next turn may leave it further back than they reach.
    const end: ?*Mark = if (l.rings) |held| end: {
        var at = l.at.kv.*;
        at.entries = held.entries;
        break :end try Mark.init(a, l.n, try at.snapshot(), true);
    } else null;
    errdefer if (end) |m| m.drop();
    var kv = try l.at.kv.snapshot();
    errdefer kv.deinit();
    const marks = try h.sharedMarks(l, @intFromBool(end != null));
    if (end) |m| marks[marks.len - 1] = m;
    snap.* = .{ .allocator = a, .ids = l.answered, .kv = kv, .ssm = &.{}, .marks = marks, .asked = l.asked };
    l.answered = &.{};
    return snap;
}

fn install(h: *HostPrefix, at: cache_ops.Slot, snap: *const Snapshot, pos: usize) !void {
    if (at.kv.entries.len != snap.kv.entries.len or at.ssm.len != snap.ssm.len) return error.CacheShapeMismatch;
    var kv = snap.kv;
    defer if (kv.entries.ptr != snap.kv.entries.ptr) h.allocator.free(kv.entries);
    if (pos < snap.kv.ringFloor()) {
        const mark = for (snap.marks) |m| {
            if (m.stand(pos) == pos) break m;
        } else return error.SlidingRowsDropped;
        kv.entries = try h.allocator.dupe(kv_cache.KVCacheEntry, snap.kv.entries);
        for (kv.entries, mark.kv.entries) |*e, ring| if (ring.window != 0) {
            e.* = ring;
        };
    }
    try at.kv.restore(&kv);
    try at.kv.truncate(pos, h.s);
    // One this large is moved, not shared (`MOVE_BYTES`): its buffers are the slot's own then, however few rows it keeps
    // of them, and a copy to a smaller one takes longer than it saves (`KVCache.restoredOversized`). One that `splits` is
    // copied, and then only the rows it keeps, however little larger the buffer is.
    const splitting = snap.splits(pos);
    if (splitting or snap.bytes() >= h.move_bytes) for (at.kv.entries) |*e| if (e.initialized and e.window == 0 and e.shared_view) {
        e.shared_rows = if (splitting) std.math.maxInt(usize) else e.offset - e.base;
    };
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
        if (l.answered.len > 0) {
            out.* = h.takeAnswered(l) catch return .refuse(.failed, "no memory for the answer's state");
            return .ok;
        }
        if (l.n == 0) return .ok;
        defer h.disarm(l);
        out.* = h.take(l) catch return .refuse(.failed, "no memory for the prompt state");
        return .ok;
    }

    fn restoreAt(m: *anyopaque, slot: u32, snap: abi.Handle, pos: u64) callconv(.c) Verdict {
        const h = host(m);
        const from = Snapshot.from(snap);
        const l = h.live.getPtr(slot) orelse return .refuse(.unsupported, "no caches are named for this slot");
        if (pos == 0 or from.stand(pos) != pos) return .refuse(.unsupported, "a prompt state is restored where it was taken");
        l.restored = 0;
        h.install(l.at, from, pos) catch return .refuse(.unsupported, "the caches did not take the prompt state");
        h.inherit(l, from, pos);
        l.restored = pos;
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
        const from = Snapshot.from(snap);
        out.* = .{ .n = from.ids.len, .ids = .of(from.ids), .prefix_key = keyOf(from.ids), .capacity = from.capacity() };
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
        // Marks are of the tokens the caches hold: only a restore just before says whose those are.
        if (!capture or restored_at == 0 or l.restored != restored_at) l.unmark();
        l.restored = 0;
        l.read = restored_at;
        l.asked = target(prompt.len);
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
