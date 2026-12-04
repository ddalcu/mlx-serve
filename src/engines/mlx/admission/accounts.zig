//! Accounts: who holds which bytes, recorded where they are allocated. MLX's allocator (the recorder, the
//! `mlx-allocator-accounts` patch behind `mlx/accounts.zig`) tags every buffer with the account of the thread that
//! allocated it and counts each account's bytes; a free subtracts from the tagged account, on any thread. Bytes change
//! account only at a named move (`Move`). The ledger (`ledger.zig`) is the one owner: it alone opens, closes, scopes
//! and moves accounts, and every write here takes its `Right`.
//!
//! The recorder is an interface (`Recorder`), served by MLX in the engine (`recorder_mlx.zig`) and by `Fake` in tests,
//! so the invariant can be checked over random events without a GPU. The slot figures' layout and the slot constants
//! are the recorder's C API's (`mlx/accounts.zig`), defined there once.

const std = @import("std");
const testing = std.testing;
const Right = @import("ledger.zig").Right;
const test_right = @import("ledger.zig").test_right;
const c_api = @import("../../../mlx/accounts.zig");

/// The recorder's slots: 0 = unscoped, 1 = process; 2.. are opened by the accounts' owner.
pub const max_accounts: u32 = c_api.max;
pub const unscoped: u32 = c_api.unscoped;
pub const process: u32 = c_api.process;

/// What an account holds. One owner each.
pub const Kind = enum(u8) {
    /// Bytes that live as long as the process (the inference thread's base scope).
    process,
    /// Allocated outside any scope. Growth is an alarm; the bytes still count.
    unscoped,
    /// A loaded model's weights, heads, tower, media weights, LoRA and model-level caches.
    model,
    /// One request's KV, state, checkpoints and spec caches.
    keep,
    /// One request's prefill and restore forwards while they run.
    work,
    /// One model's batched decode, verify, drafter and MTP steps while they run.
    step,
    /// One model's merged state buffers for a batched decode group.
    group,
    /// One hot-cache entry, a pending SSD holder, or the encoder cache.
    entry,
    /// One media, vision or embedding job, or one SSD staging run.
    job,
    /// Bytes outside MLX's allocator (SSD staging, expert I/O, Neural Engine copies, GGUF and outside engines).
    foreign,
};

/// An account as an owner holds it: its recorder slot and the slot's generation when it was opened. A handle whose
/// owner closed resolves to nothing (`Table.resolve`), so no reader can reach a closed account's figures.
pub const Handle = packed struct(u64) {
    index: u32 = 0,
    gen: u32 = 0,

    pub const none: Handle = .{};

    pub fn isNone(h: Handle) bool {
        return h.index == 0 and h.gen == 0;
    }
};

/// One account's recorded figures: the recorder's `mlx_account_stat`.
pub const Stat = c_api.Stat;

/// The named events at which buffers change account. A move's source and destination are open accounts; the owner
/// records which named event moved them.
pub const Move = enum(u8) {
    /// After a forward: work or step to the slot's keep account (or to model, for model-level caches).
    adopt,
    /// A slot joins a batched decode group: keep to group.
    merge,
    /// A slot leaves its group: group to keep.
    split,
    /// A commit shares the slot's buffers with a new entry: keep to entry.
    hand_over,
    /// The SSD-first restore by move: entry to keep.
    check_out,
    /// Its undo: keep to entry.
    @"return",
    /// A vision job's rows enter the encoder cache: job to entry.
    store,
    /// A new request takes a finished slot's drafter state: model to keep.
    @"continue",
    /// An owner ends while another still uses some of its buffers: closing account to the heir.
    close_with_heir,
};

/// The recorder as the accounts' owner sees it. `Array` is an opaque MLX array handle (`mlx_array.ctx`).
pub const Recorder = struct {
    ctx: ?*anyopaque = null,
    vt: *const VTable,

    pub const Array = ?*anyopaque;

    pub const VTable = struct {
        /// The calling thread's account becomes `id`; returns the previous one.
        scope_set: *const fn (ctx: ?*anyopaque, id: u32) u32,
        scope_get: *const fn (ctx: ?*anyopaque) u32,
        /// Moves the unique buffers behind `arrays` (evaluated ones) to `to`; returns their bytes.
        move_arrays: *const fn (ctx: ?*anyopaque, arrays: []const Array, to: u32) u64,
        /// Moves every buffer still tagged `id` to `heir` and zeroes `id`; returns the moved bytes.
        close: *const fn (ctx: ?*anyopaque, id: u32, heir: u32) u64,
        /// Copies the figures of slots [0, out.len).
        snapshot: *const fn (ctx: ?*anyopaque, out: []Stat) void,
        reset_peak: *const fn (ctx: ?*anyopaque, id: u32) void,
        /// The backend's fresh-allocation size of `bytes`.
        sized_bytes: *const fn (ctx: ?*anyopaque, bytes: u64) u64,
        /// The account the buffer behind an evaluated array is tagged with; null when it is in none.
        owner: *const fn (ctx: ?*anyopaque, a: Array) ?u32,
        /// One slot's figures.
        stat: *const fn (ctx: ?*anyopaque, id: u32) Stat,
    };

    pub fn scopeSet(r: Recorder, _: Right, id: u32) u32 {
        return r.vt.scope_set(r.ctx, id);
    }
    pub fn scopeGet(r: Recorder) u32 {
        return r.vt.scope_get(r.ctx);
    }
    pub fn moveArrays(r: Recorder, _: Right, arrays: []const Array, to: u32) u64 {
        return r.vt.move_arrays(r.ctx, arrays, to);
    }
    pub fn close(r: Recorder, _: Right, id: u32, heir: u32) u64 {
        return r.vt.close(r.ctx, id, heir);
    }
    pub fn snapshot(r: Recorder, out: []Stat) void {
        r.vt.snapshot(r.ctx, out);
    }
    pub fn resetPeak(r: Recorder, _: Right, id: u32) void {
        r.vt.reset_peak(r.ctx, id);
    }
    pub fn sizedBytes(r: Recorder, bytes: u64) u64 {
        return r.vt.sized_bytes(r.ctx, bytes);
    }
    pub fn owner(r: Recorder, a: Array) ?u32 {
        return r.vt.owner(r.ctx, a);
    }
    pub fn stat(r: Recorder, id: u32) Stat {
        return r.vt.stat(r.ctx, id);
    }
};

/// The ledger's account table: which slots are open, their kind and generation. Opening and closing take the ledger's
/// `Right`; resolving a handle reads the generation only.
pub const Table = struct {
    slots: [max_accounts]Slot = @splat(.{}),
    /// The highest index ever opened + 1: a snapshot copies [0, high).
    high: u32 = 2,
    /// A free list through `Slot.next_free`; 0 = empty.
    free_head: u32 = 0,

    pub const Slot = struct {
        gen: u32 = 0,
        open: bool = false,
        kind: Kind = .unscoped,
        next_free: u32 = 0,
        /// An entry account's loans: slots that still share some of its buffers, the last of them its heir at close.
        loans: u16 = 0,
        borrower: Handle = .none,
    };

    pub fn init() Table {
        var t: Table = .{};
        t.slots[unscoped] = .{ .gen = 1, .open = true, .kind = .unscoped };
        t.slots[process] = .{ .gen = 1, .open = true, .kind = .process };
        return t;
    }

    /// Opens an account of `kind`; null when every slot is open.
    pub fn open(t: *Table, _: Right, kind: Kind) ?Handle {
        const index: u32 = if (t.free_head != 0) blk: {
            const i = t.free_head;
            t.free_head = t.slots[i].next_free;
            break :blk i;
        } else if (t.high < max_accounts) blk: {
            t.high += 1;
            break :blk t.high - 1;
        } else return null;
        const s = &t.slots[index];
        s.gen +%= 1;
        if (s.gen == 0) s.gen = 1;
        s.open = true;
        s.kind = kind;
        s.next_free = 0;
        s.loans = 0;
        s.borrower = .none;
        return .{ .index = index, .gen = s.gen };
    }

    /// The slot index of an open account, or null when its owner closed it (or it never was).
    pub fn resolve(t: *const Table, h: Handle) ?u32 {
        if (h.isNone() or h.index >= max_accounts) return null;
        const s = &t.slots[h.index];
        if (!s.open or s.gen != h.gen) return null;
        return h.index;
    }

    /// Closes `h`: its slot goes back to the free list and every handle to it stops resolving. The caller moved or
    /// closed its bytes in the recorder first.
    pub fn close(t: *Table, _: Right, h: Handle) bool {
        const i = t.resolve(h) orelse return false;
        if (i <= process) return false;
        const s = &t.slots[i];
        s.open = false;
        s.gen +%= 1;
        s.next_free = t.free_head;
        t.free_head = i;
        return true;
    }

    pub fn kindOf(t: *const Table, i: u32) Kind {
        return t.slots[i].kind;
    }

    pub fn isOpen(t: *const Table, i: u32) bool {
        return t.slots[i].open;
    }
};

/// A recorder over fake buffers, for MLX-free tests: the same rules as the MLX patch. Buffers are ids; each has a size
/// and the account it is tagged with. A pool of freed buffers can hand one back for a smaller request (its extra length
/// is slack), as MLX's buffer cache does.
pub const Fake = struct {
    gpa: std.mem.Allocator,
    scope: u32 = unscoped,
    stats: [max_accounts]Stat = @splat(.{}),
    bufs: std.AutoHashMapUnmanaged(usize, Buf) = .empty,
    pool: std.ArrayListUnmanaged(usize) = .empty,
    pool_bytes: u64 = 0,
    next_id: usize = 1,
    /// The page: buffers above it are whole pages (the Metal rule).
    page: u64 = 16384,

    pub const Buf = struct { len: u64, sized: u64, account: u32, live: bool };

    pub fn init(gpa: std.mem.Allocator) Fake {
        return .{ .gpa = gpa };
    }

    pub fn deinit(f: *Fake) void {
        f.bufs.deinit(f.gpa);
        f.pool.deinit(f.gpa);
    }

    pub fn sized(f: *const Fake, bytes: u64) u64 {
        if (bytes <= f.page) return std.mem.alignForward(u64, @max(bytes, 1), 256);
        return std.mem.alignForward(u64, bytes, f.page);
    }

    /// Allocates `bytes` in the calling scope: a pooled buffer of at least that size (and at most twice it) if one
    /// waits, else a fresh one. Returns the buffer id.
    pub fn alloc(f: *Fake, bytes: u64) !usize {
        const want = f.sized(bytes);
        for (f.pool.items, 0..) |id, k| {
            const b = f.bufs.getPtr(id).?;
            if (b.len >= want and b.len <= 2 * want) {
                _ = f.pool.swapRemove(k);
                f.pool_bytes -= b.len;
                b.* = .{ .len = b.len, .sized = want, .account = f.scope, .live = true };
                f.add(f.scope, want, b.len - want, 1);
                return id;
            }
        }
        const id = f.next_id;
        f.next_id += 1;
        try f.bufs.put(f.gpa, id, .{ .len = want, .sized = want, .account = f.scope, .live = true });
        f.add(f.scope, want, 0, 1);
        return id;
    }

    /// Frees a buffer into the pool, from its tagged account (whatever the calling scope).
    pub fn free(f: *Fake, id: usize) !void {
        const b = f.bufs.getPtr(id).?;
        std.debug.assert(b.live);
        f.sub(b.account, b.sized, b.len - b.sized, 1);
        b.live = false;
        try f.pool.append(f.gpa, id);
        f.pool_bytes += b.len;
    }

    /// The pool empties (mlx_clear_cache).
    pub fn clearPool(f: *Fake) void {
        for (f.pool.items) |id| _ = f.bufs.remove(id);
        f.pool.clearRetainingCapacity();
        f.pool_bytes = 0;
    }

    pub fn activeBytes(f: *const Fake) u64 {
        var sum: u64 = 0;
        var it = f.bufs.valueIterator();
        while (it.next()) |b| if (b.live) {
            sum += b.len;
        };
        return sum;
    }

    pub fn ownerOf(f: *const Fake, id: usize) ?u32 {
        const b = f.bufs.get(id) orelse return null;
        return if (b.live) b.account else null;
    }

    fn add(f: *Fake, a: u32, s: u64, slack: u64, n: u64) void {
        const st = &f.stats[a];
        st.sized += s;
        st.slack += slack;
        st.buffers += n;
        st.peak = @max(st.peak, st.held());
    }

    fn sub(f: *Fake, a: u32, s: u64, slack: u64, n: u64) void {
        const st = &f.stats[a];
        st.sized -= s;
        st.slack -= slack;
        st.buffers -= n;
    }

    /// Moves one live buffer to `to`.
    pub fn moveBuf(f: *Fake, id: usize, to: u32) u64 {
        const b = f.bufs.getPtr(id) orelse return 0;
        if (!b.live or b.account == to) return 0;
        f.sub(b.account, b.sized, b.len - b.sized, 1);
        b.account = to;
        f.add(to, b.sized, b.len - b.sized, 1);
        return b.len;
    }

    pub fn recorder(f: *Fake) Recorder {
        return .{ .ctx = f, .vt = &vt };
    }

    const vt: Recorder.VTable = .{
        .scope_set = scopeSetFn,
        .scope_get = scopeGetFn,
        .move_arrays = moveFn,
        .close = closeFn,
        .snapshot = snapshotFn,
        .reset_peak = resetPeakFn,
        .sized_bytes = sizedFn,
        .owner = ownerFn,
        .stat = statFn,
    };

    fn self(ctx: ?*anyopaque) *Fake {
        return @ptrCast(@alignCast(ctx.?));
    }
    fn scopeSetFn(ctx: ?*anyopaque, id: u32) u32 {
        const f = self(ctx);
        const prev = f.scope;
        f.scope = id;
        return prev;
    }
    fn scopeGetFn(ctx: ?*anyopaque) u32 {
        return self(ctx).scope;
    }
    /// A fake array is a buffer id cast to a pointer (0 = an unevaluated array, skipped).
    fn moveFn(ctx: ?*anyopaque, arrays: []const Recorder.Array, to: u32) u64 {
        const f = self(ctx);
        var moved: u64 = 0;
        for (arrays) |a| {
            const id = @intFromPtr(a orelse continue);
            moved += f.moveBuf(id, to);
        }
        return moved;
    }
    fn closeFn(ctx: ?*anyopaque, id: u32, heir: u32) u64 {
        const f = self(ctx);
        var moved: u64 = 0;
        var it = f.bufs.iterator();
        while (it.next()) |e| if (e.value_ptr.live and e.value_ptr.account == id) {
            moved += f.moveBuf(e.key_ptr.*, heir);
        };
        f.stats[id] = .{};
        return moved;
    }
    fn snapshotFn(ctx: ?*anyopaque, out: []Stat) void {
        const f = self(ctx);
        @memcpy(out, f.stats[0..out.len]);
    }
    fn resetPeakFn(ctx: ?*anyopaque, id: u32) void {
        const f = self(ctx);
        f.stats[id].peak = f.stats[id].held();
    }
    fn sizedFn(ctx: ?*anyopaque, bytes: u64) u64 {
        return self(ctx).sized(bytes);
    }
    fn ownerFn(ctx: ?*anyopaque, a: Recorder.Array) ?u32 {
        return self(ctx).ownerOf(@intFromPtr(a orelse return null));
    }
    fn statFn(ctx: ?*anyopaque, id: u32) Stat {
        return if (id < max_accounts) self(ctx).stats[id] else .{};
    }
};

/// A fake array over a fake buffer.
pub fn fakeArray(id: usize) Recorder.Array {
    return @ptrFromInt(id);
}

// ── tests ──

test "account table: a handle stops resolving when its owner closes, and a reopened slot gets a new generation" {
    var t = Table.init();
    const a = t.open(test_right, .keep).?;
    try testing.expectEqual(@as(?u32, a.index), t.resolve(a));
    try testing.expect(t.close(test_right, a));
    try testing.expect(t.resolve(a) == null);
    const b = t.open(test_right, .entry).?;
    // The slot is reused; the old handle still resolves to nothing.
    try testing.expectEqual(a.index, b.index);
    try testing.expect(t.resolve(a) == null);
    try testing.expect(t.resolve(b) != null);
    // The two base accounts cannot close.
    try testing.expect(!t.close(test_right, .{ .index = process, .gen = 1 }));
}

test "account table: the fake recorder keeps every account's sum equal to live bytes, through pool reuse, moves and closes" {
    var f = Fake.init(testing.allocator);
    defer f.deinit();
    const rec = f.recorder();
    var t = Table.init();
    const k = t.open(test_right, .keep).?;
    const w = t.open(test_right, .work).?;
    {
        const prev = rec.scopeSet(test_right, w.index);
        defer _ = rec.scopeSet(test_right, prev);
        const x = try f.alloc(100_000);
        const y = try f.alloc(5_000);
        try f.free(x);
        // A smaller request reuses the pooled buffer: its extra length is slack.
        const z = try f.alloc(60_000);
        try testing.expectEqual(@as(?u32, w.index), f.ownerOf(z));
        try testing.expect(f.stats[w.index].slack > 0);
        _ = rec.moveArrays(test_right, &.{ fakeArray(z), fakeArray(y) }, k.index);
    }
    var snap: [8]Stat = undefined;
    rec.snapshot(&snap);
    var sum: u64 = 0;
    for (snap) |s| sum += s.held();
    try testing.expectEqual(f.activeBytes(), sum);
    try testing.expectEqual(@as(u64, 0), snap[w.index].held());
    // A close moves the survivors to the heir.
    const moved = rec.close(test_right, k.index, unscoped);
    try testing.expect(moved > 0);
    rec.snapshot(&snap);
    try testing.expectEqual(f.activeBytes(), snap[unscoped].held());
}
