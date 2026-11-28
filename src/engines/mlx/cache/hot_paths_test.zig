//! The hot cache's paths over recorded accounts, on real MLX buffers: a reserve over MLX's allocator accounts and a
//! fixed machine reading, a hot cache whose entries and pending holders are accounts in it, and slots whose KV is
//! allocated in a keep account of their own. Each test is named for the path it proves (`hot path <ID>: ...`) and
//! asserts the outcome the path got wrong: a refusal or a wait on a server that could make room, an eviction that
//! frees nothing, a byte counted twice or not at all, a mark or a restore result another slot can reach.
//!
//! Metal: run under the box's GPU lock.

const std = @import("std");
const testing = std.testing;
const mlx = @import("../../../mlx/ffi.zig");
const pc = @import("prefix_cache.zig");
const HotPrefixCache = pc.HotPrefixCache;
const transformer_mod = @import("../transformer.zig");
const KVCache = transformer_mod.KVCache;
const SSMCacheEntry = transformer_mod.SSMCacheEntry;
const SSMCheckpoint = transformer_mod.SSMCheckpoint;
const reserve_mod = @import("../admission/reserve.zig");
const accounts = @import("../admission/accounts.zig");
const entries = @import("../admission/entries.zig");
const recorder_mlx = @import("../admission/recorder_mlx.zig");
const kv_disk_cache = @import("ssd/disk_tier.zig");
const Writer = @import("ssd/writer.zig").Writer;
const price_mod = @import("../admission/price.zig");

const Handle = accounts.Handle;
const Terms = reserve_mod.Terms;
const MiB: u64 = 1 << 20;

/// Equal within one page.
fn near(want: u64, got: u64) !void {
    const d = if (want > got) want - got else got - want;
    if (d > 16384) {
        std.debug.print("want {d}, got {d}\n", .{ want, got });
        return error.TestExpectedEqual;
    }
}

fn gpu() bool {
    return mlx.metalKernelsAvailable() and !mlx.noGpuBackend() and !mlx.virtualGpu();
}

/// A reserve over MLX's recorder and a fixed reading, and one hot cache keeping its accounts in it.
const Box = struct {
    ceiling: u64 = 1 << 50,
    rs: reserve_mod.Reserve = undefined,
    hc: HotPrefixCache = undefined,

    fn read(ctx: ?*anyopaque, _: u64) reserve_mod.Live {
        const b: *Box = @ptrCast(@alignCast(ctx.?));
        return .{ .ceiling = b.ceiling };
    }

    fn create(max_entries: u32) !*Box {
        const b = try testing.allocator.create(Box);
        b.* = .{};
        b.rs = .init(.{ .ctx = b, .read = read, .recorder = recorder_mlx.recorder() });
        // Earlier tests' reserves may have left buffers tagged in the slots this one opens: they go to unscoped.
        const rec = recorder_mlx.recorder();
        var i: u32 = 2;
        while (i < 256) : (i += 1) _ = rec.close(i, accounts.unscoped);
        b.hc = HotPrefixCache.initWithMem(testing.allocator, max_entries, 0);
        b.hc.ledger_source = entries.Source.ofReserve(&b.rs);
        return b;
    }

    fn destroy(b: *Box) void {
        b.hc.deinit();
        var i: u32 = 2;
        while (i < b.rs.table.high) : (i += 1) {
            if (!b.rs.table.isOpen(i)) continue;
            _ = b.rs.close(.{ .index = i, .gen = b.rs.table.slots[i].gen }, .none);
        }
        testing.allocator.destroy(b);
    }

    fn ledger(b: *Box) entries.Ledger {
        return .{ .rs = &b.rs };
    }

    fn held(b: *Box, h: Handle) u64 {
        return b.ledger().held(h);
    }

    fn open(b: *Box, kind: accounts.Kind) Handle {
        return b.rs.open(kind).?;
    }

    /// The room is exactly what every account holds now plus `spare`.
    fn tight(b: *Box, spare: u64) void {
        _ = b.rs.read();
        b.ceiling = b.rs.recorded +| spare;
        _ = b.rs.read();
    }
};

/// A slot's cache: `tokens` rows of `layers` layers, [1, 3, rows, 60] f32 (720 B a row a tensor, so a buffer is not
/// whole pages), allocated in `keep`.
fn slotCache(b: *Box, keep: Handle, layers: u32, tokens: u32) !KVCache {
    const s = mlx.gpuStream();
    const scope = b.ledger().scope(keep);
    defer scope.leave();
    var cache = try KVCache.init(testing.allocator, layers);
    errdefer cache.deinit();
    var written: u32 = 0;
    while (written < tokens) {
        const step: u32 = @min(64, tokens - written);
        var li: u32 = 0;
        while (li < layers) : (li += 1) {
            var flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(flat);
            const count: f64 = @floatFromInt(step * 3 * 60);
            const base: f64 = @floatFromInt(written * 180 + li * 1_000_000);
            try mlx.check(mlx.mlx_arange(&flat, base, base + count, 1.0, .float32, s));
            var k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k);
            const shape = [_]c_int{ 1, 3, @intCast(step), 60 };
            try mlx.check(mlx.mlx_reshape(&k, flat, &shape, 4, s));
            var view = try cache.update(li, k, k, s, 0);
            view.deinit();
        }
        written += step;
    }
    for (cache.entries) |*e| {
        if (e.keys.ctx != null) _ = mlx.mlx_array_eval(e.keys);
        if (e.values.ctx != null) _ = mlx.mlx_array_eval(e.values);
    }
    _ = mlx.mlx_synchronize(s);
    return cache;
}

fn seq(out: []u32, base: u32) void {
    for (out, 0..) |*t, i| t.* = base + @as(u32, @intCast(i));
}

/// Commits `tokens` from a fresh slot cache, frees the slot (its cleanup), and returns the entry's account.
fn entryOf(b: *Box, tokens: []const u32) !Handle {
    const keep = b.open(.keep);
    var cache = try slotCache(b, keep, 2, @intCast(tokens.len));
    _ = try b.hc.commit(&cache, tokens, false);
    cache.deinit();
    _ = b.rs.close(keep, .none);
    const e = &b.hc.entries.items[b.hc.entries.items.len - 1];
    return e.account;
}

const Fits = struct {
    rs: *reserve_mod.Reserve,
    add: Terms,
    ask: reserve_mod.Ask = .new_work,

    fn fits(ctx: ?*anyopaque) bool {
        const f: *Fits = @ptrCast(@alignCast(ctx.?));
        return f.rs.fitsAgain(null, f.add, .prompt, f.ask);
    }
};

test "hot path PC01: the only entry, idle and unborrowed, is credit: a prompt that fits once it goes is admitted, not refused" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    const e = try entryOf(b, &toks);
    const e_bytes = b.held(e);
    try testing.expect(e_bytes > 0);
    // Room for 1 MiB; the prompt asks 1 MiB and half the entry.
    b.tight(MiB);
    const add: Terms = .{ .persistent = MiB + e_bytes / 2 };
    try testing.expectEqual(e_bytes, b.rs.credit().entries);
    var r: reserve_mod.Record = .{};
    try testing.expectEqual(reserve_mod.Verdict.evict, b.rs.check(&r, add, .prompt, .new_work).verdict);
    var f: Fits = .{ .rs = &b.rs, .add = add };
    try testing.expect(entries.giveBackEntries(b.ledger(), &.{&b.hc}, false, &f, Fits.fits));
    try testing.expectEqual(@as(usize, 0), b.hc.entryCount());
}

test "hot path PC02: an entry a slot still shares gives no credit; the give-back takes the exclusive one and fits" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var shared: [600]u32 = undefined;
    seq(&shared, 1);
    var exclusive: [700]u32 = undefined;
    seq(&exclusive, 100_000);
    const e = try entryOf(b, &shared);
    const f_acct = try entryOf(b, &exclusive);
    // A slot restored the older entry by share: a loan.
    b.ledger().loan(e);
    _ = b.rs.read();
    try testing.expectEqual(b.held(f_acct), b.rs.credit().entries);
    b.tight(0);
    const add: Terms = .{ .persistent = b.held(f_acct) / 2 };
    var f: Fits = .{ .rs = &b.rs, .add = add };
    try testing.expect(entries.giveBackEntries(b.ledger(), &.{&b.hc}, false, &f, Fits.fits));
    // The shared entry, the least recently used, stays: evicting it would have freed nothing.
    try testing.expectEqual(@as(usize, 1), b.hc.entryCount());
    try testing.expect(b.hc.entries.items[0].account.index == e.index);
}

test "hot path A08: the prompt's own entry is held: new work's give-back skips it, a grow's may take it" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var mine: [600]u32 = undefined;
    seq(&mine, 1);
    var other: [600]u32 = undefined;
    seq(&other, 50_000);
    const h = try entryOf(b, &mine);
    const g = try entryOf(b, &other);
    b.ledger().setHold(h, true);
    _ = b.rs.read();
    const c = b.rs.credit();
    try testing.expectEqual(b.held(g), c.entries);
    try testing.expectEqual(b.held(h), c.held_entries);
    // New work that needs both entries' bytes: the give-back takes the other one and stops short of the held one.
    b.tight(0);
    var f: Fits = .{ .rs = &b.rs, .add = .{ .persistent = b.held(g) + b.held(h) / 2 } };
    try testing.expect(!entries.giveBackEntries(b.ledger(), &.{&b.hc}, false, &f, Fits.fits));
    try testing.expectEqual(@as(usize, 1), b.hc.entryCount());
    try testing.expect(b.hc.entries.items[0].account.index == h.index);
    // A grow comes first: it may take the held entry.
    f.ask = .grow;
    try testing.expect(entries.giveBackEntries(b.ledger(), &.{&b.hc}, true, &f, Fits.fits));
    try testing.expectEqual(@as(usize, 0), b.hc.entryCount());
}

/// An SSD-first cache with one entry `toks`, checked out to a slot keyed by its keep account. Returns the keep.
fn checkedOut(b: *Box, toks: []const u32, prompt: []const u32, slot_cache: *KVCache) !struct { keep: Handle, res: pc.LookupResult } {
    _ = try entryOf(b, toks);
    b.hc.ssd_first = true;
    const keep = b.open(.keep);
    var moe: usize = 0;
    const res = try b.hc.lookupAndRestoreForSlot(slot_cache, &moe, null, mlx.gpuStream(), prompt, false, &.{}, null, null, @bitCast(keep));
    return .{ .keep = keep, .res = res };
}

test "hot path PC03: a checked-out entry's KV is in the slot's account alone, and aloneRoom does not grow with the checkout" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    var prompt: [640]u32 = undefined;
    seq(&prompt, 1);
    _ = try entryOf(b, &toks);
    const e = b.hc.entries.items[0].account;
    _ = b.rs.read();
    const kv = b.held(e);
    const alone_before = b.rs.aloneRoom();
    var slot_cache = try KVCache.init(testing.allocator, 2);
    defer slot_cache.deinit();
    b.hc.ssd_first = true;
    const keep = b.open(.keep);
    var moe: usize = 0;
    const res = try b.hc.lookupAndRestoreForSlot(&slot_cache, &moe, null, mlx.gpuStream(), &prompt, false, &.{}, null, null, @bitCast(keep));
    try testing.expect(res.checked_out);
    try testing.expectEqual(kv, res.moved);
    try testing.expectEqual(@as(u64, 0), b.held(e));
    try testing.expectEqual(kv, b.held(keep));
    _ = b.rs.read();
    try testing.expectEqual(alone_before, b.rs.aloneRoom());
    try testing.expectEqual(@as(u64, 0), b.rs.credit().entries);
    b.hc.releaseCheckout(@bitCast(keep), "test");
    // The undo gives the entry its buffers back before the slot's account closes.
    try testing.expectEqual(kv, b.held(e));
    try testing.expectEqual(@as(u64, 0), b.held(keep));
}

test "hot path PC39: a finished slot's committed buffers count once, in the entry it loans, before its cleanup" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    const keep = b.open(.keep);
    var cache = try slotCache(b, keep, 2, toks.len);
    defer cache.deinit();
    const kv = b.held(keep);
    var ctx: entries.CommitCtx = .{ .borrower = keep };
    b.hc.commit_ctx = &ctx;
    _ = try b.hc.commit(&cache, &toks, false);
    b.hc.commit_ctx = null;
    const e = b.hc.entries.items[0].account;
    try testing.expect(ctx.loaned[0].index == e.index);
    b.ledger().loan(e);
    // The slot is not cleaned up yet: its buffers are the entry's, counted there once.
    try testing.expectEqual(kv, b.held(e));
    try testing.expectEqual(@as(u64, 0), b.held(keep));
    _ = b.rs.read();
    try testing.expectEqual(b.ceiling -| b.rs.recorded, b.rs.aloneRoom());
    try testing.expectEqual(@as(u64, 0), b.rs.credit().entries);
}

test "hot path A05: aloneRoom counts each buffer once, whether a checkout or a finished slot shares it" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    var prompt: [640]u32 = undefined;
    seq(&prompt, 1);
    var slot_cache = try KVCache.init(testing.allocator, 2);
    defer slot_cache.deinit();
    const co = try checkedOut(b, &toks, &prompt, &slot_cache);
    try testing.expect(co.res.checked_out);
    // A second, finished slot shares a second entry with it.
    var other: [700]u32 = undefined;
    seq(&other, 90_000);
    const keep2 = b.open(.keep);
    var cache2 = try slotCache(b, keep2, 2, other.len);
    defer cache2.deinit();
    _ = try b.hc.commit(&cache2, &other, false);
    const e2 = b.hc.entries.items[b.hc.entries.items.len - 1].account;
    b.ledger().loan(e2);
    _ = b.rs.read();
    // Every account's bytes are the buffers' bytes once: the recorded sum is MLX's own.
    const t = recorder_mlx.totals();
    try testing.expectEqual(t.active, t.accounts);
    // What stays whatever the reserve gives back is exactly the process's, the loaned entry's and what is unscoped.
    const fixed = b.held(.{ .index = accounts.unscoped, .gen = 1 }) + b.held(.{ .index = accounts.process, .gen = 1 }) + b.held(e2);
    try testing.expectEqual(b.ceiling -| fixed, b.rs.aloneRoom());
    b.hc.releaseCheckout(@bitCast(co.keep), "test");
}

/// A disk tier for an SSD-first cache in `tmp`.
fn attachDisk(b: *Box, tmp: *testing.TmpDir, buf: []u8) !void {
    const io = testing.io;
    const base = buf[0..try tmp.dir.realPath(io, buf)];
    b.hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, "hot-paths", 0, 128);
    b.hc.ssd_first = true;
}

test "hot path PC04: a pending SSD holder is an account inside the cache, given back at step 3 and freed by it" {
    if (!gpu()) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const b = try Box.create(4);
    defer b.destroy();
    try attachDisk(b, &tmp, &buf);
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    // A budget below the session: the RAM entry is a trimmed copy, the holder keeps the live KV.
    b.hc.max_kv_bytes = 1280 * 1024;
    const keep = b.open(.keep);
    var cache = try slotCache(b, keep, 2, toks.len);
    _ = try b.hc.commit(&cache, &toks, false);
    // The slot is cleaned up: the holder is the live state's only owner.
    cache.deinit();
    _ = b.rs.close(keep, .none);
    const p = b.hc.pending_disk.?.account;
    try testing.expect(!p.isNone());
    const parked = b.held(p);
    try testing.expect(parked > 0);
    _ = b.rs.read();
    try testing.expectEqual(parked, b.rs.credit().pending);
    try testing.expect(b.hc.residentBytes() >= parked);
    const recorded = b.rs.recorded;
    try testing.expect(b.hc.cancelOnePending());
    try testing.expect(b.hc.pending_disk == null);
    _ = b.rs.read();
    try testing.expectEqual(recorded - parked, b.rs.recorded);
}

test "hot path PC11: the cache's resident bytes count its pending holders, each buffer once" {
    if (!gpu()) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const b = try Box.create(4);
    defer b.destroy();
    try attachDisk(b, &tmp, &buf);
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    b.hc.max_kv_bytes = 1280 * 1024;
    const keep = b.open(.keep);
    var cache = try slotCache(b, keep, 2, toks.len);
    _ = try b.hc.commit(&cache, &toks, false);
    cache.deinit();
    _ = b.rs.close(keep, .none);
    const e = b.hc.entries.items[0].account;
    const p = b.hc.pending_disk.?.account;
    // The cache's own figure would bill the trimmed entry alone; the holder's full session is in it too.
    try testing.expectEqual(b.held(e) + b.held(p), b.hc.residentBytes());
    try testing.expect(b.hc.residentBytes() > b.hc.current_kv_bytes);
}

test "hot path PC05: a restored entry the slot still shares is loaned: the give-back leaves it and its hit" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    var prompt: [700]u32 = undefined;
    seq(&prompt, 1);
    _ = try entryOf(b, &toks);
    var slot_cache = try KVCache.init(testing.allocator, 2);
    defer slot_cache.deinit();
    var moe: usize = 0;
    const res = try b.hc.lookupAndRestore(&slot_cache, &moe, null, mlx.gpuStream(), &prompt, false, &.{}, null, null);
    try testing.expectEqual(@as(usize, 600), res.matched);
    try testing.expect(!res.checked_out);
    // The prefill's loan on the share.
    b.ledger().loan(res.entry_account);
    b.tight(0);
    var f: Fits = .{ .rs = &b.rs, .add = .{ .persistent = MiB } };
    try testing.expect(!entries.giveBackEntries(b.ledger(), &.{&b.hc}, false, &f, Fits.fits));
    try testing.expectEqual(@as(usize, 1), b.hc.entryCount());
}

test "hot path PC06: an eviction whose buffers a command buffer still holds waits for the stream: nothing is left behind" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var toks: [2048]u32 = undefined;
    seq(&toks, 1);
    const e = try entryOf(b, &toks);
    const kv = b.held(e);
    // A graph reads the entry's keys and is in flight.
    const s = mlx.gpuStream();
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    const keys = b.hc.entries.items[0].snapshot.entries[0].keys;
    const unscoped: Handle = .{ .index = accounts.unscoped, .gen = 1 };
    const before = b.held(unscoped);
    // The product's own buffer is the test's (unscoped): taken out of the comparison by evaluating it first once.
    try mlx.check(mlx.mlx_multiply(&out, keys, keys, s));
    const vec = mlx.mlx_vector_array_new();
    _ = mlx.mlx_vector_array_append_value(vec, out);
    try mlx.check(mlx.mlx_async_eval(vec));
    _ = mlx.mlx_vector_array_free(vec);
    _ = mlx.mlx_array_free(out);
    out = mlx.mlx_array_new();
    _ = b.rs.read();
    const recorded = b.rs.recorded;
    // Only the command buffer holds the keys now, besides the entry.
    try testing.expect(b.hc.evictAccount(e, "test"));
    _ = mlx.mlx_synchronize(s);
    // The account closed only once the stream let the freed buffers go: none of the entry's bytes moved to unscoped.
    try testing.expect(!b.ledger().live(e));
    try testing.expect(b.held(unscoped) <= before + kv / 8);
    _ = b.rs.read();
    try testing.expect(b.rs.recorded + kv <= recorded + kv / 8);
}

/// Hybrid state with page-sized buffers: conv [1, 256, 1024] f32 (1 MiB) on one layer.
fn hybridState(s: mlx.mlx_stream, base: f64) ![1]SSMCacheEntry {
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_arange(&flat, base, base + 256 * 1024, 1.0, .float32, s));
    var conv = mlx.mlx_array_new();
    const shape = [_]c_int{ 1, 256, 1024 };
    try mlx.check(mlx.mlx_reshape(&conv, flat, &shape, 3, s));
    _ = mlx.mlx_array_eval(conv);
    return .{.{ .conv_state = conv, .ssm_state = mlx.mlx_array_new(), .initialized = true }};
}

/// A donor entry of 600 tokens with one checkpoint at 256, committed by a slot whose cache `keep` still holds (when
/// `borrower`, the slot is not cleaned up yet: it is the entry's borrower). The checkpoint is captured in an account
/// of its own, so its bytes are measured: `cp_bytes`.
const Donor = struct { account: Handle, keep: Handle, cache: KVCache, cp_bytes: u64 };

fn donorEntry(b: *Box, borrower: bool) !Donor {
    const s = mlx.gpuStream();
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    const keep = b.open(.keep);
    var cache = try slotCache(b, keep, 2, toks.len);
    errdefer cache.deinit();
    const cpa = b.open(.work);
    const scope = b.ledger().scope(cpa);
    var live = try hybridState(s, 1);
    const cps = try testing.allocator.alloc(SSMCheckpoint, 1);
    cps[0] = try transformer_mod.captureSsmCheckpoint(testing.allocator, &live, 256, s);
    _ = mlx.mlx_synchronize(s);
    scope.leave();
    const with_cp = b.held(cpa);
    var ctx: entries.CommitCtx = .{ .borrower = keep };
    if (borrower) b.hc.commit_ctx = &ctx;
    defer b.hc.commit_ctx = null;
    _ = try b.hc.commitWithSsm(&cache, &toks, false, cps, null, null);
    // The hand-over took the checkpoint's buffers into the donor's account.
    const cp_bytes = with_cp - b.held(cpa);
    _ = mlx.mlx_array_free(live[0].conv_state);
    _ = b.rs.close(cpa, .none);
    try testing.expect(cp_bytes > 0);
    return .{ .account = b.hc.entries.items[b.hc.entries.items.len - 1].account, .keep = keep, .cache = cache, .cp_bytes = cp_bytes };
}

/// An entry that shares the donor's first `shared` tokens and so inherits its checkpoint at 256 by share; its slot is
/// cleaned up. Returns its account.
fn heirEntry(b: *Box, shared: usize, base: u32) !Handle {
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    for (toks[shared..], 0..) |*t, i| t.* = base + @as(u32, @intCast(i));
    const keep = b.open(.keep);
    var cache = try slotCache(b, keep, 2, toks.len);
    _ = try b.hc.commitWithSsm(&cache, &toks, false, null, null, null);
    cache.deinit();
    _ = b.rs.close(keep, .none);
    const e = &b.hc.entries.items[b.hc.entries.items.len - 1];
    try testing.expect(e.ssm_checkpoints != null and !e.donor.isNone());
    return e.account;
}

test "hot path PC10: the donor's account holds the inherited checkpoints until its eviction moves them to the heir's, each byte once" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    const unscoped: Handle = .{ .index = accounts.unscoped, .gen = 1 };
    // The donor's slot is not cleaned up yet: it shares the donor's KV, and is its borrower.
    var d = try donorEntry(b, true);
    defer d.cache.deinit();
    const donor_bytes = b.held(d.account);
    const heir = try heirEntry(b, 400, 700_000);
    try testing.expect(b.hc.entries.items[1].donor.index == d.account.index);
    // Before the move: the checkpoint is in the donor's account, not the heir's.
    try testing.expectEqual(donor_bytes, b.held(d.account));
    const heir_before = b.held(heir);
    const keep_before = b.held(d.keep);
    const unscoped_before = b.held(unscoped);
    _ = b.rs.read();
    const recorded = b.rs.recorded;
    // The donor goes while its slot still shares its KV. Its eviction moves the checkpoint to the heir that uses it;
    // what the slot shares goes to the slot.
    try testing.expect(b.hc.evictAccount(d.account, "test"));
    try testing.expect(!b.ledger().live(d.account));
    try testing.expectEqual(heir_before + d.cp_bytes, b.held(heir));
    try testing.expectEqual(keep_before + donor_bytes - d.cp_bytes, b.held(d.keep));
    // No byte counted twice or dropped: every buffer survived, and the recorded sum is the same.
    try testing.expectEqual(unscoped_before, b.held(unscoped));
    _ = b.rs.read();
    try testing.expectEqual(recorded, b.rs.recorded);
}

test "hot path PC10: the server is not refused over inherited checkpoints, while the donor holds them or after the heir took them" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var d = try donorEntry(b, true);
    var cache_live = true;
    defer if (cache_live) d.cache.deinit();
    const heir = try heirEntry(b, 400, 700_000);
    const heir_kv = b.held(heir);
    // While the donor holds them: no loan for the inheritance, so the donor is credit; a prompt that needs it is
    // given back to, not refused.
    b.tight(MiB);
    try testing.expectEqual(b.held(d.account) + heir_kv, b.rs.credit().entries);
    const a: Terms = .{ .persistent = MiB + b.held(d.account) / 2 };
    var r: reserve_mod.Record = .{};
    try testing.expect(b.rs.fitsAlone(a, .prompt));
    try testing.expectEqual(reserve_mod.Verdict.evict, b.rs.check(&r, a, .prompt, .new_work).verdict);
    // The donor is evicted before its slot's cleanup, then the slot ends.
    try testing.expect(b.hc.evictAccount(d.account, "test"));
    d.cache.deinit();
    cache_live = false;
    _ = b.rs.close(d.keep, .none);
    // After: the heir holds the checkpoint, so it is the heir's credit. A prompt that fits only with it is not refused,
    // and the give-back makes it fit.
    b.tight(MiB);
    const add: Terms = .{ .persistent = MiB + heir_kv + d.cp_bytes / 2 };
    try testing.expect(b.rs.fitsAlone(add, .prompt));
    try testing.expectEqual(reserve_mod.Verdict.evict, b.rs.check(&r, add, .prompt, .new_work).verdict);
    try testing.expectEqual(heir_kv + d.cp_bytes, b.held(heir));
    var f: Fits = .{ .rs = &b.rs, .add = add };
    try testing.expect(entries.giveBackEntries(b.ledger(), &.{&b.hc}, false, &f, Fits.fits));
}

test "hot path PC10: two heirs of one donor: each close moves the checkpoint to an heir still using it, never to unscoped" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    const unscoped: Handle = .{ .index = accounts.unscoped, .gen = 1 };
    var d = try donorEntry(b, false);
    d.cache.deinit();
    _ = b.rs.close(d.keep, .none);
    // Both share more with the donor than with each other, so both inherit from the donor.
    const h1 = try heirEntry(b, 300, 700_000);
    const h2 = try heirEntry(b, 400, 800_000);
    try testing.expect(b.hc.entries.items[2].donor.index == d.account.index);
    const h1_kv = b.held(h1);
    const h2_kv = b.held(h2);
    const unscoped_before = b.held(unscoped);
    try testing.expect(b.hc.evictAccount(d.account, "test"));
    // One heir holds the checkpoint, once.
    try testing.expectEqual(h1_kv + h2_kv + d.cp_bytes, b.held(h1) + b.held(h2));
    // The heir that holds it goes: the other, still using it, takes it.
    const holder = if (b.held(h1) > h1_kv) h1 else h2;
    const other = if (holder.index == h1.index) h2 else h1;
    const other_kv = if (holder.index == h1.index) h2_kv else h1_kv;
    try testing.expect(b.hc.evictAccount(holder, "test"));
    try testing.expectEqual(other_kv + d.cp_bytes, b.held(other));
    try testing.expectEqual(unscoped_before, b.held(unscoped));
}

test "hot path PC38: an entry's bytes are the recorder's, at the backend's allocation size" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    const e = try entryOf(b, &toks);
    const logical = b.hc.entries.items[0].kv_bytes;
    // 720-byte rows are not whole pages: the allocator holds more than the logical bytes.
    try testing.expect(b.held(e) > logical);
    try testing.expectEqual(b.held(e), b.hc.residentBytes());
}

test "hot path PC34: the cache's figures are computed when asked, from the accounts, with no published copy" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var a: [600]u32 = undefined;
    seq(&a, 1);
    var c: [800]u32 = undefined;
    seq(&c, 40_000);
    const ea = try entryOf(b, &a);
    const ec = try entryOf(b, &c);
    _ = b.rs.read();
    // Every idle entry, the largest included, is credit at once, by the reserve's one rule.
    try testing.expectEqual(b.held(ea) + b.held(ec), b.rs.credit().entries);
    try testing.expectEqual(b.held(ea) + b.held(ec), b.hc.residentBytes());
}

test "hot path PC35: entries of every cache are credit and give-back, past the eighth" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var caches: [10]HotPrefixCache = undefined;
    var ptrs: [10]*HotPrefixCache = undefined;
    var sum: u64 = 0;
    for (&caches, 0..) |*hc, i| {
        hc.* = HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        hc.ledger_source = entries.Source.ofReserve(&b.rs);
        ptrs[i] = hc;
        var toks: [300]u32 = undefined;
        seq(&toks, @intCast(1 + i * 10_000));
        const keep = b.open(.keep);
        var cache = try slotCache(b, keep, 1, toks.len);
        _ = try hc.commit(&cache, &toks, false);
        cache.deinit();
        _ = b.rs.close(keep, .none);
        sum += b.held(hc.entries.items[0].account);
    }
    defer for (&caches) |*hc| hc.deinit();
    _ = b.rs.read();
    try testing.expectEqual(sum, b.rs.credit().entries);
    // The tenth cache's entry is the one asked for last; a give-back that needs all of them reaches it.
    b.tight(0);
    var f: Fits = .{ .rs = &b.rs, .add = .{ .persistent = sum - 1 } };
    try testing.expect(entries.giveBackEntries(b.ledger(), &ptrs, false, &f, Fits.fits));
    try testing.expectEqual(@as(usize, 0), caches[9].entryCount());
}

test "hot path PC20: a checkout claims only the capacity beyond the moved bytes and one old layer" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    var prompt: [640]u32 = undefined;
    seq(&prompt, 1);
    _ = try entryOf(b, &toks);
    b.hc.ssd_first = true;
    const e = b.hc.entries.items[0].account;
    const plan = b.hc.planRestore(&prompt, false, &.{}, .dense, false, true);
    try testing.expect(plan.source == .ram and plan.checkout);
    // The plan's figure is the KV at the allocation size; the account adds any reused buffer's slack.
    try testing.expect(plan.checkout_bytes > 0 and plan.checkout_bytes <= b.held(e));
    try testing.expect(plan.checkout_layer > 0 and plan.checkout_layer * 2 <= plan.checkout_bytes);
    // The warm turn's price: its cold KV P less the moved bytes, plus one old layer. Room for exactly the new rows.
    const p_cold: u64 = plan.checkout_bytes + 4 * MiB;
    b.tight(4 * MiB + reserve_mod.withMargin(plan.checkout_layer));
    var r: reserve_mod.Record = .{ .keep = b.open(.keep) };
    const add: Terms = .{ .persistent = p_cold - plan.checkout_bytes, .prompt = plan.checkout_layer };
    try testing.expectEqual(reserve_mod.Verdict.start, b.rs.check(&r, add, .prompt, .new_work).verdict);
    // The hold keeps the entry from the turn's own give-back.
    b.ledger().setHold(e, true);
    _ = b.rs.read();
    try testing.expectEqual(@as(u64, 0), b.rs.credit().entries);
}

test "hot path A09: after the checkout the moved bytes are held once and the claim follows them" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    var prompt: [640]u32 = undefined;
    seq(&prompt, 1);
    var slot_cache = try KVCache.init(testing.allocator, 2);
    defer slot_cache.deinit();
    _ = try entryOf(b, &toks);
    b.hc.ssd_first = true;
    const plan = b.hc.planRestore(&prompt, false, &.{}, .dense, false, true);
    const keep = b.open(.keep);
    var r: reserve_mod.Record = .{ .keep = keep };
    const p_cold: u64 = plan.checkout_bytes + 4 * MiB;
    b.rs.admit(&r, .{ .persistent = p_cold - plan.checkout_bytes, .prompt = plan.checkout_layer }, .prompt);
    _ = b.rs.read();
    const need_before = b.rs.need(null, .{}, .prompt, .running);
    var moe: usize = 0;
    const res = try b.hc.lookupAndRestoreForSlot(&slot_cache, &moe, null, mlx.gpuStream(), &prompt, false, &.{}, null, null, @bitCast(keep));
    try testing.expect(res.checked_out);
    // The checked move took the claim the check left off together with the bytes: the slot's claim is its cold KV.
    try testing.expectEqual(p_cold, r.terms.persistent);
    _ = b.rs.read();
    // The moved bytes left the entry's account for the slot's: nothing counted twice; the need changes only by a reused
    // buffer's slack the move brought beyond the priced bytes.
    try testing.expect(res.moved >= plan.checkout_bytes);
    try testing.expectEqual(need_before - (res.moved - plan.checkout_bytes), b.rs.need(null, .{}, .prompt, .running));
    b.hc.releaseCheckout(@bitCast(keep), "test");
}

/// The PC20 fixture of a warm turn: an SSD-first entry its prompt would check out, and the slot's record admitted at
/// the checkout's price (its cold KV less the moved bytes, plus one old layer) under a room that holds just that.
const Warm = struct { e: Handle, keep: Handle, plan: pc.RestorePlan, p_cold: u64 };

fn warmTurn(b: *Box, r: *reserve_mod.Record, prompt: []const u32) !Warm {
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    const e = try entryOf(b, &toks);
    b.hc.ssd_first = true;
    const plan = b.hc.planRestore(prompt, false, &.{}, .dense, false, true);
    try testing.expect(plan.source == .ram and plan.checkout);
    const keep = b.open(.keep);
    r.* = .{ .keep = keep };
    const p_cold: u64 = plan.checkout_bytes + 4 * MiB;
    const add: Terms = .{ .persistent = p_cold - plan.checkout_bytes, .prompt = plan.checkout_layer };
    b.tight(4 * MiB + reserve_mod.withMargin(plan.checkout_layer));
    try testing.expectEqual(reserve_mod.Verdict.start, b.rs.check(r, add, .prompt, .new_work).verdict);
    b.rs.admit(r, add, .prompt);
    return .{ .e = e, .keep = keep, .plan = plan, .p_cold = p_cold };
}

test "hot path PC20: a planned checkout that falls back to a share claims its copy by the checked move: refused past the ceiling, nothing moves" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var prompt: [640]u32 = undefined;
    seq(&prompt, 1);
    var r: reserve_mod.Record = .{};
    const w = try warmTurn(b, &r, &prompt);
    // The lookup falls back to a share (here: no slot to check out to). The slot's first write will copy the KV the
    // admission left off; the share's loan keeps the entry from giving credit meanwhile.
    var slot_cache = try KVCache.init(testing.allocator, 2);
    defer slot_cache.deinit();
    var moe: usize = 0;
    const res = try b.hc.lookupAndRestore(&slot_cache, &moe, null, mlx.gpuStream(), &prompt, false, &.{}, null, null);
    try testing.expect(!res.checked_out and res.matched > 0);
    b.ledger().loan(w.e);
    const e_before = b.held(w.e);
    const keep_before = b.held(w.keep);
    // The copy's claim does not fit beside the entry it copies: refused, and nothing moved or changed.
    const c = b.rs.checkedMove(.check_out, &r, &.{}, .none, w.plan.checkout_bytes, 0);
    try testing.expect(c.verdict == .refused);
    try testing.expectEqual(w.p_cold - w.plan.checkout_bytes, r.terms.persistent);
    try testing.expectEqual(e_before, b.held(w.e));
    try testing.expectEqual(keep_before, b.held(w.keep));
    // The reserve is not past its ceiling.
    _ = b.rs.read();
    try testing.expect(b.rs.need(null, .{}, .prompt, .running) <= b.ceiling);
    // With room for the copy the same move starts, and the slot's claim is its cold KV.
    b.ceiling += w.plan.checkout_bytes;
    const ok = b.rs.checkedMove(.check_out, &r, &.{}, .none, w.plan.checkout_bytes, 0);
    try testing.expect(ok.verdict == .start);
    try testing.expectEqual(w.p_cold, r.terms.persistent);
    _ = b.rs.read();
    try testing.expect(b.rs.need(null, .{}, .prompt, .running) <= b.ceiling);
}

test "hot path PC20: a checkout the reserve refuses moves nothing and leaves the entry whole; the restore shares it" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var prompt: [640]u32 = undefined;
    seq(&prompt, 1);
    var r: reserve_mod.Record = .{};
    const w = try warmTurn(b, &r, &prompt);
    // Past the ceiling already (another owner's bytes landed): even a move that brings its whole claim held is refused.
    const other = b.open(.keep);
    var filler = try slotCache(b, other, 1, 64);
    defer filler.deinit();
    const e_before = b.held(w.e);
    var slot_cache = try KVCache.init(testing.allocator, 2);
    defer slot_cache.deinit();
    var moe: usize = 0;
    const res = try b.hc.lookupAndRestoreForSlot(&slot_cache, &moe, null, mlx.gpuStream(), &prompt, false, &.{}, null, null, @bitCast(w.keep));
    try testing.expect(!res.checked_out and res.matched > 0);
    try testing.expectEqual(w.p_cold - w.plan.checkout_bytes, r.terms.persistent);
    try testing.expectEqual(e_before, b.held(w.e));
    try testing.expectEqual(@as(u64, 0), b.held(w.keep));
    try testing.expect(b.hc.entries.items[0].checked_out_by == null);
    _ = b.rs.read();
    try testing.expect(!b.rs.facts[w.e.index].checked_out);
}

test "hot path PC22: the restore is planned once: a RAM share that wins prices no SSD transient" {
    if (!gpu()) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const b = try Box.create(4);
    defer b.destroy();
    try attachDisk(b, &tmp, &buf);
    b.hc.ssd_first = false;
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    // The same session on SSD and in RAM.
    const keep = b.open(.keep);
    var cache = try slotCache(b, keep, 2, toks.len);
    defer cache.deinit();
    const d = &b.hc.disk.?;
    _ = try d.appendCommitWithSpec(cache.entries, cache.step, cache.config, &toks, false, &.{}, null, null, null, mlx.gpuStream());
    _ = try b.hc.commit(&cache, &toks, false);
    var prompt: [700]u32 = undefined;
    seq(&prompt, 1);
    const plan = b.hc.planRestore(&prompt, false, &.{}, .dense, false, true);
    try testing.expect(plan.source == .ram);
    try testing.expectEqual(@as(?u64, null), plan.disk_id);
    // The lookup follows it: no SSD read.
    var slot_cache = try KVCache.init(testing.allocator, 2);
    defer slot_cache.deinit();
    var moe: usize = 0;
    const res = try b.hc.lookupAndRestorePlanned(&slot_cache, &moe, null, mlx.gpuStream(), &prompt, false, &.{}, null, null, null, false, plan);
    try testing.expect(res.disk_id == null and res.entry_id != 0);
}

test "hot path PC23: a hybrid SSD restore prices the checkpoint and the overlay it loads beside the live state" {
    if (!gpu()) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const b = try Box.create(4);
    defer b.destroy();
    try attachDisk(b, &tmp, &buf);
    b.hc.ssd_first = false;
    b.hc.hybrid = true;
    const s = mlx.gpuStream();
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    const keep = b.open(.keep);
    var cache = try slotCache(b, keep, 2, toks.len);
    defer cache.deinit();
    var live_a = try hybridState(s, 1);
    defer _ = mlx.mlx_array_free(live_a[0].conv_state);
    var live_b = try hybridState(s, 9);
    defer _ = mlx.mlx_array_free(live_b[0].conv_state);
    var cps = [_]SSMCheckpoint{
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &live_a, 256, s),
        try transformer_mod.captureSsmCheckpoint(testing.allocator, &live_b, 512, s),
    };
    defer for (&cps) |*cp| cp.deinit(testing.allocator);
    const d = &b.hc.disk.?;
    _ = try d.appendCommitWithSpec(cache.entries, cache.step, cache.config, &toks, false, &.{}, &cps, null, null, s);
    var prompt: [700]u32 = undefined;
    seq(&prompt, 1);
    const plan = b.hc.planRestore(&prompt, false, &.{}, .dense, true, true);
    try testing.expect(plan.source == .disk);
    try testing.expectEqual(@as(usize, 512), plan.rows);
    // Both checkpoint files: the one restored and the newest beside it, at least one state copy each.
    const one_state = transformer_mod.ssmCheckpointBytes(&cps[0]);
    try testing.expect(plan.hybrid_extra >= 2 * one_state);
}

test "hot path PC27: a waiting prompt is priced again at its grant: an SSD record that landed meanwhile is in its terms" {
    if (!gpu()) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const b = try Box.create(4);
    defer b.destroy();
    try attachDisk(b, &tmp, &buf);
    b.hc.ssd_first = false;
    var toks: [800]u32 = undefined;
    seq(&toks, 1);
    var prompt: [900]u32 = undefined;
    seq(&prompt, 1);
    // The pricer the prefill hands the reserve: the restore planned from the cache as it is at the decision.
    const P = struct {
        hc: *HotPrefixCache,
        prompt: []const u32,
        fn price(ctx: ?*anyopaque) Terms {
            const p: *@This() = @ptrCast(@alignCast(ctx.?));
            const plan = p.hc.planRestore(p.prompt, false, &.{}, .dense, false, true);
            return .{ .persistent = MiB, .restore = if (plan.source == .disk) @as(u64, plan.rows) * 2048 else 0 };
        }
    };
    var pctx: P = .{ .hc = &b.hc, .prompt = &prompt };
    var r: reserve_mod.Record = .{};
    b.rs.waitPriced(&r, P.price(&pctx), .{ .ctx = &pctx, .price = P.price }, .new_work);
    try testing.expectEqual(@as(u64, 0), r.entry.restore);
    // While it waits, the session reaches the SSD.
    const keep = b.open(.keep);
    var cache = try slotCache(b, keep, 2, toks.len);
    defer cache.deinit();
    _ = try b.hc.disk.?.appendCommitWithSpec(cache.entries, cache.step, cache.config, &toks, false, &.{}, null, null, null, mlx.gpuStream());
    b.rs.grant(&r);
    try testing.expectEqual(@as(u64, 800 * 2048), r.terms.restore);
}

test "hot path A17: the grant's terms are the facts at the grant, not at the wait" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    var prompt: [640]u32 = undefined;
    seq(&prompt, 1);
    const P = struct {
        hc: *HotPrefixCache,
        prompt: []const u32,
        fn price(ctx: ?*anyopaque) Terms {
            const p: *@This() = @ptrCast(@alignCast(ctx.?));
            const plan = p.hc.planRestore(p.prompt, false, &.{}, .dense, false, true);
            return .{ .persistent = 8 * MiB -| plan.checkout_bytes, .prompt = plan.checkout_layer };
        }
    };
    b.hc.ssd_first = true;
    var pctx: P = .{ .hc = &b.hc, .prompt = &prompt };
    var r: reserve_mod.Record = .{};
    b.rs.waitPriced(&r, P.price(&pctx), .{ .ctx = &pctx, .price = P.price }, .new_work);
    try testing.expectEqual(8 * MiB, r.entry.persistent);
    // The entry it continues lands while it waits: the grant prices the checkout.
    _ = try entryOf(b, &toks);
    b.rs.grant(&r);
    try testing.expect(r.terms.persistent < 8 * MiB);
    try testing.expect(r.terms.prompt > 0);
}

test "hot path PC07: a commit that shares the slot's KV claims nothing and lands under load" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    const keep = b.open(.keep);
    var cache = try slotCache(b, keep, 2, toks.len);
    defer cache.deinit();
    const kv = b.held(keep);
    // No room for anything: every claim is refused.
    b.tight(0);
    const C = struct {
        var asked: u64 = 0;
        fn claim(_: ?*anyopaque, bytes: u64) bool {
            asked += bytes;
            return false;
        }
    };
    C.asked = 0;
    var ctx: entries.CommitCtx = .{ .borrower = keep, .claimer = .{ .claim = C.claim } };
    b.hc.commit_ctx = &ctx;
    const st = try b.hc.commit(&cache, &toks, false);
    b.hc.commit_ctx = null;
    try testing.expect(st == .ok);
    try testing.expectEqual(@as(u64, 0), C.asked);
    try testing.expectEqual(kv, b.held(b.hc.entries.items[0].account));
}

test "hot path PC12: a declined RAM-first spill is a claimed staging job; refused, nothing is staged" {
    if (!gpu()) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const b = try Box.create(4);
    defer b.destroy();
    try attachDisk(b, &tmp, &buf);
    b.hc.ssd_first = false;
    // A budget nothing restorable fits: the commit declines and offers the candidate to the SSD tier.
    b.hc.max_kv_bytes = 1;
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    const keep = b.open(.keep);
    var cache = try slotCache(b, keep, 2, toks.len);
    defer cache.deinit();
    const S = struct {
        var asked: u64 = 0;
        var grant = false;
        var ended: u32 = 0;
        fn begin(_: ?*anyopaque, bytes: u64) ?Handle {
            asked = bytes;
            return if (grant) Handle.none else null;
        }
        fn end(_: ?*anyopaque) void {
            ended += 1;
        }
        fn claim(_: ?*anyopaque, _: u64) bool {
            return true;
        }
    };
    S.asked = 0;
    S.grant = false;
    S.ended = 0;
    var ctx: entries.CommitCtx = .{ .claimer = .{ .claim = S.claim }, .spill = .{ .begin = S.begin, .end = S.end } };
    b.hc.commit_ctx = &ctx;
    defer b.hc.commit_ctx = null;
    try testing.expect(try b.hc.commit(&cache, &toks, false) == .declined);
    try testing.expect(S.asked > 0);
    try testing.expectEqual(@as(usize, 0), b.hc.disk.?.entryCount());
    S.grant = true;
    try testing.expect(try b.hc.commit(&cache, &toks, false) == .declined);
    try testing.expectEqual(@as(u32, 1), S.ended);
    try testing.expectEqual(@as(usize, 1), b.hc.disk.?.entryCount());
}

test "hot path OL6: the checkout mark is the slot's account handle: a new slot in the same recorder slot does not match it" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    var prompt: [640]u32 = undefined;
    seq(&prompt, 1);
    var slot_cache = try KVCache.init(testing.allocator, 2);
    defer slot_cache.deinit();
    const co = try checkedOut(b, &toks, &prompt, &slot_cache);
    try testing.expect(co.res.checked_out);
    const e = &b.hc.entries.items[0];
    // A leaked mark: the slot's account closes without its release; the next slot takes the same recorder slot.
    _ = b.rs.close(co.keep, .none);
    const next = b.open(.keep);
    try testing.expectEqual(co.keep.index, next.index);
    b.hc.donateCheckout(@bitCast(next));
    try testing.expect(!e.checkout_donated);
    b.hc.releaseCheckout(@bitCast(next), "test");
    try testing.expect(e.checked_out_by != null);
    b.hc.releaseCheckout(@bitCast(co.keep), "test");
}

test "hot path OL7: each slot's restore result is its own: dropping one slot's entry leaves the other's" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    var a: [600]u32 = undefined;
    seq(&a, 1);
    var c: [600]u32 = undefined;
    seq(&c, 30_000);
    _ = try entryOf(b, &a);
    _ = try entryOf(b, &c);
    var pa: [640]u32 = undefined;
    seq(&pa, 1);
    var pcp: [640]u32 = undefined;
    seq(&pcp, 30_000);
    var sa = try KVCache.init(testing.allocator, 2);
    defer sa.deinit();
    var sc = try KVCache.init(testing.allocator, 2);
    defer sc.deinit();
    var moe: usize = 0;
    const ra = try b.hc.lookupAndRestore(&sa, &moe, null, mlx.gpuStream(), &pa, false, &.{}, null, null);
    const rc = try b.hc.lookupAndRestore(&sc, &moe, null, mlx.gpuStream(), &pcp, false, &.{}, null, null);
    try testing.expect(ra.entry_id != rc.entry_id);
    // The first slot's restore fails its check after the second restored: its own entry goes.
    try testing.expect(b.hc.dropRestored(ra.entry_id, ra.disk_id));
    try testing.expectEqual(@as(usize, 1), b.hc.entryCount());
    try testing.expectEqual(rc.entry_id, b.hc.entries.items[0].id);
}

test "hot path OL8: an SSD restore reports the record it read, by the id taken before the restore" {
    if (!gpu()) return error.SkipZigTest;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const b = try Box.create(4);
    defer b.destroy();
    try attachDisk(b, &tmp, &buf);
    b.hc.ssd_first = false;
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    const keep = b.open(.keep);
    var cache = try slotCache(b, keep, 2, toks.len);
    defer cache.deinit();
    const d = &b.hc.disk.?;
    _ = try d.appendCommitWithSpec(cache.entries, cache.step, cache.config, &toks, false, &.{}, null, null, null, mlx.gpuStream());
    const id = d.entries.items[0].id;
    var prompt: [700]u32 = undefined;
    seq(&prompt, 1);
    var slot_cache = try KVCache.init(testing.allocator, 2);
    defer slot_cache.deinit();
    var moe: usize = 0;
    const res = try b.hc.lookupAndRestore(&slot_cache, &moe, null, mlx.gpuStream(), &prompt, false, &.{}, null, null);
    try testing.expect(res.matched > 0);
    try testing.expectEqual(@as(?u64, id), res.disk_id);
}

/// A foreign account in the box's reserve, fed by a writer.
const Sink = struct {
    rs: *reserve_mod.Reserve,
    h: Handle,
    closed: bool = false,
    fn add(ctx: ?*anyopaque, delta: i64) void {
        const f: *Sink = @ptrCast(@alignCast(ctx.?));
        f.rs.foreignAdd(f.h, delta);
    }
    fn close(ctx: ?*anyopaque) void {
        const f: *Sink = @ptrCast(@alignCast(ctx.?));
        f.closed = true;
    }
};

test "hot path PC30: a blob is the writer's staged host bytes from its submit, while it waits for the permit too, until it is written" {
    const b = try testing.allocator.create(reserve_mod.Fixture);
    defer testing.allocator.destroy(b);
    b.* = reserve_mod.Fixture.init(1 << 40);
    defer b.deinit();
    var rs = b.reserve();
    var sink: Sink = .{ .rs = &rs, .h = rs.open(.foreign).? };
    var w = Writer.init(testing.allocator, testing.io);
    try w.start();
    w.setPaused(true);
    w.setForeign(.{ .ctx = &sink, .add = Sink.add, .close = Sink.close });
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(testing.io, &pbuf)];
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/blob", .{root});
    const bytes = try testing.allocator.alloc(u8, 4096);
    @memset(bytes, 7);
    w.submit(path, bytes);
    try testing.expectEqual(@as(u64, 4096), rs.facts[sink.h.index].foreign);
    // The tier's own staging (a module file not accepted yet) counts in the same account.
    w.noteHost(1000);
    try testing.expectEqual(@as(u64, 5096), rs.facts[sink.h.index].foreign);
    w.noteHost(-1000);
    w.setPaused(false);
    w.drain();
    try testing.expectEqual(@as(u64, 0), rs.facts[sink.h.index].foreign);
    w.deinit();
    w.setForeign(null);
    try testing.expect(sink.closed);
}

test "hot path PC29: staged host bytes are in the reserve's figures at once, not at the next pass" {
    const b = try testing.allocator.create(reserve_mod.Fixture);
    defer testing.allocator.destroy(b);
    b.* = reserve_mod.Fixture.init(1 << 40);
    defer b.deinit();
    var rs = b.reserve();
    var sink: Sink = .{ .rs = &rs, .h = rs.open(.foreign).? };
    var w = Writer.init(testing.allocator, testing.io);
    try w.start();
    w.setPaused(true);
    w.setForeign(.{ .ctx = &sink, .add = Sink.add, .close = Sink.close });
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(testing.io, &pbuf)];
    _ = rs.read();
    const before = rs.recorded;
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/blob", .{root});
    const bytes = try testing.allocator.alloc(u8, 1 << 20);
    w.submit(path, bytes);
    // The very next decision counts them.
    _ = rs.read();
    try testing.expectEqual(before + (1 << 20), rs.recorded);
    w.setPaused(false);
    w.drain();
    w.deinit();
    w.setForeign(null);
}

test "hot path PC32: a budget sizes beside the weights alone: live requests and the cache's own entries are not in its base" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    const base0 = entries.baseBytesOf(b.ledger());
    // A model's weights land: in the base.
    const m = b.open(.model);
    const ma = blk: {
        const scope = b.ledger().scope(m);
        defer scope.leave();
        var flat = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&flat, &[_]c_int{ 1 << 20 }, 1, .float32, mlx.gpuStream()));
        _ = mlx.mlx_array_eval(flat);
        break :blk flat;
    };
    defer _ = mlx.mlx_array_free(ma);
    const base1 = entries.baseBytesOf(b.ledger());
    // Within a page: the test's own small host-side arrays come and go in unscoped meanwhile.
    try near(base0 + b.held(m), base1);
    // A live prefill's KV and a committed entry: the base does not move.
    var toks: [600]u32 = undefined;
    seq(&toks, 1);
    const keep = b.open(.keep);
    var live = try slotCache(b, keep, 2, 900);
    defer live.deinit();
    _ = try entryOf(b, &toks);
    try near(base1, entries.baseBytesOf(b.ledger()));
}

test "hot path PC33: the budget's base is read when asked, so a model loaded a moment ago is in it" {
    if (!gpu()) return error.SkipZigTest;
    const b = try Box.create(4);
    defer b.destroy();
    const m = b.open(.model);
    const before = entries.baseBytesOf(b.ledger());
    const scope = b.ledger().scope(m);
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_zeros(&flat, &[_]c_int{ 1 << 20 }, 1, .float32, mlx.gpuStream()));
    _ = mlx.mlx_array_eval(flat);
    scope.leave();
    try near(before + b.held(m), entries.baseBytesOf(b.ledger()));
}
