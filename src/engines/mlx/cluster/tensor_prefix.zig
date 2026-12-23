//! A tensor prefix stays on the ranks that built it. Only the prompt, identity and byte bill cross the link.
const std = @import("std");
const abi = @import("../../../abi/plugin.zig");
const wire = @import("../../../sdk/util/wire.zig");
const mlx = @import("../../../mlx/ffi.zig");
const driver = @import("../plugin/driver.zig");
const Transformer = @import("../transformer.zig").Transformer;
const dist = @import("distributed.zig");

pub const Op = enum(i32) { begin, store, restore, drop, release };
pub const worker_slot = 0;

fn halves(value: u64) [2]i32 {
    return @bitCast(value);
}

fn word(lo: i32, hi: i32) u64 {
    return @bitCast([2]i32{ lo, hi });
}

fn request(op: Op, id: u64, n: usize, key: u64) wire.Msg {
    const i = halves(id);
    const k = halves(key);
    return .{ dist.OP_PLUGIN_PREFIX, @backingInt(op), i[0], i[1], @intCast(n), k[0], k[1], 0 };
}

/// A refusal is a completed exchange. Finish every rank before rolling back, even if the first declined.
fn exchange(peer: *dist.Peer, m: wire.Msg, prompt: ?mlx.mlx_array) !?u64 {
    if (!peer.ready or peer.failed) return error.DistWorkerLoadFailed;
    errdefer peer.breakTensorLink();
    const link = &peer.split_link;
    var accepted = true;
    var largest: u64 = 0;
    for (1..link.size) |r| {
        const rank: u32 = @intCast(r);
        try link.sendOp(m, rank);
        if (prompt) |a| try link.sendNow(a, rank);
        const ack = try link.recvOp(rank);
        if (!std.mem.eql(i32, ack[0..5], m[0..5])) return error.DistBadMessage;
        const bytes = word(ack[5], ack[6]);
        if (ack[7] == 1 and bytes == 0) {
            accepted = false;
        } else if (ack[7] != 0 or (m[1] == @backingInt(Op.store)) != (bytes != 0) or bytes > std.math.maxInt(i63)) {
            return error.DistBadMessage;
        }
        largest = @max(largest, bytes);
    }
    return if (accepted) largest else null;
}

pub fn begin(peer: *dist.Peer, ids: []const u32, pos: usize, capture: bool) !bool {
    if (pos >= ids.len or ids.len > std.math.maxInt(i32)) return error.DistBadMessage;
    var m = request(.begin, 0, pos, 0);
    m[5] = @intCast(ids.len);
    m[6] = @intFromBool(capture);
    const a = mlx.mlx_array_new_data(ids.ptr, &.{m[5]}, 1, .int32);
    defer _ = mlx.mlx_array_free(a);
    if (a.ctx == null) return error.MlxError;
    if (try exchange(peer, m, a) == null) return false;
    peer.peer_pos = pos;
    return true;
}

pub fn store(peer: *dist.Peer, n: usize, key: u64, bytes: *u64) !?u64 {
    if (n == 0 or n > std.math.maxInt(i32) or bytes.* == 0 or bytes.* > std.math.maxInt(i63)) return null;
    // The warmup cache and the live cache have independent entry counters.
    peer.prefix_serial = try std.math.add(u64, peer.prefix_serial, 1);
    const id = peer.prefix_serial;
    const largest = try exchange(peer, request(.store, id, n, key), null) orelse {
        drop(peer, id);
        return null;
    };
    bytes.* = @max(bytes.*, largest);
    return id;
}

pub fn restore(peer: *dist.Peer, id: u64, n: usize) bool {
    return (exchange(peer, request(.restore, id, n, 0), null) catch null) != null;
}

pub fn drop(peer: *dist.Peer, id: u64) void {
    if (!peer.ready) return; // OP_RELEASE or OP_STOP freed the entire worker table.
    if ((exchange(peer, request(.drop, id, 0, 0), null) catch return) == null) peer.breakTensorLink();
}

/// A cancelled request can leave the scheduler before its slot cleanup reaches the inference thread.
pub fn claim(peer: *dist.Peer, slot: u32) !void {
    if (peer.prefix_owner != slot) release(peer, peer.prefix_owner);
    if (!peer.ready or peer.failed) return error.DistWorkerLoadFailed;
    peer.prefix_owner = slot;
}

pub fn release(peer: *dist.Peer, slot: u32) void {
    if (slot == 0 or slot != peer.prefix_owner) return;
    peer.prefix_owner = 0;
    if (!peer.ready) return;
    if ((exchange(peer, request(.release, 0, 0, 0), null) catch return) == null) peer.breakTensorLink();
    peer.peer_pos = 0;
}

pub const Worker = struct {
    allocator: std.mem.Allocator,
    xfm: *Transformer,
    held: std.AutoHashMapUnmanaged(u64, abi.Handle) = .empty,
    prompt: std.ArrayList(u32) = .empty,
    active: bool = false,
    off: usize = 0,
    width: u32 = 1,

    pub fn deinit(w: *Worker) void {
        w.releaseSlot();
        var it = w.held.valueIterator();
        while (it.next()) |snap| driver.auxFree(w.xfm, snap.*);
        w.held.deinit(w.allocator);
        w.prompt.deinit(w.allocator);
    }

    fn releaseSlot(w: *Worker) void {
        if (w.active) {
            const b = w.xfm.plugin.?;
            b.table.release_slot.?(b.model, worker_slot);
        }
        w.active = false;
        w.off = 0;
        w.prompt.clearRetainingCapacity();
    }

    fn save(w: *Worker, id: u64, n: usize, key: u64, room: u64) ?u64 {
        if (w.prompt.items.len != n + 1 or w.off <= n) return null;
        const snap = driver.auxSnapshot(w.xfm, worker_slot) orelse return null;
        var retained = false;
        defer if (!retained) driver.auxFree(w.xfm, snap);
        var info: abi.AuxSnapshotInfo = .{};
        if (!driver.auxDescribe(w.xfm, snap, &info).isOk() or info.size < @sizeOf(abi.AuxSnapshotInfo) or
            info.n != n or info.prefix_key != key or !std.mem.eql(u32, info.ids.slice(), w.prompt.items[0..n])) return null;
        var actual: u64 = 0;
        if (!driver.auxPrefixKey(w.xfm, info.ids.slice(), null, &actual).isOk() or actual != key) return null;
        const bytes = driver.auxBytes(w.xfm, snap);
        if (bytes == 0 or bytes > room or bytes > std.math.maxInt(i63) or mlx.errorPending()) return null;
        w.held.putNoClobber(w.allocator, id, snap) catch return null;
        retained = true;
        return bytes;
    }

    pub fn accept(w: *Worker, m: wire.Msg, room: u64) !wire.Msg {
        const op = std.enums.fromInt(Op, m[1]) orelse return error.DistBadMessage;
        const id = word(m[2], m[3]);
        if (m[4] < 0 or m[7] != 0) return error.DistBadMessage;
        const n: usize = @intCast(m[4]);
        var ack = m;
        @memset(ack[5..], 0);
        const had_error = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had_error);
        switch (op) {
            .begin => {
                if (m[5] != w.prompt.items.len or n >= w.prompt.items.len or (m[6] != 0 and m[6] != 1) or
                    (n != 0 and w.off != n)) return error.DistBadMessage;
                w.active = true;
                const v = driver.auxBeginPrompt(w.xfm, worker_slot, w.prompt.items, null, n, m[6] == 1);
                if (v.isOk() and !mlx.errorPending()) w.off = n else ack[7] = 1;
            },
            .store => {
                if (id == 0 or n == 0 or w.held.contains(id)) return error.DistBadMessage;
                if (w.save(id, n, word(m[5], m[6]), room)) |bytes| {
                    ack[5..7].* = halves(bytes);
                } else ack[7] = 1;
            },
            .restore => {
                if (id == 0 or n == 0) return error.DistBadMessage;
                const snap = w.held.get(id);
                w.active = true;
                if (snap != null and driver.auxRestoreAt(w.xfm, worker_slot, snap.?, n).isOk() and !mlx.errorPending()) {
                    w.off = n;
                } else ack[7] = 1;
            },
            .drop => if (w.held.fetchRemove(id)) |e| driver.auxFree(w.xfm, e.value),
            .release => w.releaseSlot(),
        }
        return ack;
    }
};
