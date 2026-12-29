//! A tensor prefix stays on the ranks that built it. Only the prompt, identity and byte bill cross the link.
const std = @import("std");
const abi = @import("../../../abi/plugin.zig");
const wire = @import("../../../sdk/util/wire.zig");
const log = @import("../../../sdk/util/log.zig");
const mlx = @import("../../../mlx/ffi.zig");
const driver = @import("../plugin/driver.zig");
const Transformer = @import("../transformer.zig").Transformer;
const dist = @import("distributed.zig");
const HostPrefix = @import("../plugin/host_prefix.zig");

pub const Op = enum(i32) {
    begin,
    store,
    restore,
    drop,
    /// The answer to a prompt, so the next store keeps both (`HostPrefix.extend`).
    extend,

    /// Whether token ids follow the message, `m[5]` of them.
    pub fn carriesIds(op: i32) bool {
        return op == @backingInt(Op.begin) or op == @backingInt(Op.extend);
    }
};

fn halves(value: u64) [2]i32 {
    return @bitCast(value);
}

fn word(lo: i32, hi: i32) u64 {
    return @bitCast([2]i32{ lo, hi });
}

/// `gen` is the generation the message is for; a drop names none.
fn request(op: Op, gen: u32, id: u64, n: usize, key: u64) wire.Msg {
    const i = halves(id);
    const k = halves(key);
    return .{ dist.OP_PLUGIN_PREFIX, @backingInt(op), i[0], i[1], @intCast(n), k[0], k[1], @bitCast(gen) };
}

/// A refusal is a completed exchange. Finish every rank before rolling back, even if the first declined.
fn exchange(peer: *dist.Peer, m: wire.Msg, prompt: ?mlx.mlx_array) !?u64 {
    if (!peer.ready or peer.failed) return error.DistWorkerLoadFailed;
    errdefer peer.breakTensorLink();
    // Only a prompt's start moves the group on. A store can come from a generation already replaced.
    if (m[1] == @backingInt(Op.begin) or m[1] == @backingInt(Op.restore)) try peer.select(@bitCast(m[7]));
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

/// A mark is left in the part of a prompt that is read, and only where its state is to be saved.
fn branches(at: u64, pos: usize, len: usize, capture: bool) bool {
    return at == 0 or (capture and at > pos and at < len);
}

/// `branch`: where another saved prompt parts from this one, 0 for nowhere. `marks`: the most it may hold
/// (`HostPrefix.plan`).
pub fn begin(peer: *dist.Peer, gen: u32, ids: []const u32, pos: usize, capture: bool, branch: usize, marks: usize) !bool {
    if (pos >= ids.len or ids.len > std.math.maxInt(i32) or !branches(branch, pos, ids.len, capture) or marks > HostPrefix.max_marks) return error.DistBadMessage;
    var m = request(.begin, gen, word(@intCast(branch), @intCast(marks)), pos, 0);
    m[5] = @intCast(ids.len);
    m[6] = @intFromBool(capture);
    const a = mlx.mlx_array_new_data(ids.ptr, &.{m[5]}, 1, .int32);
    defer _ = mlx.mlx_array_free(a);
    if (a.ctx == null) return error.MlxError;
    return try exchange(peer, m, a) != null;
}

/// Has every worker end what it saves of `gen` where `ids` ends. The last `answer` of them follow the prompt it holds.
pub fn extend(peer: *dist.Peer, gen: u32, ids: []const u32, answer: usize) !bool {
    if (answer == 0 or answer >= ids.len or ids.len > std.math.maxInt(i32)) return false;
    var m = request(.extend, gen, 0, ids.len, 0);
    m[5] = @intCast(answer);
    const a = mlx.mlx_array_new_data(ids[ids.len - answer ..].ptr, &.{m[5]}, 1, .int32);
    defer _ = mlx.mlx_array_free(a);
    if (a.ctx == null) return error.MlxError;
    return try exchange(peer, m, a) != null;
}

pub fn store(peer: *dist.Peer, gen: u32, n: usize, key: u64, bytes: *u64) !?u64 {
    if (n == 0 or n > std.math.maxInt(i32) or bytes.* == 0 or bytes.* > std.math.maxInt(i63)) return null;
    // The warmup cache and the live cache have independent entry counters.
    peer.prefix_serial = try std.math.add(u64, peer.prefix_serial, 1);
    const id = peer.prefix_serial;
    const largest = try exchange(peer, request(.store, gen, id, n, key), null) orelse {
        drop(peer, id);
        return null;
    };
    bytes.* = @max(bytes.*, largest);
    return id;
}

pub fn restore(peer: *dist.Peer, gen: u32, id: u64, n: usize) bool {
    return (exchange(peer, request(.restore, gen, id, n, 0), null) catch null) != null;
}

pub fn drop(peer: *dist.Peer, id: u64) void {
    if (!peer.ready) return; // OP_RELEASE or OP_STOP freed the entire worker table.
    if ((exchange(peer, request(.drop, 0, id, 0, 0), null) catch return) == null) peer.breakTensorLink();
}

/// The snapshots one rank keeps. They outlive the generations they were taken from, which `TensorWorker` holds.
pub const Worker = struct {
    allocator: std.mem.Allocator,
    xfm: *Transformer,
    held: std.AutoHashMapUnmanaged(u64, abi.Handle) = .empty,
    /// The most rows this rank has run in one step.
    width: u32 = 1,

    pub fn deinit(w: *Worker) void {
        var it = w.held.valueIterator();
        while (it.next()) |snap| driver.auxFree(w.xfm, snap.*);
        w.held.deinit(w.allocator);
    }

    fn save(w: *Worker, gen: u32, st: *dist.TensorWorker.State, id: u64, n: usize, key: u64, room: u64) ?u64 {
        // A module's prompt is taken before its last token, the host's where `HostPrefix.reach` or `extend` took it.
        const whole = w.xfm.plugin.?.host_prefix == null;
        if (w.xfm.plugin.?.host_prefix) |h| {
            h.bind(gen, st.slot()) catch return null;
            h.settle(gen, n);
        }
        if (st.prompt.items.len < n or st.pos < n or (whole and (st.prompt.items.len != n + 1 or st.pos == n))) return null;
        const snap = driver.auxSnapshot(w.xfm, gen) orelse return null;
        var retained = false;
        defer if (!retained) driver.auxFree(w.xfm, snap);
        var info: abi.AuxSnapshotInfo = .{};
        if (!driver.auxDescribe(w.xfm, snap, &info).isOk() or info.size < @sizeOf(abi.AuxSnapshotInfo) or
            info.n != n or info.prefix_key != key or !std.mem.eql(u32, info.ids.slice(), st.prompt.items[0..n])) return null;
        var actual: u64 = 0;
        if (!driver.auxPrefixKey(w.xfm, info.ids.slice(), null, &actual).isOk() or actual != key) return null;
        const bytes = driver.auxBytes(w.xfm, snap);
        if (bytes == 0 or bytes > std.math.maxInt(i63) or mlx.errorPending()) return null;
        // The host's rows are the live request's own: keeping them takes no memory now, and rank zero keeps a prompt
        // that is still being answered only where a second copy fits.
        if (whole and bytes > room) {
            const mb = 1024.0 * 1024.0;
            log.info("  [hot-cache] this worker kept no copy of a {d}-token prompt: it needs {d:.2} MB and has room for {d:.2} MB\n", .{ n, @as(f64, @floatFromInt(bytes)) / mb, @as(f64, @floatFromInt(room)) / mb });
            return null;
        }
        w.held.putNoClobber(w.allocator, id, snap) catch return null;
        retained = true;
        return bytes;
    }

    fn extend(w: *Worker, live: *dist.TensorWorker, gen: u32, answer: []const i32, n: usize) bool {
        const h = w.xfm.plugin.?.host_prefix orelse return false;
        const st = live.states.getPtr(gen) orelse return false;
        const prompt = st.prompt.items.len;
        // Rows past the answer, which this rank may still hold, are cut at its next step or here.
        if (prompt + answer.len != n or st.pos < n) return false;
        h.bind(gen, st.slot()) catch return false;
        st.prompt.ensureUnusedCapacity(live.allocator, answer.len) catch return false;
        for (answer) |id| st.prompt.appendAssumeCapacity(std.math.cast(u32, id) orelse {
            st.prompt.shrinkRetainingCapacity(prompt);
            return false;
        });
        if (!h.extend(gen, st.prompt.items)) {
            st.prompt.shrinkRetainingCapacity(prompt);
            return false;
        }
        st.pos = n;
        return true;
    }

    pub fn accept(w: *Worker, live: *dist.TensorWorker, m: wire.Msg, ids: []const i32, room: u64) !wire.Msg {
        const op = std.enums.fromInt(Op, m[1]) orelse return error.DistBadMessage;
        const id = word(m[2], m[3]);
        const gen: u32 = @bitCast(m[7]);
        if (m[4] < 0) return error.DistBadMessage;
        const n: usize = @intCast(m[4]);
        var ack = m;
        @memset(ack[5..], 0);
        const had_error = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had_error);
        switch (op) {
            .begin => {
                if (m[5] != ids.len or n >= ids.len or (m[6] != 0 and m[6] != 1) or m[2] < 0 or m[3] < 0 or m[3] > HostPrefix.max_marks or !branches(@intCast(m[2]), n, ids.len, m[6] == 1)) return error.DistBadMessage;
                const st = try live.state(gen, 0);
                if (n != 0 and st.pos != n) return error.DistBadMessage;
                try st.prompt.resize(live.allocator, ids.len);
                for (st.prompt.items, ids) |*t, v| t.* = std.math.cast(u32, v) orelse return error.DistBadMessage;
                if (w.xfm.plugin.?.host_prefix) |h| try h.bind(gen, st.slot());
                const v = driver.auxBeginPrompt(w.xfm, gen, st.prompt.items, null, n, m[6] == 1);
                if (v.isOk()) if (w.xfm.plugin.?.host_prefix) |h| h.plan(gen, @intCast(m[2]), @intCast(m[3]));
                if (v.isOk() and !mlx.errorPending()) st.pos = n else ack[7] = 1;
            },
            .extend => {
                if (ids.len == 0 or m[5] != ids.len or n <= ids.len) return error.DistBadMessage;
                if (!w.extend(live, gen, ids, n) or mlx.errorPending()) ack[7] = 1;
            },
            .store => {
                if (id == 0 or n == 0 or w.held.contains(id)) return error.DistBadMessage;
                const bytes = if (live.states.getPtr(gen)) |st| w.save(gen, st, id, n, word(m[5], m[6]), room) else null;
                if (bytes) |b| ack[5..7].* = halves(b) else ack[7] = 1;
            },
            .restore => {
                if (id == 0 or n == 0) return error.DistBadMessage;
                const st = try live.state(gen, 0);
                if (w.xfm.plugin.?.host_prefix) |h| try h.bind(gen, st.slot());
                const snap = w.held.get(id);
                if (snap != null and driver.auxRestoreAt(w.xfm, gen, snap.?, n).isOk() and !mlx.errorPending()) {
                    st.pos = n;
                } else ack[7] = 1;
            },
            .drop => if (w.held.fetchRemove(id)) |e| driver.auxFree(w.xfm, e.value),
        }
        return ack;
    }
};
