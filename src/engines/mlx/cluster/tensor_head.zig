//! An MTP head on a tensor group: rank 0 names each head step and every rank runs it on its own part of the head, its
//! own head cache and its own copy of the trunk's rows. No hidden rows cross the link.
const std = @import("std");
const abi = @import("../../../abi/plugin.zig");
const wire = @import("../../../sdk/util/wire.zig");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const cache_ops = @import("../kv/cache_ops.zig");
const PluginRef = @import("../spec/mtp_head_ref.zig").MtpCacheRef.PluginRef;
const driver = @import("../plugin/driver.zig");
const head = @import("../plugin/head.zig");
const dist = @import("distributed.zig");

const Array = mlx.mlx_array;

/// One head forward as rank 0 runs it.
pub const Step = struct {
    /// Rows the head cache holds before the step; a worker that holds more drops the rest.
    kv_len: u32,
    pos: u32,
    logits: abi.Logits = .none,
    want_hidden: bool,
    /// The step reads the trunk's rows from this position on, or the head's last output when null.
    trunk_at: ?u32,

    fn msg(st: Step, tokens: []const u32) !wire.Msg {
        const max = std.math.maxInt(i32);
        if (tokens.len == 0 or tokens.len > max or st.kv_len > max or st.pos > max or (st.trunk_at orelse 0) > max or st.logits == .all_rows) return error.DistBadMessage;
        const flags: i32 = @as(i32, @backingInt(st.logits)) | @as(i32, @intFromBool(st.want_hidden)) << 4;
        const tok0: i32 = if (tokens.len == 1) @intCast(tokens[0]) else 0;
        return .{ dist.OP_PLUGIN_TP_HEAD, @intCast(tokens.len), @intCast(st.kv_len), @intCast(st.pos), flags, if (st.trunk_at) |at| @intCast(at) else -1, tok0, 0 };
    }

    fn parse(m: wire.Msg) !Step {
        if (m[1] <= 0 or m[2] < 0 or m[3] < 0 or m[4] & ~@as(i32, 0x1f) != 0 or m[5] < -1 or m[6] < 0) return error.DistBadMessage;
        const logits = std.enums.fromInt(abi.Logits, m[4] & 0xf) orelse return error.DistBadMessage;
        if (logits == .all_rows) return error.DistBadMessage;
        return .{ .kv_len = @intCast(m[2]), .pos = @intCast(m[3]), .logits = logits, .want_hidden = m[4] & 0x10 != 0, .trunk_at = if (m[5] < 0) null else @intCast(m[5]) };
    }
};

/// Rank 0: every worker enters this step before rank 0's own sums need it.
pub fn broadcast(peer: *dist.Peer, st: Step, tokens: []const u32) !void {
    const m = try st.msg(tokens);
    if (!peer.head_steps) return error.PluginForwardUnsupported;
    if (!peer.ready) try peer.awaitReady();
    errdefer peer.breakTensorLink();
    try dist.sendPluginStep(peer.split_link, m, if (tokens.len > 1) @ptrCast(tokens) else &.{}, .{});
    peer.exchanges += 1;
}

/// Evaluates a head step's output and the rows it appended: its sums must end before the next message.
pub fn drain(ref: *const PluginRef, out: Array) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    if (out.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, out);
    ref.appendEvalArrays(vec);
    if (mlx.mlx_vector_array_size(vec) > 0) try mlx.check(mlx.mlx_eval(vec));
}

/// The trunk's final hidden rows `[1, n, H]` of one step, from position `at`.
const TrunkRows = struct {
    rows: Array = .{},
    at: usize = 0,

    fn end(t: TrunkRows) usize {
        return if (t.rows.ctx == null) t.at else t.at + @as(usize, @intCast(mlx.getShape(t.rows)[1]));
    }

    fn free(t: *TrunkRows) void {
        if (t.rows.ctx != null) _ = mlx.mlx_array_free(t.rows);
        t.* = .{};
    }
};

/// A worker's side: the request's head history, the head's last output and the trunk rows a step can read.
pub const Worker = struct {
    bound: *const driver.Bound,
    s: mlx.mlx_stream,
    ref: PluginRef,
    out: Array = .{},
    /// The last two trunk steps: a round's first head step also reads the row before the verify.
    trunk: [2]TrunkRows = .{ .{}, .{} },

    /// Loads this rank's part of the head, as rank 0 loads its own; null for a pack that ships none.
    pub fn load(io: std.Io, a: std.mem.Allocator, bound: *const driver.Bound, parsed: *const abi.Parsed, dir: []const u8, s: mlx.mlx_stream) !?Worker {
        const hooks = (bound.table.spec orelse return error.DistHeadMissing).head orelse return error.DistHeadMissing;
        const v = try head.callLoad(io, bound, hooks, parsed, dir, s);
        if (!v.isOk()) {
            if (std.mem.eql(u8, v.why.slice(), "MissingMtpWeight")) return null;
            log.err("[dist] worker: the MTP head did not load ({s})\n", .{v.why.slice()});
            return error.DistHeadLoadFailed;
        }
        return .{ .bound = bound, .s = s, .ref = try PluginRef.init(a, 1) };
    }

    pub fn deinit(w: *Worker) void {
        for (&w.trunk) |*t| t.free();
        if (w.out.ctx != null) _ = mlx.mlx_array_free(w.out);
        w.ref.deinit();
    }

    /// Lets go of the last request's history and rows.
    pub fn reset(w: *Worker) !void {
        const ref = try PluginRef.init(w.ref.kv.allocator, 1);
        var old = w.*;
        w.* = .{ .bound = old.bound, .s = old.s, .ref = ref };
        old.deinit();
    }

    /// Takes the hidden rows of the trunk step at `pos`.
    pub fn keep(w: *Worker, pos: usize, rows: Array) void {
        w.trunk[0].free();
        w.trunk = .{ w.trunk[1], .{ .rows = rows, .at = pos } };
    }

    /// Trunk rows `[at, at + n)` (owned). A row both steps hold comes from the newer one: rank 0 went back past the other.
    fn trunkRows(w: *const Worker, at: usize, n: usize) !Array {
        const old, const new = w.trunk;
        const cut = std.math.clamp(new.at, at, at + n);
        var parts: [2]Array = undefined;
        var count: usize = 0;
        defer for (parts[0..count]) |x| {
            _ = mlx.mlx_array_free(x);
        };
        for ([_]TrunkRows{ old, new }, [_]usize{ at, cut }, [_]usize{ cut, at + n }) |t, lo, hi| {
            if (lo == hi) continue;
            if (lo < t.at or hi > t.end()) {
                log.err("[dist] a head step reads trunk rows {d}..{d}, which this worker does not hold\n", .{ at, at + n });
                return error.DistPeerDiverged;
            }
            parts[count] = mlx.mlx_array_new();
            count += 1;
            const width = mlx.getShape(t.rows)[2];
            try mlx.check(mlx.mlx_slice(&parts[count - 1], t.rows, &[_]c_int{ 0, @intCast(lo - t.at), 0 }, 3, &[_]c_int{ 1, @intCast(hi - t.at), width }, 3, &[_]c_int{ 1, 1, 1 }, 3, w.s));
        }
        const vec = mlx.mlx_vector_array_new_data(&parts, count);
        defer _ = mlx.mlx_vector_array_free(vec);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 1, w.s));
        return out;
    }

    /// Rank 0's head step on this rank's part of the head.
    pub fn step(w: *Worker, m: wire.Msg, body: []const i32) !void {
        const st = try Step.parse(m);
        const tokens: []const i32 = if (body.len == 0) m[6..7] else body;
        const held = w.ref.kv.seqLen(0);
        if (held < st.kv_len) {
            log.err("[dist] a head step starts at {d} rows, this worker's head cache holds {d}\n", .{ st.kv_len, held });
            return error.DistPeerDiverged;
        }
        if (held > st.kv_len) try w.ref.kv.truncate(st.kv_len, w.s);
        if (st.trunk_at == null and (w.out.ctx == null or tokens.len != 1)) return error.DistPeerDiverged;
        const hidden = if (st.trunk_at) |at| try w.trunkRows(at, tokens.len) else w.out;
        defer if (st.trunk_at != null) {
            _ = mlx.mlx_array_free(hidden);
        };
        const ids = mlx.mlx_array_new_data(tokens.ptr, &[_]c_int{ 1, @intCast(tokens.len) }, 2, .int32);
        defer _ = mlx.mlx_array_free(ids);
        var slot: cache_ops.Slot = .{ .kv = &w.ref.kv, .ssm = w.ref.ssm };
        var out: abi.ForwardOut = .{};
        const v = w.bound.table.spec.?.head.?.forward(w.bound.model, &.{
            .mode = if (tokens.len == 1) .decode else .prefill,
            .logits = st.logits,
            .want_hidden = st.want_hidden,
            .rows = @intCast(tokens.len),
            .tokens = .{},
            .ids = .{ .ctx = ids.ctx },
            .positions = .of(&.{st.pos}),
            .caches = .of(&.{slot.handle()}),
            .cache_ops = &cache_ops.ops,
            .hidden_in = .{ .ctx = hidden.ctx },
        }, &out);
        defer driver.freeOut(&out, &.{});
        if (!v.isOk()) {
            log.err("[dist] worker: MTP head step failed: {s}\n", .{v.why.slice()});
            return error.PluginForwardFailed;
        }
        try drain(&w.ref, .{ .ctx = out.hidden.ctx });
        if (!st.want_hidden) return;
        if (out.hidden.ctx == null) return error.PluginForwardFailed;
        if (w.out.ctx != null) _ = mlx.mlx_array_free(w.out);
        w.out = .{ .ctx = out.hidden.ctx };
        out.hidden = .{};
    }
};

// ── tests ──

test "dist: a head step crosses the link whole, and a worker refuses trunk rows it does not hold" {
    const t = std.testing;
    const st: Step = .{ .kv_len = 7, .pos = 9, .logits = .last_row, .want_hidden = true, .trunk_at = 11 };
    try t.expectEqual(st, try Step.parse(try st.msg(&.{42})));
    try t.expectEqual(42, (try st.msg(&.{42}))[6]);
    const chained: Step = .{ .kv_len = 0, .pos = 0, .want_hidden = false, .trunk_at = null };
    try t.expectEqual(chained, try Step.parse(try chained.msg(&.{ 1, 2 })));
    var bad = try st.msg(&.{42});
    bad[4] = @backingInt(abi.Logits.all_rows);
    try t.expectError(error.DistBadMessage, Step.parse(bad));

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var w: Worker = .{ .bound = undefined, .s = s, .ref = try PluginRef.init(t.allocator, 1) };
    defer w.deinit();
    w.keep(4, mlx.mlx_array_new_data(&[_]f32{ 1, 2, 3 }, &.{ 1, 3, 1 }, 3, .float32));
    w.keep(6, mlx.mlx_array_new_data(&[_]f32{ 7, 8 }, &.{ 1, 2, 1 }, 3, .float32));
    // Rows 4 and 5 come from the older step, 6 and 7 from the newer one.
    const rows = try w.trunkRows(4, 4);
    defer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_array_eval(rows));
    try t.expectEqualSlices(f32, &.{ 1, 2, 7, 8 }, mlx.mlx_array_data_float32(rows).?[0..4]);
    try t.expectError(error.DistPeerDiverged, w.trunkRows(7, 2));
    try t.expectError(error.DistPeerDiverged, w.trunkRows(3, 1));
}
