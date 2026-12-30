//! Append-only rows on the GPU that the states of one chat hold together. Each holder reads its own first rows, and one of
//! them writes behind them all, in place, so a saved state costs none. Rows are copied only for a second holder that goes on
//! from the middle, and they go with their last holder. Inference thread only.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const arrayBytes = @import("cache.zig").arrayBytes;
const materializedOwnedCopy = @import("../../mlx/array.zig").materializedOwnedCopy;

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const gpa = std.heap.c_allocator;

/// One holder's rows: the first `used` of a buffer. The owner may lower `used` again, to roll back what it appended.
pub const Rows = struct {
    at: ?*Holder = null,
    used: usize = 0,
    width: usize,
    dtype: mlx.mlx_dtype,

    /// A `live` holder goes on writing, a `kept` one only stands for a restore.
    pub const Use = enum { live, kept };

    /// The first `used` rows of `buf`, which it takes.
    pub fn adopt(buf: A, used: usize, use: Use, s: S) !Rows {
        return .{ .at = try Buffer.first(buf, s, used, use), .used = used, .width = @intCast(mlx.getShape(buf)[1]), .dtype = mlx.mlx_array_dtype(buf) };
    }

    pub fn hold(self: *const Rows, use: Use) !Rows {
        if (use == .live and !self.whole()) return error.RowsLost;
        var out = self.*;
        if (self.at) |h| out.at = try h.of.join(self.used, use);
        return out;
    }

    pub fn deinit(self: *Rows) void {
        if (self.at) |h| h.leave();
        self.at = null;
    }

    pub fn append(self: *Rows, x: A, s: S) !void {
        const n: usize = @intCast(mlx.getShape(x)[0]);
        if (n == 0) return;
        const end = try std.math.add(usize, self.used, n);
        const b = try self.room(end, s);
        var cast = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cast);
        try mlx.check(mlx.mlx_astype(&cast, x, self.dtype, s));
        b.replace(try update(b.buf, cast, self.used, s));
        self.used = end;
    }

    /// The buffer to write rows [used, end) in: the shared one behind all its holders, else one of its own.
    fn room(self: *Rows, end: usize, s: S) !*Buffer {
        if (!self.whole()) return error.RowsLost;
        const held = self.at;
        if (held) |h| if (h.of.grants(h, self.used)) {
            const cap = h.of.capacity();
            if (end > cap) h.of.replace(try self.grown(@max(end, cap + cap / 4), s));
            return h.of;
        };
        const buf = try self.grown(@max(end, 64, self.used + self.used / 4), s);
        errdefer _ = mlx.mlx_array_free(buf);
        const own = try Buffer.first(buf, s, self.used, .live);
        _ = own.of.grants(own, self.used);
        self.at = own;
        if (held) |h| {
            h.of.copiedTo(own.of, self.used);
            h.leave();
        }
        return own.of;
    }

    fn grown(self: *const Rows, cap: usize, s: S) !A {
        var zeros = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(zeros);
        try mlx.check(mlx.mlx_zeros(&zeros, &.{ @intCast(cap), @intCast(self.width) }, 2, self.dtype, s));
        if (self.used == 0) return zeros;
        const old = try self.view(self.used, s);
        defer _ = mlx.mlx_array_free(old);
        const out = try update(zeros, old, 0, s);
        _ = mlx.mlx_array_free(zeros);
        return out;
    }

    /// Keeps the first `n` rows. The others go once no holder has them.
    pub fn cut(self: *Rows, n: usize) void {
        self.used = n;
        const h = self.at orelse return;
        h.end = n;
        h.of.settle();
    }

    /// Rows [0, n) (caller frees).
    pub fn view(self: *const Rows, n: usize, s: S) !A {
        if (!self.whole()) return error.RowsLost;
        return slice(self.array(), n, s);
    }

    /// The whole buffer, borrowed until the next append of any holder; null before the first row.
    pub fn array(self: *const Rows) A {
        return if (self.at) |h| h.of.buf else .{ .ctx = null };
    }

    /// Puts `buf` in the buffer's place and takes it. Every holder's rows must be the same in it.
    pub fn replace(self: *Rows, buf: A) void {
        self.at.?.of.replace(buf);
    }

    /// Rows this holder can have before an append copies or grows them; 0 where another one writes or reads behind it.
    pub fn capacity(self: *const Rows) usize {
        const h = self.at orelse return 0;
        return if (h.of.open(h, self.used)) h.of.capacity() else 0;
    }

    /// Bytes of the buffer, whoever else holds it.
    pub fn bytes(self: *const Rows) u64 {
        return arrayBytes(self.array());
    }

    /// `bytes` where this holder answers for the buffer, else 0: over all holders every buffer counts once. A live one
    /// does before any kept one, since giving up the kept ones frees nothing then.
    pub fn billed(self: *const Rows) u64 {
        const h = self.at orelse return 0;
        return if (h.of.payer() == h) self.bytes() else 0;
    }

    /// False once MLX failed while another holder wrote: the buffer may lack what that was to put in.
    pub fn whole(self: *const Rows) bool {
        const h = self.at orelse return true;
        return h.of.writer == h or h.of.whole();
    }
};

const Holder = struct {
    of: *Buffer,
    /// Rows in use when it came; the writer's own move on.
    end: usize,
    use: Rows.Use,

    fn leave(h: *Holder) void {
        const b = h.of;
        _ = b.holders.swapRemove(std.mem.indexOfScalar(*Holder, b.holders.items, h).?);
        if (b.writer == h) {
            // Its last step can still fail. MLX tells that here, or at some later call of anyone.
            if (!mlx.arrayIsAvailable(b.buf)) _ = mlx.mlx_synchronize(b.s);
            b.lost = !b.whole();
            b.writer = null;
        }
        gpa.destroy(h);
        b.settle();
    }
};

const Buffer = struct {
    buf: A,
    s: S,
    holders: std.ArrayList(*Holder) = .empty,
    /// The live holder that appends in place, and `mlx.errorCount` when it began.
    writer: ?*Holder = null,
    errors: u64 = 0,
    /// MLX failed while an earlier writer was at it.
    lost: bool = false,
    /// The newest buffer that began as a copy of this one and still has its first `copied` rows, and that one's way back.
    copy: ?*Buffer = null,
    copied: usize = 0,
    source: ?*Buffer = null,

    fn first(buf: A, s: S, used: usize, use: Rows.Use) !*Holder {
        const b = try gpa.create(Buffer);
        errdefer gpa.destroy(b);
        b.* = .{ .buf = buf, .s = s };
        return b.join(used, use);
    }

    fn join(b: *Buffer, end: usize, use: Rows.Use) !*Holder {
        const h = try gpa.create(Holder);
        errdefer gpa.destroy(h);
        try b.holders.append(gpa, h);
        h.* = .{ .of = b, .end = end, .use = use };
        return h;
    }

    fn capacity(b: *const Buffer) usize {
        return @intCast(mlx.getShape(b.buf)[0]);
    }

    fn whole(b: *const Buffer) bool {
        return !b.lost and (b.writer == null or b.errors == mlx.errorCount());
    }

    /// The most rows any holder but `except` reads.
    fn top(b: *const Buffer, except: ?*const Holder) usize {
        var n: usize = 0;
        for (b.holders.items) |h| if (h != except) {
            n = @max(n, h.end);
        };
        return n;
    }

    /// Whether nobody else writes, or reads row `at` or one behind it.
    fn open(b: *const Buffer, h: *const Holder, at: usize) bool {
        return (b.writer == null or b.writer == h) and b.top(h) <= at;
    }

    /// Makes `h` the writer if it may write from row `at` on.
    fn grants(b: *Buffer, h: *Holder, at: usize) bool {
        std.debug.assert(h.use == .live);
        if (!b.open(h, at)) return false;
        if (b.writer == null) b.errors = mlx.errorCount();
        b.writer = h;
        b.changes(at);
        return true;
    }

    /// Rows from `n` on go or change: its copy, and the buffer it is one of, no longer have the same there.
    fn changes(b: *Buffer, n: usize) void {
        b.copied = @min(b.copied, n);
        if (b.source) |o| o.copied = @min(o.copied, n);
    }

    fn replace(b: *Buffer, buf: A) void {
        _ = mlx.mlx_array_free(b.buf);
        b.buf = buf;
    }

    fn payer(b: *const Buffer) *const Holder {
        var best = b.holders.items[0];
        for (b.holders.items[1..]) |h| {
            if (best.use == .live) break;
            if (h.use == .live or h.end > best.end) best = h;
        }
        return best;
    }

    fn copiedTo(b: *Buffer, own: *Buffer, rows: usize) void {
        if (b.copy) |c| c.source = null;
        b.copy = own;
        b.copied = rows;
        own.source = b;
    }

    /// A holder left or needs less. Without a writer, those that stay move into the copy that has their rows too (else every
    /// turn that copies its prompt would leave a buffer behind), or out of one more than twice as long as they need.
    fn settle(b: *Buffer) void {
        if (b.holders.items.len == 0) return b.destroy();
        if (b.writer != null or b.lost) return;
        const rows = b.top(null);
        if (b.copy) |c| if (rows <= b.copied and c.whole()) return b.moveTo(c);
        if (rows == 0 or @max(rows, 64) > b.capacity() / 2) return;
        const had_error = mlx.errorPending();
        b.shrink(@max(rows, 64)) catch mlx.dropLatchedErrorUnless(had_error);
    }

    fn moveTo(b: *Buffer, c: *Buffer) void {
        c.holders.ensureUnusedCapacity(gpa, b.holders.items.len) catch return;
        for (b.holders.items) |h| {
            h.of = c;
            c.holders.appendAssumeCapacity(h);
        }
        b.destroy();
    }

    /// Evaluated at once: until then it holds the long buffer too.
    fn shrink(b: *Buffer, cap: usize) !void {
        const part = try slice(b.buf, cap, b.s);
        defer _ = mlx.mlx_array_free(part);
        const own = try materializedOwnedCopy(b.s, part);
        errdefer _ = mlx.mlx_array_free(own);
        const errors = mlx.errorCount();
        try mlx.check(mlx.mlx_array_eval(own));
        if (mlx.errorCount() != errors) return error.MlxError;
        b.replace(own);
        b.changes(cap);
    }

    fn destroy(b: *Buffer) void {
        if (b.copy) |c| c.source = null;
        if (b.source) |o| o.copy = null;
        _ = mlx.mlx_array_free(b.buf);
        b.holders.deinit(gpa);
        gpa.destroy(b);
    }
};

fn slice(buf: A, n: usize, s: S) !A {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_slice(&o, buf, &.{ 0, 0 }, 2, &.{ @intCast(n), mlx.getShape(buf)[1] }, 2, &.{ 1, 1 }, 2, s));
    return o;
}

/// `buf` with `x` as its rows from `at` on. MLX writes in place where `buf` has no other owner.
fn update(buf: A, x: A, at: usize, s: S) !A {
    const n = mlx.getShape(x);
    const from: c_int = @intCast(at);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice_update(&out, buf, x, &.{ from, 0 }, 2, &.{ from + n[0], n[1] }, 2, &.{ 1, 1 }, 2, s));
    return out;
}

// ── tests

const testing = std.testing;
const system = @import("../util/system.zig");

const Lab = struct {
    const width = 64;
    const count = ids: {
        @setEvalBranchQuota(20000);
        var ids: [10000]f32 = undefined;
        for (&ids, 0..) |*x, i| x.* = i;
        break :ids ids;
    };
    s: S,
    base: u64,
    cache: usize,

    /// MLX's cache off: a buffer from it can be a little larger than asked for.
    fn init() !Lab {
        var cache: usize = 0;
        try testing.expectEqual(0, mlx.mlx_set_cache_limit(&cache, 0));
        try testing.expectEqual(0, mlx.mlx_clear_cache());
        return .{ .s = mlx.mlx_default_cpu_stream_new(), .base = system.memoryNow().active, .cache = cache };
    }

    /// Waits for its last step: the next test's `base` must not hold that one's buffers.
    fn deinit(l: *const Lab) void {
        var was: usize = 0;
        _ = mlx.mlx_synchronize(l.s);
        _ = mlx.mlx_set_cache_limit(&was, l.cache);
        _ = mlx.mlx_stream_free(l.s);
    }

    /// MLX holds buffers of these sizes beside what it held before, and nothing else. Metal and CUDA give whole pages. The
    /// stream's own thread lets a step's inputs go just behind the step.
    fn expectHeld(l: *const Lab, sizes: []const u64) !void {
        var want: u64 = 0;
        for (sizes) |n| want += std.mem.alignForward(u64, n, if (mlx.noGpuBackend()) 1 else 16384);
        for (0..200) |_| {
            _ = mlx.mlx_synchronize(l.s);
            if (system.memoryNow().active - l.base == want) return;
            @import("../util/crt.zig").sleepMs(1);
        }
        try testing.expectEqual(want, system.memoryNow().active - l.base);
    }

    fn rows() Rows {
        return .{ .width = width, .dtype = .float32 };
    }

    fn write(l: *const Lab, r: *Rows, ids: []const f32) !void {
        const all = try testing.allocator.alloc([width]f32, ids.len);
        defer testing.allocator.free(all);
        for (all, ids) |*to, x| to.* = @splat(x);
        const x = mlx.mlx_array_new_data(all.ptr, &.{ @intCast(ids.len), width }, 2, .float32);
        defer _ = mlx.mlx_array_free(x);
        try r.append(x, l.s);
        try mlx.check(mlx.mlx_array_eval(r.array()));
    }

    fn expect(l: *const Lab, r: *const Rows, ids: []const f32) !void {
        try testing.expectEqual(ids.len, r.used);
        if (ids.len == 0) return;
        const v = try r.view(r.used, l.s);
        defer _ = mlx.mlx_array_free(v);
        try mlx.check(mlx.mlx_array_eval(v));
        const got = mlx.mlx_array_data_float32(v).?[0 .. ids.len * width];
        for (ids, 0..) |x, i| for (got[i * width ..][0..width]) |y| try testing.expectEqual(x, y);
    }
};

test "shared rows: MLX holds a chat's rows once for all its states, twice while a fork writes, and none after the last one" {
    const l = try Lab.init();
    defer l.deinit();
    var live = Lab.rows();
    try l.write(&live, Lab.count[0..4000]);
    var prompt = try live.hold(.kept);
    for (0..30) |k| try l.write(&live, Lab.count[4000 + 50 * k ..][0..50]);
    var answer = try live.hold(.kept);
    try l.expectHeld(&.{live.bytes()});
    try testing.expect(live.bytes() <= 5500 * Lab.width * 4 * 5 / 4);
    try testing.expectEqual([3]u64{ live.bytes(), 0, 0 }, [_]u64{ live.billed(), prompt.billed(), answer.billed() });
    live.deinit();
    try testing.expectEqual([2]u64{ 0, answer.bytes() }, [_]u64{ prompt.billed(), answer.billed() });
    // The next turn goes on in place. A question beside the prompt needs its own.
    var turn = try answer.hold(.live);
    try testing.expectEqual(answer.bytes(), turn.capacity() * Lab.width * 4);
    try l.write(&turn, Lab.count[5500..5510]);
    try l.expectHeld(&.{answer.bytes()});
    var aside = try prompt.hold(.live);
    try testing.expectEqual(0, aside.capacity());
    try l.write(&aside, Lab.count[4000..4200]);
    try l.expectHeld(&.{ answer.bytes(), aside.bytes() });
    for ([_]*const Rows{ &prompt, &answer, &turn, &aside }) |r| try l.expect(r, Lab.count[0..r.used]);
    for ([_]*Rows{ &aside, &turn, &prompt }) |r| r.deinit();
    try l.expectHeld(&.{answer.billed()});
    try l.expect(&answer, Lab.count[0..answer.used]);
    answer.deinit();
    try l.expectHeld(&.{});
}

test "shared rows: states left in a buffer move into the copy that holds their rows, and out of one far too long" {
    const l = try Lab.init();
    defer l.deinit();
    var old = Lab.rows();
    try l.write(&old, Lab.count[0..3000]);
    var prompt = try old.hold(.kept);
    defer prompt.deinit();
    try l.write(&old, Lab.count[3000..3500]);
    // The next turn goes on from the prompt, its answer rendered otherwise.
    var turn = try prompt.hold(.live);
    try l.write(&turn, Lab.count[3000..10000]);
    try l.expectHeld(&.{ old.bytes(), turn.bytes() });
    old.deinit();
    try l.expectHeld(&.{turn.bytes()});
    try testing.expectEqual(prompt.array().ctx, turn.array().ctx);
    // A question beside the prompt is saved and cut to its start: the prompt cannot move into that.
    var aside = try prompt.hold(.live);
    try l.write(&aside, Lab.count[3000..3010]);
    var part = try aside.hold(.kept);
    defer part.deinit();
    aside.deinit();
    part.cut(100);
    turn.deinit();
    try l.expectHeld(&.{ 3000 * Lab.width * 4, 100 * Lab.width * 4 });
    for ([_]*const Rows{ &part, &prompt }) |x| try l.expect(x, Lab.count[0..x.used]);
}

test "shared rows: MLX failing while one holder writes loses the rows for the others, and a failure without a writer does not" {
    const l = try Lab.init();
    defer l.deinit();
    defer mlx.dropLatchedErrorUnless(false);
    var kept = kept: {
        var live = Lab.rows();
        defer live.deinit();
        try l.write(&live, Lab.count[0..100]);
        break :kept try live.hold(.kept);
    };
    defer kept.deinit();
    mlx.latchErrorForTest("[metal::malloc] unable to allocate");
    try testing.expect(kept.whole());
    var next = try kept.hold(.live);
    var beside = try kept.hold(.live);
    defer beside.deinit();
    try l.write(&next, Lab.count[100..110]);
    try testing.expect(kept.whole());
    mlx.latchErrorForTest("[metal::malloc] unable to allocate");
    try testing.expect(!kept.whole() and next.whole());
    try testing.expectError(error.RowsLost, l.write(&beside, Lab.count[100..101]));
    try testing.expectError(error.RowsLost, beside.view(1, l.s));
    next.deinit();
    try testing.expect(!kept.whole());
    try testing.expectError(error.RowsLost, kept.hold(.live));
    // The step under way when its writer leaves is over by then, so none that fails later can be that one.
    var last = try Rows.adopt(try Lab.rows().grown(200_000, l.s), 200_000, .live, l.s);
    var saved = try last.hold(.kept);
    defer saved.deinit();
    _ = try last.room(250_000, l.s);
    try @import("../../mlx/ops.zig").asyncMany(&.{last.array()});
    last.deinit();
    try testing.expect(mlx.arrayIsAvailable(saved.array()));
    mlx.latchErrorForTest("[metal::malloc] unable to allocate");
    try testing.expect(saved.whole());
}

test "shared rows: any order of writes, rollbacks, cuts, forks and ends leaves every holder its own rows, each buffer billed once" {
    const l = try Lab.init();
    defer l.deinit();
    const One = struct { r: Rows, ids: std.ArrayList(f32) = .empty, live: bool = true };
    var all: std.ArrayList(One) = .empty;
    defer all.deinit(testing.allocator);
    var prng: std.Random.DefaultPrng = .init(3);
    const rnd = prng.random();
    var next: f32 = 0;
    for (0..1500) |step| {
        const k = if (all.items.len == 0) 0 else rnd.uintLessThan(usize, all.items.len);
        const what = rnd.uintLessThan(u8, 10);
        if (all.items.len == 0 or (what == 0 and all.items.len < 4)) {
            try all.append(testing.allocator, .{ .r = Lab.rows() });
        } else if (what <= 2 and all.items.len < 12) {
            const live = rnd.boolean();
            const o = &all.items[k];
            try all.append(testing.allocator, .{ .r = try o.r.hold(if (live) .live else .kept), .ids = try o.ids.clone(testing.allocator), .live = live });
        } else if (what == 3) {
            var o = all.swapRemove(k);
            o.r.deinit();
            o.ids.deinit(testing.allocator);
        } else {
            const o = &all.items[k];
            if (what == 4 and o.r.used > 0) {
                const n = 1 + rnd.uintLessThan(usize, o.r.used);
                if (o.live) o.r.used = n else o.r.cut(n);
                o.ids.shrinkRetainingCapacity(n);
            }
            if (!o.live) continue;
            var new: [400]f32 = undefined;
            const n = 1 + rnd.uintLessThan(usize, if (what == 5) new.len else 3);
            for (new[0..n]) |*x| {
                x.* = next;
                next += 1;
            }
            try l.write(&o.r, new[0..n]);
            try o.ids.appendSlice(testing.allocator, new[0..n]);
        }
        var billed: [12]u64 = undefined;
        for (all.items, billed[0..all.items.len]) |*o, *n| n.* = o.r.billed();
        try l.expectHeld(billed[0..all.items.len]);
        if (step % 25 == 0) for (all.items) |*o| try l.expect(&o.r, o.ids.items);
    }
    for (all.items) |*o| {
        try l.expect(&o.r, o.ids.items);
        o.r.deinit();
        o.ids.deinit(testing.allocator);
    }
    try l.expectHeld(&.{});
}
