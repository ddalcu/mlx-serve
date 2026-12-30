//! Append-only rows on the GPU that the states of one chat hold together. Each holder reads its own first rows, and one of
//! them writes behind them all, in place, so a saved state costs none. Rows are copied only for a second holder that goes on
//! from the middle, and they go with their last holder. Inference thread only.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const arrayBytes = @import("cache.zig").arrayBytes;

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
        const b = try self.room(self.used + n, s);
        var cast = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cast);
        try mlx.check(mlx.mlx_astype(&cast, x, self.dtype, s));
        b.replace(try update(b.buf, cast, self.used, s));
        self.used += n;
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

    /// Stops writing until the next append: an error that MLX tells meanwhile is not its own, and costs nobody the rows.
    pub fn rest(self: *Rows) void {
        const h = self.at orelse return;
        h.end = self.used;
        h.rest();
    }

    /// Keeps the first `n` rows. The buffer keeps its size.
    pub fn cut(self: *Rows, n: usize) void {
        self.used = n;
        const h = self.at orelse return;
        h.end = n;
        h.of.settle();
    }

    /// Rows [0, n) (caller frees).
    pub fn view(self: *const Rows, n: usize, s: S) !A {
        if (!self.whole()) return error.RowsLost;
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_slice(&out, self.array(), &.{ 0, 0 }, 2, &.{ @intCast(n), @intCast(self.width) }, 2, &.{ 1, 1 }, 2, s));
        return out;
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

    /// False once MLX failed while another holder wrote, as the buffer may lack what that was to put in, or if `hold` failed.
    pub fn whole(self: *const Rows) bool {
        const h = self.at orelse return self.used == 0;
        return h.of.writer == h or h.of.whole();
    }
};

const Holder = struct {
    of: *Buffer,
    /// Rows in use when it came; the writer's own move on.
    end: usize,
    use: Rows.Use,

    fn rest(h: *Holder) void {
        const b = h.of;
        if (b.writer != h) return;
        // Its last step can still fail. MLX tells that here, or at some later call of anyone.
        if (!mlx.arrayIsAvailable(b.buf)) _ = mlx.mlx_synchronize(b.s);
        b.lost = !b.whole();
        b.writer = null;
    }

    fn leave(h: *Holder) void {
        const b = h.of;
        if (b.holders.items.len > 1) h.rest();
        _ = b.holders.swapRemove(std.mem.indexOfScalar(*Holder, b.holders.items, h).?);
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
        for (b.holders.items) |h| n = @max(n, if (h == except) 0 else h.end);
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
        // Rows from `at` on change: its copy, and the buffer it is one of, no longer have the same there.
        b.copied = @min(b.copied, at);
        if (b.source) |o| o.copied = @min(o.copied, at);
        return true;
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

    /// A holder left or needs less. Without a writer, those that stay move into the copy that has their rows too: else every
    /// turn that copies its prompt would leave a buffer behind.
    fn settle(b: *Buffer) void {
        if (b.holders.items.len == 0) return b.destroy();
        if (b.writer != null or b.lost) return;
        if (b.copy) |c| if (b.top(null) <= b.copied and c.whole()) b.moveTo(c);
    }

    fn moveTo(b: *Buffer, c: *Buffer) void {
        c.holders.ensureUnusedCapacity(gpa, b.holders.items.len) catch return;
        for (b.holders.items) |h| {
            h.of = c;
            c.holders.appendAssumeCapacity(h);
        }
        b.destroy();
    }

    fn destroy(b: *Buffer) void {
        if (b.copy) |c| c.source = null;
        if (b.source) |o| o.copy = null;
        _ = mlx.mlx_array_free(b.buf);
        b.holders.deinit(gpa);
        gpa.destroy(b);
    }
};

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
    const count: [10000]f32 = count: {
        @setEvalBranchQuota(20000);
        break :count std.simd.iota(f32, 10000);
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
        return error.HoldsOtherBuffers;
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

    /// Rows whose last step, a large copy, is still under way.
    fn busy(l: *const Lab) !Rows {
        var r = try Rows.adopt(try rows().grown(200_000, l.s), 200_000, .live, l.s);
        _ = try r.room(250_000, l.s);
        try @import("../../mlx/ops.zig").asyncMany(&.{r.array()});
        return r;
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
    // The state left in the chat's buffer moves into the copy, which has its rows too.
    for ([_]*Rows{ &turn, &answer }) |r| r.deinit();
    try l.expectHeld(&.{aside.bytes()});
    aside.deinit();
    try l.expect(&prompt, Lab.count[0..4000]);
    prompt.deinit();
    try l.expectHeld(&.{});
}

test "shared rows: MLX failing while one holder writes loses the rows for the others, and a failure without a writer does not" {
    const l = try Lab.init();
    defer l.deinit();
    defer mlx.dropLatchedErrorUnless(false);
    var kept = try Rows.adopt(try Lab.rows().grown(100, l.s), 100, .kept, l.s);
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
    try testing.expect(!(Rows{ .used = 1, .width = 1, .dtype = .float32 }).whole()); // its hold failed
    // The step under way when its writer rests or leaves is over by then, so none that fails later can be that one.
    var last = try l.busy();
    defer last.deinit();
    var saved = try last.hold(.kept);
    defer saved.deinit();
    last.rest();
    try testing.expect(mlx.arrayIsAvailable(saved.array()));
    mlx.latchErrorForTest("[metal::malloc] unable to allocate");
    try testing.expect(saved.whole());
}

test "shared rows: a holder that shares its rows with nobody leaves without waiting for its last step" {
    const l = try Lab.init();
    defer l.deinit();
    for (0..50) |_| { // a busy machine can finish a step in between, but not each time
        var lone = try l.busy();
        var step = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(step);
        try mlx.check(mlx.mlx_array_set(&step, lone.array()));
        lone.deinit();
        if (!mlx.arrayIsAvailable(step)) return;
    }
    return error.WaitsForItsLastStep;
}

test "shared rows: any order of writes, rollbacks, cuts, forks and ends leaves every holder its own rows, each buffer billed once" {
    const l = try Lab.init();
    defer l.deinit();
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var all: std.ArrayList(struct { r: Rows, ids: []const f32 = &.{}, use: Rows.Use = .live }) = .empty;
    var prng: std.Random.DefaultPrng = .init(55);
    const rnd = prng.random();
    var next: usize = 0;
    for (0..1500) |step| {
        const what = rnd.uintLessThan(u8, 10);
        if (all.items.len == 0 or (what == 0 and all.items.len < 2)) try all.append(a, .{ .r = Lab.rows() });
        const k = rnd.uintLessThan(usize, all.items.len);
        const o = &all.items[k];
        if (what <= 2 and all.items.len < 6) {
            const use = rnd.enumValue(Rows.Use);
            try all.append(a, .{ .r = try o.r.hold(use), .ids = o.ids, .use = use });
        } else if (what == 3) {
            o.r.deinit();
            _ = all.swapRemove(k);
        } else if (what == 9) o.r.rest() else {
            if (what == 4 and o.r.used > 0) {
                o.ids = o.ids[0 .. 1 + rnd.uintLessThan(usize, o.r.used)];
                if (o.use == .live) o.r.used = o.ids.len else o.r.cut(o.ids.len);
            }
            if (o.use == .kept) continue;
            const new = try a.alloc(f32, 1 + rnd.uintLessThan(usize, if (what == 5) 400 else 3));
            for (new, next..) |*x, i| x.* = @floatFromInt(i);
            next += new.len;
            try l.write(&o.r, new);
            o.ids = try std.mem.concat(a, f32, &.{ o.ids, new });
        }
        var billed: [6]u64 = undefined;
        for (all.items, billed[0..all.items.len]) |*h, *n| n.* = h.r.billed();
        try l.expectHeld(billed[0..all.items.len]);
        if (step % 25 == 0) for (all.items) |*h| try l.expect(&h.r, h.ids);
    }
    for (all.items) |*h| {
        try l.expect(&h.r, h.ids);
        h.r.deinit();
    }
    try l.expectHeld(&.{});
}
