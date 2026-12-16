//! How sdk code reaches the `Host` table: the one a load was handed (`LoadCtx.host`, checked once by `Host.of` and
//! kept in the plugin's per-load state), or the process's (`Host.process`), the same table, for code that holds no
//! load. Anything process-wide is the host's and arrives through the table.

const std = @import("std");
pub const abi = @import("../abi/host.zig");
const Shared = @import("util/shared.zig").Shared;
const log = @import("util/log.zig");

const BufferSplitState = struct {
    base_ops: i32 = 0,
    active_ops: i32 = 0,
    base_mb: i32 = 0,
    active_mb: i32 = 0,
    logged: bool = false,
    logged_ops: bool = false,
};

pub const buffer_split_shared = Shared(BufferSplitState, "buffer_split", .{}, @This());

/// Process-wide command-buffer split coordinator shared across loaded models (`qwen4_exp`,
/// `inkling2`, etc.). Records the host's base value once while unlifted so loading a second model
/// during an active lift never snapshots the lifted value as the base, and never lowers a higher
/// host/user setting.
pub const BufferSplit = struct {
    gpu: ?*const abi.HostGpu = null,
    target_mb: i32 = 0,
    target_ops: i32 = 0,

    pub fn of(raw: ?*const anyopaque, target_mb: i32) BufferSplit {
        const h = Host.of(raw) catch return .{};
        if (h.commandBufferLimits() == null) return .{};
        return .{ .gpu = h.gpu(), .target_mb = target_mb };
    }

    pub fn follow(sp: *BufferSplit, lift: bool) void {
        const g = sp.gpu orelse return;
        const st = buffer_split_shared.get();
        var ops_now: i32 = 0;
        var mb_now: i32 = 0;
        if (st.active_mb == 0) {
            if (!lift or !g.command_buffer_limits(g.ctx, 0, 0, &ops_now, &mb_now).isOk()) return;
            st.base_ops = ops_now;
            st.base_mb = mb_now;
        }
        const ops = if (lift) @max(st.base_ops, sp.target_ops) else st.base_ops;
        const mb = if (lift) @max(st.base_mb, sp.target_mb) else st.base_mb;
        const restore = ops == st.base_ops and mb == st.base_mb;
        if (st.active_mb == 0 and restore) return;
        if (st.active_mb == mb and st.active_ops == ops) return;
        if (g.command_buffer_limits(g.ctx, ops, mb, &ops_now, &mb_now).isOk()) {
            st.active_mb = if (restore) 0 else mb;
            st.active_ops = if (restore) 0 else ops;
            if (!st.logged or (!st.logged_ops and ops > st.base_ops)) {
                st.logged = true;
                st.logged_ops = ops > st.base_ops;
                log.info("[cmdbuf] command-buffer split: {d} ops, {d} MB -> {d} ops, {d} MB\n", .{ st.base_ops, st.base_mb, ops, mb });
            }
        }
    }

    pub fn resetForTest() void {
        buffer_split_shared.get().* = .{};
    }
};

pub const Host = struct {
    t: *const abi.Host,

    /// The table a plugin was handed, refused by name when absent or missing a required member: `Host`'s through
    /// `gpu`, `HostGpu`'s through `gpu_min_size`. Members past them are optional and read through their accessors
    /// (`ane`, `commandBufferLimits`).
    pub fn of(raw: ?*const anyopaque) error{ NoHost, HostTooOld }!Host {
        const t: *const abi.Host = @ptrCast(@alignCast(raw orelse return error.NoHost));
        if (t.size < @offsetOf(abi.Host, "ane") or t.gpu.size < abi.gpu_min_size) return error.HostTooOld;
        return .{ .t = t };
    }

    /// The process's table (`host_process.zig`): the server's in a served load and `plugin check`, built on first use
    /// in any other process, where only the members that need the server are null.
    pub fn process() error{ NoHost, HostTooOld }!Host {
        return of(try @import("host_process.zig").process());
    }

    pub fn gpu(self: Host) *const abi.HostGpu {
        return self.t.gpu;
    }

    /// `HostGpu.row_qmv`, or null on a host without it (a table that stops before it).
    pub fn rowQmv(self: Host) ?@FieldType(abi.HostGpu, "row_qmv") {
        const g = self.t.gpu;
        return if (abi.gpuHas(g, "row_qmv")) g.row_qmv else null;
    }

    /// `HostGpu.command_buffer_limits`, or null on a host without it (a table that stops before it).
    pub fn commandBufferLimits(self: Host) ?@FieldType(abi.HostGpu, "command_buffer_limits") {
        const g = self.t.gpu;
        return if (abi.gpuHas(g, "command_buffer_limits")) g.command_buffer_limits else null;
    }

    /// The Neural Engine, or null: none on this machine or build, a process with no server, or a host older than
    /// `Host.ane`.
    pub fn ane(self: Host) ?*const abi.HostAne {
        return abi.aneOf(self.t);
    }

    // ── Allocator ──

    pub fn allocator(self: Host) std.mem.Allocator {
        return .{ .ptr = @constCast(self.t), .vtable = &vtable };
    }

    const vtable: std.mem.Allocator.VTable = .{ .alloc = vAlloc, .resize = vResize, .remap = vRemap, .free = vFree };

    fn table(p: *anyopaque) *const abi.Host {
        return @ptrCast(@alignCast(p));
    }
    fn vAlloc(p: *anyopaque, len: usize, a: std.mem.Alignment, _: usize) ?[*]u8 {
        const t = table(p);
        return t.alloc(t.ctx, len, @backingInt(a));
    }
    fn vResize(p: *anyopaque, m: []u8, a: std.mem.Alignment, new_len: usize, _: usize) bool {
        const t = table(p);
        return t.resize(t.ctx, m.ptr, m.len, @backingInt(a), new_len);
    }
    fn vRemap(p: *anyopaque, m: []u8, a: std.mem.Alignment, new_len: usize, _: usize) ?[*]u8 {
        const t = table(p);
        return t.remap(t.ctx, m.ptr, m.len, @backingInt(a), new_len);
    }
    fn vFree(p: *anyopaque, m: []u8, a: std.mem.Alignment, _: usize) void {
        const t = table(p);
        t.free(t.ctx, m.ptr, m.len, @backingInt(a));
    }

    // ── Log ──

    pub fn logEnabled(self: Host, level: abi.LogLevel) bool {
        return self.t.log_enabled(self.t.ctx, level);
    }

    /// `log.zig`'s shape: the caller writes the newline. Formatted only when the level is on; a line past 4 KiB is cut.
    pub fn log(self: Host, level: abi.LogLevel, comptime fmt: []const u8, args: anytype) void {
        if (!self.logEnabled(level)) return;
        var buf: [4096]u8 = undefined;
        var w = std.Io.Writer.fixed(&buf);
        w.print(fmt, args) catch {};
        self.t.log(self.t.ctx, level, abi.Str.of(w.buffered()));
    }

    // ── MLX error latch ──

    pub fn latchPending(self: Host) bool {
        return self.t.latch_pending(self.t.ctx);
    }

    /// The checkpoint: the same errors as the host's `checkError` (`OutOfMemory` for the memory class).
    pub fn check(self: Host, site: abi.CheckSite) error{ OutOfMemory, MlxFailure }!void {
        return switch (self.t.latch_check(self.t.ctx, site)) {
            .none => {},
            .out_of_memory => error.OutOfMemory,
            .failure => error.MlxFailure,
        };
    }

    pub fn dropLatchedErrorUnless(self: Host, had_error: bool) void {
        self.t.latch_drop_unless(self.t.ctx, had_error);
    }

    pub fn contextLost(self: Host) bool {
        return self.t.gpu_context_lost(self.t.ctx);
    }

    // ── Kernel cache, levers, metrics, memory ──

    /// The cached kernel's handle (the mlx-c kernel's `ctx`), or null when this build cannot make it.
    pub fn kernel(self: Host, desc: *const abi.KernelDesc) ?*anyopaque {
        return self.t.kernel(self.t.ctx, desc);
    }

    pub fn leverRaw(self: Host, name: []const u8) ?[]const u8 {
        const v = self.t.lever(self.t.ctx, abi.Str.of(name));
        return if (v.ptr == null) null else v.slice();
    }

    /// A diagnostic switch: set and not `0`.
    pub fn leverOn(self: Host, name: []const u8) bool {
        const v = self.leverRaw(name) orelse return false;
        return v.len > 0 and v[0] != '0';
    }

    /// Resolve once at load; `add` is one relaxed atomic add, nothing when metrics are off.
    pub fn counter(self: Host, name: []const u8) Counter {
        return .{ .word = self.t.counter(self.t.ctx, abi.Str.of(name)) };
    }

    pub fn memoryCeiling(self: Host) u64 {
        return self.t.memory_ceiling(self.t.ctx);
    }
};

pub const Counter = struct {
    word: ?*u64 = null,

    pub fn add(self: Counter, n: u64) void {
        if (self.word) |w| _ = @atomicRmw(u64, w, .Add, n, .monotonic);
    }
};

/// A kernel's cache digest over its source and header; comptime for a comptime source.
pub fn digest(source: []const u8, header: []const u8) u64 {
    return std.hash.Wyhash.hash(std.hash.Wyhash.hash(0, header), source);
}

const testing = std.testing;
const FakeHost = @import("testing/fake_host.zig").FakeHost;

test "sdk host: a missing or older table is refused by name" {
    try testing.expectError(error.NoHost, Host.of(null));
    var fake: FakeHost = undefined;
    fake.init(.{});
    var old = fake.table;
    old.size = @offsetOf(abi.Host, "gpu");
    try testing.expectError(error.HostTooOld, Host.of(&old));
    // A host from before `ane` serves every plugin; it just has no Neural Engine to offer.
    old.size = @offsetOf(abi.Host, "ane");
    try testing.expect((try Host.of(&old)).ane() == null);
    var old_gpu = fake.gpu_table;
    old_gpu.size = 16;
    var t = fake.table;
    t.gpu = &old_gpu;
    try testing.expectError(error.HostTooOld, Host.of(&t));
    _ = try Host.of(fake.host());
    // A HostGpu that stops before the optional members (a host older than them) is taken, and they read as null.
    var pre_cbl = fake.gpu_table;
    pre_cbl.size = abi.gpu_min_size;
    var t2 = fake.table;
    t2.gpu = &pre_cbl;
    try testing.expect((try Host.of(&t2)).commandBufferLimits() == null);
    try testing.expect((try Host.of(&t2)).rowQmv() == null);
    try testing.expect((try Host.of(fake.host())).commandBufferLimits() != null);
    try testing.expect((try Host.of(fake.host())).rowQmv() != null);
}

test "sdk host: a lever is on only when set and not 0; a digest names source and header" {
    var fake: FakeHost = undefined;
    fake.init(.{ .levers = &.{ .{ "A", "1" }, .{ "B", "0" }, .{ "C", "" }, .{ "D", "yes" } } });
    const h = try Host.of(fake.host());
    try testing.expect(h.leverOn("A"));
    try testing.expect(!h.leverOn("B"));
    try testing.expect(!h.leverOn("C"));
    try testing.expect(h.leverOn("D"));
    try testing.expect(!h.leverOn("E"));
    try testing.expectEqualStrings("", h.leverRaw("C").?);
    try testing.expectEqual(@as(?[]const u8, null), h.leverRaw("E"));

    try testing.expect(digest("a", "b") != digest("b", "a"));
    try testing.expect(digest("ab", "") != digest("a", "b"));
    comptime std.debug.assert(digest("x", "") == digest("x", ""));
}

test "sdk host: a log line is formatted only when its level is on, and cut at 4 KiB" {
    var fake: FakeHost = undefined;
    fake.init(.{ .level = .info });
    const h = try Host.of(fake.host());
    h.log(.info, "n={d}\n", .{7});
    h.log(.debug, "{d}\n", .{8});
    try testing.expectEqual(@as(usize, 1), fake.lines);
    try testing.expectEqualStrings("n=7\n", fake.last());
    const long: [5000]u8 = @splat('x');
    h.log(.warn, "{s}", .{long});
    try testing.expectEqual(@as(usize, 4096), fake.last().len);
}

test "sdk host BufferSplit: one process base across two models, never lowers higher host limit" {
    const Limits = struct {
        var mb: i32 = 50;
        var ops: i32 = 50;
        fn set(_: ?*anyopaque, new_ops: i32, new_mb: i32, prev_ops: *i32, prev_mb: *i32) callconv(.c) abi.Verdict {
            prev_ops.* = ops;
            if (new_ops > 0) ops = new_ops;
            prev_mb.* = mb;
            if (new_mb > 0) mb = new_mb;
            return abi.Verdict.ok;
        }
    };
    defer BufferSplit.resetForTest();
    BufferSplit.resetForTest();
    Limits.mb = 50;
    var fake: FakeHost = undefined;
    fake.init(.{});
    fake.gpu_table.command_buffer_limits = Limits.set;

    var model_a = BufferSplit.of(fake.host(), 512);
    model_a.target_ops = 250;
    model_a.follow(true);
    try testing.expectEqual(@as(i32, 512), Limits.mb);
    try testing.expectEqual(@as(i32, 250), Limits.ops);

    // Model B loads while Model A is lifted: must NOT snapshot 512 as base.
    var model_b = BufferSplit.of(fake.host(), 200);
    model_b.follow(true);
    try testing.expectEqual(@as(i32, 50), Limits.ops);
    try testing.expectEqual(@as(i32, 200), Limits.mb);
    model_b.follow(false);
    try testing.expectEqual(@as(i32, 50), Limits.mb);

    model_b.follow(true);
    try testing.expectEqual(@as(i32, 200), Limits.mb);
    model_a.follow(false);
    try testing.expectEqual(@as(i32, 50), Limits.mb);

    // Higher host/user limit is never lowered.
    Limits.mb = 1024;
    model_a.follow(true);
    try testing.expectEqual(@as(i32, 250), Limits.ops);
    try testing.expectEqual(@as(i32, 1024), Limits.mb);
    model_a.target_ops = 0;
    model_a.follow(true);
    try testing.expectEqual(@as(i32, 50), Limits.ops);
    Limits.ops = 500;
    model_a.target_ops = 250;
    model_a.follow(true);
    try testing.expectEqual(@as(i32, 1024), Limits.mb);
    model_a.follow(false);
    try testing.expectEqual(@as(i32, 1024), Limits.mb);
    try testing.expectEqual(@as(i32, 500), Limits.ops);
}
