//! SSD-first background writer. The inference thread keeps the device->host readback and
//! hands one writer thread a host byte buffer per file; no mlx handle crosses. Files land
//! `tmp` + `rename`, FIFO, so an entry's `meta.json` (enqueued last) is the last to land.
//! A host-byte permit blocks `submit` past ~1 GiB unwritten; an epoch fence drops staged
//! bytes for a directory about to be removed. POSIX syscalls: this runs off the main thread.

const std = @import("std");
const crt = @import("../../../../sdk/util/crt.zig");
const log = @import("../../../../sdk/util/log.zig");

pub const BlobKind = enum { write, unlink };

/// One staged file (or queued unlink); owned by the queue once accepted.
pub const Blob = struct {
    path: []u8,
    bytes: []u8,
    epoch: u64,
    kind: BlobKind = .write,
};

pub const DEFAULT_PERMIT_BYTES: u64 = 1024 * 1024 * 1024;

/// One blob the writer could not write; the tier invalidates the entry it belonged to.
/// `path` is owned by whoever takes it out of `takeFailures`.
pub const Failure = struct { path: []u8, err_name: []const u8 };

/// Where an injected failure strikes. See `Writer.fail_at`.
pub const FailAt = enum { write, submit };

pub const SubmitResult = enum { accepted, busy };

/// Failed paths kept for attribution; past this `unattributed_failure` is raised.
pub const MAX_RECORDED_FAILURES: usize = 256;

pub const Writer = struct {
    allocator: std.mem.Allocator,
    /// Allocator used for staged `Blob.bytes` (page-backed on macOS Release so
    /// freed safetensors staging buffers return to the OS immediately).
    blob_allocator: std.mem.Allocator,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    work: std.Io.Condition = .init,
    done: std.Io.Condition = .init,
    queue: std.ArrayList(Blob) = .empty,
    pending_bytes: u64 = 0,
    inflight_bytes: u64 = 0,
    /// Set while a blob (a write or an unlink) is in flight; the blob owns the memory.
    inflight_path: ?[]const u8 = null,
    permit_bytes: u64 = DEFAULT_PERMIT_BYTES,
    epoch: u64 = 1,
    running: bool = false,
    /// Test-only: hold the queue so submission order can be inspected.
    paused: bool = false,
    deinited: bool = false,
    thread: ?std.Thread = null,
    /// Failed blobs since the last `takeFailures`.
    failures: std.ArrayList(Failure) = .empty,
    /// A failure that could not be recorded; read-and-clear via `takeUnattributed`.
    unattributed_failure: bool = false,
    /// Test-only: every blob whose path contains this substring fails like a full volume. Owned.
    fail_substr: ?[]u8 = null,
    fail_at: FailAt = .write,
    /// Diagnostics / test bars. Written under the mutex.
    files_written: u64 = 0,
    bytes_written: u64 = 0,
    files_dropped: u64 = 0,
    write_errors: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, io: std.Io) Writer {
        return .{ .allocator = allocator, .blob_allocator = allocator, .io = io };
    }

    pub fn initWithBlobAllocator(allocator: std.mem.Allocator, blob_allocator: std.mem.Allocator, io: std.Io) Writer {
        return .{ .allocator = allocator, .blob_allocator = blob_allocator, .io = io };
    }

    pub fn start(self: *Writer) !void {
        self.mutex.lockUncancelable(self.io);
        if (self.running) {
            self.mutex.unlock(self.io);
            return;
        }
        self.running = true;
        self.mutex.unlock(self.io);
        self.thread = std.Thread.spawn(.{}, loop, .{self}) catch |err| {
            self.mutex.lockUncancelable(self.io);
            self.running = false;
            self.mutex.unlock(self.io);
            return err;
        };
    }

    /// Drain, stop the thread, free anything left. Safe to call twice.
    pub fn deinit(self: *Writer) void {
        self.mutex.lockUncancelable(self.io);
        if (self.deinited) {
            self.mutex.unlock(self.io);
            return;
        }
        self.deinited = true;
        // Lift a pause and wake both condvars before stopping the loop, or `drain` parks forever.
        self.paused = false;
        self.work.broadcast(self.io);
        self.done.broadcast(self.io);
        self.mutex.unlock(self.io);
        self.mutex.lockUncancelable(self.io);
        self.running = false;
        self.paused = false;
        self.work.broadcast(self.io);
        self.done.broadcast(self.io);
        self.mutex.unlock(self.io);
        if (self.thread) |t| t.join();
        self.thread = null;
        self.mutex.lockUncancelable(self.io);
        for (self.queue.items) |*b| self.freeBlob(b);
        self.queue.clearRetainingCapacity();
        self.pending_bytes = 0;
        self.queue.deinit(self.allocator);
        for (self.failures.items) |f| self.allocator.free(f.path);
        self.failures.deinit(self.allocator);
        if (self.fail_substr) |fs| self.allocator.free(fs);
        self.fail_substr = null;
        self.mutex.unlock(self.io);
    }

    fn freeBlob(self: *Writer, b: *Blob) void {
        self.allocator.free(b.path);
        if (b.kind == .write) self.blob_allocator.free(b.bytes);
    }

    /// Stage one file. Takes ownership of both slices on every path, including errors.
    /// Blocks while the unwritten queue is over the permit (the only place the inference
    /// thread waits on the writer). Single producer: the inference thread.
    pub fn submit(self: *Writer, path: []u8, bytes: []u8) void {
        std.debug.assert(!self.deinited);
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (!self.running) {
            // No writer: dropping is correct, the index file rides the same queue.
            self.allocator.free(path);
            self.blob_allocator.free(bytes);
            self.files_dropped += 1;
            return;
        }
        if (self.injectedLocked(path, .submit)) {
            log.warn("  [disk-cache] background write failed: {s} ({s})\n", .{ "InjectedSubmitFailure", path });
            self.noteFailureLocked(path, "InjectedSubmitFailure");
            self.allocator.free(path);
            self.blob_allocator.free(bytes);
            self.files_dropped += 1;
            return;
        }
        while (self.pending_bytes + self.inflight_bytes + bytes.len > self.permit_bytes and
            (self.queue.items.len > 0 or self.inflight_bytes > 0))
        {
            self.done.waitUncancelable(self.io, &self.mutex);
        }
        self.queue.append(self.allocator, .{
            .path = path,
            .bytes = bytes,
            .epoch = self.epoch,
        }) catch {
            self.allocator.free(path);
            self.blob_allocator.free(bytes);
            self.files_dropped += 1;
            return;
        };
        self.pending_bytes += bytes.len;
        self.work.signal(self.io);
    }

    /// Stage without waiting for the byte permit. Only `accepted` transfers both buffers;
    /// `busy` and errors leave them with the caller and the queue unchanged.
    pub fn trySubmit(self: *Writer, path: []u8, bytes: []u8) !SubmitResult {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (!self.running or self.deinited) return error.WriterStopped;
        if (self.injectedLocked(path, .submit)) return error.InjectedSubmitFailure;
        if (self.pending_bytes + self.inflight_bytes + bytes.len > self.permit_bytes and
            (self.queue.items.len > 0 or self.inflight_bytes > 0)) return .busy;
        try self.queue.append(self.allocator, .{
            .path = path,
            .bytes = bytes,
            .epoch = self.epoch,
        });
        self.pending_bytes += bytes.len;
        self.work.signal(self.io);
        return .accepted;
    }

    /// Wait until the files staged for `path_prefix` have been written (or dropped); null = all.
    pub fn drainPrefix(self: *Writer, path_prefix: ?[]const u8) void {
        const pre = path_prefix orelse {
            self.drain();
            return;
        };
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.running) {
            var waiting = false;
            if (self.inflight_path) |p| {
                if (std.mem.startsWith(u8, p, pre)) waiting = true;
            }
            if (!waiting) {
                for (self.queue.items) |b| {
                    if (std.mem.startsWith(u8, b.path, pre)) {
                        waiting = true;
                        break;
                    }
                }
            }
            if (!waiting) return;
            self.done.waitUncancelable(self.io, &self.mutex);
        }
    }

    /// Non-blocking twin of `drainPrefix`: is any blob for `path_prefix` still staged or in flight?
    pub fn pendingPrefix(self: *Writer, path_prefix: []const u8) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.inflight_path) |p| {
            if (std.mem.startsWith(u8, p, path_prefix)) return true;
        }
        for (self.queue.items) |b| {
            if (std.mem.startsWith(u8, b.path, path_prefix)) return true;
        }
        return false;
    }

    /// Wait until every staged file has been written (or dropped).
    pub fn drain(self: *Writer) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.running and (self.queue.items.len > 0 or self.inflight_bytes > 0 or self.inflight_path != null)) {
            self.done.waitUncancelable(self.io, &self.mutex);
        }
    }

    /// `drain` bounded by `timeout`; true once everything staged has landed. Lifts a pause first,
    /// or a paused writer would hold the caller to the timeout for nothing.
    pub fn drainUntil(self: *Writer, timeout: std.Io.Timeout) bool {
        const deadline = timeout.toDeadline(self.io);
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.paused = false;
        self.work.broadcast(self.io);
        while (self.running and (self.queue.items.len > 0 or self.inflight_bytes > 0 or self.inflight_path != null)) {
            self.done.waitTimeout(self.io, &self.mutex, deadline) catch return false;
        }
        return true;
    }

    /// Bytes queued and not yet picked up by the writer thread (the in-flight file excluded).
    pub fn queuedBytes(self: *Writer) u64 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.pending_bytes;
    }

    fn inflightMatchesLocked(self: *const Writer, path_prefix: ?[]const u8) bool {
        if (path_prefix) |pre| {
            const p = self.inflight_path orelse return false;
            return std.mem.startsWith(u8, p, pre);
        }
        return self.inflight_bytes > 0 or self.inflight_path != null;
    }

    /// Epoch fence: staged bytes for `path_prefix` (null = everything) are discarded rather than
    /// written, and only a matching in-flight job is waited out, so unrelated writes never stall.
    pub fn fence(self: *Writer, path_prefix: ?[]const u8) void {
        self.mutex.lockUncancelable(self.io);
        if (path_prefix == null) self.epoch += 1;
        self.discardQueuedLocked(path_prefix);
        while (self.running and self.inflightMatchesLocked(path_prefix)) self.done.waitUncancelable(self.io, &self.mutex);
        self.mutex.unlock(self.io);
    }

    /// Non-blocking unlink coordination for an exact file path: discards any unstarted queued write
    /// for `path`, and if `path` is currently mid-write enqueues a background unlink behind it and
    /// returns `true`. Returns `false` when `path` is not in flight so the caller can unlink directly.
    pub fn unlinkAsync(self: *Writer, path: []const u8) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (!self.running or self.deinited) return false;
        var i: usize = 0;
        var dropped_any = false;
        while (i < self.queue.items.len) {
            const b = &self.queue.items[i];
            if (b.kind == .write and std.mem.eql(u8, b.path, path)) {
                self.pending_bytes -|= b.bytes.len;
                var owned = self.queue.orderedRemove(i);
                self.freeBlob(&owned);
                self.files_dropped += 1;
                dropped_any = true;
            } else {
                i += 1;
            }
        }
        if (dropped_any) self.done.broadcast(self.io);
        const in_flight = if (self.inflight_path) |p| std.mem.eql(u8, p, path) else false;
        if (!in_flight) return false;
        const duped = self.allocator.dupe(u8, path) catch {
            while (self.running and if (self.inflight_path) |p| std.mem.eql(u8, p, path) else false) {
                self.done.waitUncancelable(self.io, &self.mutex);
            }
            return false;
        };
        self.queue.append(self.allocator, .{
            .path = duped,
            .bytes = &.{},
            .epoch = self.epoch,
            .kind = .unlink,
        }) catch {
            self.allocator.free(duped);
            while (self.running and if (self.inflight_path) |p| std.mem.eql(u8, p, path) else false) {
                self.done.waitUncancelable(self.io, &self.mutex);
            }
            return false;
        };
        self.work.signal(self.io);
        return true;
    }

    /// Drop only queued files for this prefix. An in-flight file finishes normally;
    /// `pendingPrefix` tells the caller when it is safe to remove the directory.
    pub fn discardPrefix(self: *Writer, path_prefix: []const u8) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.discardQueuedLocked(path_prefix);
    }

    /// Caller holds the mutex. Discarding one prefix never changes the epoch. A queued unlink
    /// survives: dropping it would orphan a file no index names.
    fn discardQueuedLocked(self: *Writer, path_prefix: ?[]const u8) void {
        var i: usize = 0;
        while (i < self.queue.items.len) {
            const b = &self.queue.items[i];
            const doomed = b.kind == .write and if (path_prefix) |pre| std.mem.startsWith(u8, b.path, pre) else true;
            if (!doomed) {
                i += 1;
                continue;
            }
            self.pending_bytes -|= b.bytes.len;
            var owned = self.queue.orderedRemove(i);
            self.freeBlob(&owned);
            self.files_dropped += 1;
        }
        self.done.broadcast(self.io);
    }

    /// Test-only: hold / release the writer thread.
    /// Is a write to `path` still queued or in flight? Read-only on the queue.
    pub fn isPending(self: *Writer, path: []const u8) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.inflight_path) |p| {
            if (std.mem.eql(u8, p, path)) return true;
        }
        for (self.queue.items) |b| {
            if (std.mem.eql(u8, b.path, path)) return true;
        }
        return false;
    }

    pub fn setPaused(self: *Writer, v: bool) void {
        self.mutex.lockUncancelable(self.io);
        self.paused = v;
        self.work.broadcast(self.io);
        self.mutex.unlock(self.io);
    }

    /// Test-only: the staged paths in write order, duped into `a`. Caller frees each item.
    pub fn stagedPaths(self: *Writer, out: *std.ArrayList([]const u8), a: std.mem.Allocator) !void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        for (self.queue.items) |b| try out.append(a, try a.dupe(u8, b.path));
    }

    pub fn pendingBytes(self: *Writer) u64 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.pending_bytes + self.inflight_bytes;
    }

    /// Hand over every failure recorded since the last call; the caller owns the slice and each `path`.
    pub fn takeFailures(self: *Writer) []Failure {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.failures.toOwnedSlice(self.allocator) catch blk: {
            self.unattributed_failure = true;
            break :blk &[_]Failure{};
        };
    }

    /// Read-and-clear: did a failure go unrecorded since the last call?
    pub fn takeUnattributed(self: *Writer) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const v = self.unattributed_failure;
        self.unattributed_failure = false;
        return v;
    }

    /// Test-only: fail every blob whose path contains `substr` (null clears), the way an ENOSPC does.
    pub fn injectFailure(self: *Writer, substr: ?[]const u8, at: FailAt) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.fail_substr) |fs| self.allocator.free(fs);
        self.fail_substr = if (substr) |sub| (self.allocator.dupe(u8, sub) catch null) else null;
        self.fail_at = at;
    }

    /// Caller holds the mutex.
    fn injectedLocked(self: *Writer, path: []const u8, at: FailAt) bool {
        if (self.fail_at != at) return false;
        const fs = self.fail_substr orelse return false;
        return std.mem.indexOf(u8, path, fs) != null;
    }

    /// Count + record one failed blob. Caller must NOT hold the mutex.
    fn noteFailure(self: *Writer, path: []const u8, err_name: []const u8) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.noteFailureLocked(path, err_name);
    }

    fn noteFailureLocked(self: *Writer, path: []const u8, err_name: []const u8) void {
        self.write_errors += 1;
        if (self.failures.items.len >= MAX_RECORDED_FAILURES) {
            self.unattributed_failure = true;
            return;
        }
        const p = self.allocator.dupe(u8, path) catch {
            self.unattributed_failure = true;
            return;
        };
        self.failures.append(self.allocator, .{ .path = p, .err_name = err_name }) catch {
            self.allocator.free(p);
            self.unattributed_failure = true;
        };
    }

    pub fn writeErrorCount(self: *Writer) u64 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.write_errors;
    }

    pub fn filesWritten(self: *Writer) u64 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.files_written;
    }

    fn loop(self: *Writer) void {
        while (true) {
            self.mutex.lockUncancelable(self.io);
            while (self.running and (self.paused or self.queue.items.len == 0)) self.work.waitUncancelable(self.io, &self.mutex);
            if (!self.running and self.queue.items.len == 0) {
                self.mutex.unlock(self.io);
                return;
            }
            var blob = self.queue.orderedRemove(0);
            self.pending_bytes -|= blob.bytes.len;
            self.inflight_bytes = blob.bytes.len;
            self.inflight_path = blob.path;
            self.mutex.unlock(self.io);

            // Re-read the epoch under the lock, immediately before the write.
            self.mutex.lockUncancelable(self.io);
            const live_epoch = self.epoch;
            const inject = self.injectedLocked(blob.path, .write);
            self.mutex.unlock(self.io);

            var dropped = false;
            if (blob.kind == .unlink) {
                // Not epoch-gated: the file is obsolete whatever a fence did since.
                std.Io.Dir.deleteFileAbsolute(self.io, blob.path) catch {};
            } else if (blob.epoch != live_epoch) {
                dropped = true;
            } else if (inject) {
                log.warn("  [disk-cache] background write failed: {s} ({s})\n", .{ "InjectedWriteFailure", blob.path });
                self.noteFailure(blob.path, "InjectedWriteFailure");
                dropped = true;
            } else if (writeAtomic(blob.path, blob.bytes)) |_| {} else |err| {
                log.warn("  [disk-cache] background write failed: {s} ({s})\n", .{ @errorName(err), blob.path });
                self.noteFailure(blob.path, @errorName(err));
                dropped = true;
            }

            self.mutex.lockUncancelable(self.io);
            if (blob.kind == .write) {
                if (dropped) {
                    self.files_dropped += 1;
                } else {
                    self.files_written += 1;
                    self.bytes_written += blob.bytes.len;
                }
            }
            self.inflight_bytes = 0;
            self.inflight_path = null;
            self.freeBlob(&blob);
            self.done.broadcast(self.io);
            self.mutex.unlock(self.io);
        }
    }
};

/// `<path>.tmp` then rename.
fn writeAtomic(path: []const u8, bytes: []const u8) !void {
    var tmp_buf: [std.fs.max_path_bytes + 8]u8 = undefined;
    if (path.len + 6 >= tmp_buf.len) return error.NameTooLong;
    @memcpy(tmp_buf[0..path.len], path);
    @memcpy(tmp_buf[path.len .. path.len + 4], ".tmp");
    tmp_buf[path.len + 4] = 0;
    const tmp: [:0]const u8 = tmp_buf[0 .. path.len + 4 :0];

    const fd = crt.openWrite(tmp.ptr, true);
    if (fd < 0) return error.OpenFailed;
    defer crt.close(fd);
    var off: usize = 0;
    while (off < bytes.len) {
        const n = crt.write(fd, bytes[off..]);
        if (n < 0) {
            const e = std.c._errno().*;
            if (e == @intFromEnum(std.c.E.INTR) or e == @intFromEnum(std.c.E.AGAIN)) continue;
            return error.WriteFailed;
        }
        if (n == 0) return error.WriteFailed;
        off += @intCast(n);
    }

    var final_buf: [std.fs.max_path_bytes + 1]u8 = undefined;
    if (path.len >= final_buf.len) return error.NameTooLong;
    @memcpy(final_buf[0..path.len], path);
    final_buf[path.len] = 0;
    const final: [:0]const u8 = final_buf[0..path.len :0];
    if (crt.rename(tmp.ptr, final.ptr) != 0) return error.RenameFailed;
}

// ── Tests ──

const testing = std.testing;

test "a full paused queue returns busy and the caller can retry both buffers" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(testing.io, &buf)];

    var w = Writer.init(testing.allocator, testing.io);
    w.permit_bytes = 4;
    try w.start();
    defer w.deinit();
    w.setPaused(true);
    const first = try std.fmt.allocPrint(testing.allocator, "{s}/first.bin", .{root});
    w.submit(first, try testing.allocator.dupe(u8, "full"));

    const path = try std.fmt.allocPrint(testing.allocator, "{s}/retry.bin", .{root});
    const bytes = try testing.allocator.dupe(u8, "next");
    var caller_owns = true;
    defer if (caller_owns) {
        testing.allocator.free(path);
        testing.allocator.free(bytes);
    };
    const result = try w.trySubmit(path, bytes);
    if (result == .accepted) caller_owns = false;
    try testing.expectEqual(.busy, result);
    try testing.expectEqualStrings("next", bytes);
    try testing.expect(w.isPending(first));
    try testing.expect(!w.isPending(path));
    try testing.expectEqual(@as(u64, 4), w.queuedBytes());
    try testing.expectEqual(@as(u64, 0), w.files_dropped);

    bytes[0] = 'N';
    w.setPaused(false);
    w.drain();
    const retried = try w.trySubmit(path, bytes);
    if (retried == .accepted) caller_owns = false;
    try testing.expectEqual(.accepted, retried);
    w.drain();
    const got = try tmp.dir.readFileAlloc(testing.io, "retry.bin", testing.allocator, .limited(16));
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("Next", got);
    try testing.expectEqual(@as(u64, 2), w.filesWritten());
}

test "an oversized singleton is accepted and billed at its actual size" {
    var w = Writer.init(testing.allocator, testing.io);
    w.permit_bytes = 4;
    try w.start();
    defer w.deinit();
    w.setPaused(true);
    w.injectFailure("oversized", .write);
    const path = try testing.allocator.dupe(u8, "/oversized.bin");
    const bytes = try testing.allocator.dupe(u8, "oversized");
    var caller_owns = true;
    defer if (caller_owns) {
        testing.allocator.free(path);
        testing.allocator.free(bytes);
    };
    const result = try w.trySubmit(path, bytes);
    if (result == .accepted) caller_owns = false;
    try testing.expectEqual(.accepted, result);
    try testing.expectEqual(@as(u64, 9), w.pendingBytes());
    try testing.expect(w.pendingPrefix("/oversized"));
    w.setPaused(false);
    w.drain();
    try testing.expectEqual(@as(u64, 0), w.pendingBytes());
    try testing.expectEqual(@as(u64, 1), w.writeErrorCount());
}

test "in-flight bytes hold the permit even when the queue is empty" {
    var w = Writer.init(testing.allocator, testing.io);
    defer w.deinit();
    w.running = true;
    w.permit_bytes = 4;
    w.inflight_path = "/other/inflight.bin";
    w.inflight_bytes = 4;
    const path = try testing.allocator.dupe(u8, "/next.bin");
    const bytes = try testing.allocator.dupe(u8, "x");
    var caller_owns = true;
    defer if (caller_owns) {
        testing.allocator.free(path);
        testing.allocator.free(bytes);
    };
    const result = try w.trySubmit(path, bytes);
    if (result == .accepted) caller_owns = false;
    try testing.expectEqual(.busy, result);
    try testing.expectEqualStrings("x", bytes);
    try testing.expectEqual(@as(u64, 0), w.queuedBytes());
    try testing.expectEqual(@as(u64, 4), w.pendingBytes());
    try testing.expect(w.pendingPrefix("/other/"));
    try testing.expect(!w.isPending(path));
}

test "a stopped or deinited writer returns an error with caller ownership" {
    var w = Writer.init(testing.allocator, testing.io);
    defer w.deinit();
    const path = try testing.allocator.dupe(u8, "/stopped.bin");
    defer testing.allocator.free(path);
    const bytes = try testing.allocator.dupe(u8, "held");
    defer testing.allocator.free(bytes);
    try testing.expectError(error.WriterStopped, w.trySubmit(path, bytes));
    try testing.expectEqualStrings("held", bytes);
    try testing.expectEqual(@as(u64, 0), w.pendingBytes());
    try testing.expectEqual(@as(u64, 0), w.files_dropped);
    w.deinit();
    try testing.expectError(error.WriterStopped, w.trySubmit(path, bytes));
    try testing.expectEqualStrings("/stopped.bin", path);
}

test "injected submission failure leaves both buffers and the queue untouched" {
    var w = Writer.init(testing.allocator, testing.io);
    try w.start();
    defer w.deinit();
    w.setPaused(true);
    w.injectFailure("reject", .submit);
    const path = try testing.allocator.dupe(u8, "/reject.bin");
    defer testing.allocator.free(path);
    const bytes = try testing.allocator.dupe(u8, "held");
    defer testing.allocator.free(bytes);
    try testing.expectError(error.InjectedSubmitFailure, w.trySubmit(path, bytes));
    try testing.expectEqualStrings("/reject.bin", path);
    try testing.expectEqualStrings("held", bytes);
    try testing.expectEqual(@as(u64, 0), w.pendingBytes());
    try testing.expect(!w.pendingPrefix("/reject"));
    try testing.expectEqual(@as(u64, 0), w.files_dropped);
}

test "queue allocation failure returns OutOfMemory with caller ownership" {
    var failing = testing.FailingAllocator.init(testing.allocator, .{});
    const a = failing.allocator();
    var w = Writer.init(a, testing.io);
    try w.start();
    defer w.deinit();
    w.setPaused(true);
    const path = try a.dupe(u8, "/oom.bin");
    defer a.free(path);
    const bytes = try a.dupe(u8, "held");
    defer a.free(bytes);
    failing.fail_index = failing.alloc_index;
    try testing.expectError(error.OutOfMemory, w.trySubmit(path, bytes));
    try testing.expect(failing.has_induced_failure);
    try testing.expectEqualStrings("/oom.bin", path);
    try testing.expectEqualStrings("held", bytes);
    try testing.expectEqual(@as(u64, 0), w.pendingBytes());
    try testing.expect(!w.isPending(path));
    try testing.expectEqual(@as(u64, 0), w.files_dropped);
}

test "prefix cancellation discards queued files without waiting on any in-flight prefix" {
    const Discard = struct {
        writer: *Writer,
        mutex: std.Io.Mutex = .init,
        done: std.Io.Condition = .init,
        finished: bool = false,

        fn run(self: *@This()) void {
            self.writer.discardPrefix("/cancel/");
            self.mutex.lockUncancelable(testing.io);
            defer self.mutex.unlock(testing.io);
            self.finished = true;
            self.done.broadcast(testing.io);
        }

        fn wait(self: *@This()) bool {
            const timeout: std.Io.Timeout = .{ .duration = .{ .raw = .fromSeconds(5), .clock = .boot } };
            const deadline = timeout.toDeadline(testing.io);
            self.mutex.lockUncancelable(testing.io);
            defer self.mutex.unlock(testing.io);
            while (!self.finished) self.done.waitTimeout(testing.io, &self.mutex, deadline) catch return false;
            return true;
        }
    };

    for ([_][]const u8{ "/cancel/inflight.bin", "/other/inflight.bin" }) |inflight| {
        var w = Writer.init(testing.allocator, testing.io);
        defer w.deinit();
        // Hold an in-flight file independently of the queue, without timing a disk write.
        w.running = true;
        w.inflight_path = inflight;
        w.inflight_bytes = 4;
        for ([_][]const u8{ "/cancel/first.bin", "/other/keep.bin", "/cancel/last.bin" }) |p| {
            w.submit(try testing.allocator.dupe(u8, p), try testing.allocator.dupe(u8, "held"));
        }
        const epoch = w.epoch;
        var discard: Discard = .{ .writer = &w };
        const thread = try std.Thread.spawn(.{}, Discard.run, .{&discard});
        const returned = discard.wait();
        const pending_inflight = w.pendingPrefix(inflight);
        w.mutex.lockUncancelable(testing.io);
        const retained_inflight = w.inflight_bytes == 4 and std.mem.eql(u8, w.inflight_path.?, inflight);
        const epoch_unchanged = w.epoch == epoch;
        w.inflight_path = null;
        w.inflight_bytes = 0;
        w.done.broadcast(testing.io);
        w.mutex.unlock(testing.io);
        thread.join();

        try testing.expect(returned);
        try testing.expect(pending_inflight);
        try testing.expect(retained_inflight);
        try testing.expect(epoch_unchanged);
        try testing.expect(!w.pendingPrefix("/cancel/"));
        try testing.expect(w.pendingPrefix("/other/"));
        try testing.expect(w.isPending("/other/keep.bin"));
        try testing.expectEqual(@as(u64, 4), w.queuedBytes());
        try testing.expectEqual(@as(u64, 2), w.files_dropped);
    }
}

test "kv_disk_writer: files land off-thread, in FIFO order, and atomically" {
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(std.testing.io, &buf)];

    var w = Writer.init(testing.allocator, std.testing.io);
    try w.start();
    defer w.deinit();

    var i: usize = 0;
    while (i < 10) : (i += 1) {
        const path = try std.fmt.allocPrint(testing.allocator, "{s}/f{d}.bin", .{ root, i });
        const bytes = try testing.allocator.alloc(u8, 4096);
        @memset(bytes, @intCast(i));
        w.submit(path, bytes);
    }
    w.drain();
    try testing.expectEqual(@as(u64, 10), w.filesWritten());
    try testing.expectEqual(@as(u64, 0), w.pendingBytes());

    i = 0;
    while (i < 10) : (i += 1) {
        var name: [64]u8 = undefined;
        const n = try std.fmt.bufPrint(&name, "f{d}.bin", .{i});
        const got = try tmp.dir.readFileAlloc(std.testing.io, n, testing.allocator, .limited(1 << 20));
        defer testing.allocator.free(got);
        try testing.expectEqual(@as(usize, 4096), got.len);
        try testing.expectEqual(@as(u8, @intCast(i)), got[0]);
        var tname: [72]u8 = undefined;
        const tn = try std.fmt.bufPrint(&tname, "f{d}.bin.tmp", .{i});
        try testing.expectError(error.FileNotFound, tmp.dir.statFile(std.testing.io, tn, .{}));
    }
}

test "kv_disk_writer: the epoch fence drops staged bytes instead of writing them" {
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(std.testing.io, &buf)];

    var w = Writer.init(testing.allocator, std.testing.io);
    const p0 = try std.fmt.allocPrint(testing.allocator, "{s}/never.bin", .{root});
    const b0 = try testing.allocator.alloc(u8, 16);
    w.submit(p0, b0);
    try testing.expectEqual(@as(u64, 1), w.files_dropped);

    try w.start();
    defer w.deinit();
    w.fence(null);
    const after_fence = w.epoch;
    try testing.expect(after_fence > 1);
    try testing.expectError(error.FileNotFound, tmp.dir.statFile(std.testing.io, "never.bin", .{}));
}

test "kv_disk_writer: the host-byte permit bounds staged bytes" {
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(std.testing.io, &buf)];

    var w = Writer.init(testing.allocator, std.testing.io);
    w.permit_bytes = 64 * 1024;
    try w.start();
    defer w.deinit();

    var i: usize = 0;
    while (i < 32) : (i += 1) {
        const path = try std.fmt.allocPrint(testing.allocator, "{s}/p{d}.bin", .{ root, i });
        const bytes = try testing.allocator.alloc(u8, 16 * 1024);
        @memset(bytes, 7);
        w.submit(path, bytes);
        try testing.expect(w.pendingBytes() <= w.permit_bytes + 16 * 1024);
    }
    w.drain();
    try testing.expectEqual(@as(u64, 32), w.filesWritten());
}

test "kv_disk_writer: a PAUSED writer deinits without blocking" {
    // A test that pauses the writer and then fails must not hang the suite.
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(std.testing.io, &buf)];

    var w = Writer.init(testing.allocator, std.testing.io);
    try w.start();
    w.setPaused(true);
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/held.bin", .{root});
    const bytes = try testing.allocator.alloc(u8, 4096);
    @memset(bytes, 3);
    w.submit(path, bytes);
    try testing.expect(w.pendingBytes() > 0);

    w.deinit();
    try testing.expect(w.thread == null);
    w.deinit();
}

test "kv_disk_writer: drainUntil lifts a pause and reports the queue landed" {
    // The shutdown flush drains under a deadline; a paused writer must not eat it.
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(std.testing.io, &buf)];

    var w = Writer.init(testing.allocator, std.testing.io);
    try w.start();
    defer w.deinit();
    w.setPaused(true);
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/held.bin", .{root});
    const bytes = try testing.allocator.alloc(u8, 4096);
    @memset(bytes, 5);
    w.submit(path, bytes);

    const timeout: std.Io.Timeout = .{ .duration = .{ .raw = .fromSeconds(30), .clock = .boot } };
    try testing.expect(w.drainUntil(timeout));
    try testing.expectEqual(@as(u64, 1), w.filesWritten());
    _ = try tmp.dir.statFile(std.testing.io, "held.bin", .{});
}

test "kv_disk_writer: fence skips unrelated in-flight files and unlinkAsync drops queued or queues behind in-flight" {
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(std.testing.io, &buf)];

    const Releaser = struct {
        fn clearAfter(w: *Writer, done_flag: ?*std.atomic.Value(bool), delay_ms: u32) void {
            var waited: u32 = 0;
            while (waited < delay_ms) : (waited += 5) {
                if (done_flag) |f| if (f.load(.acquire)) return;
                std.Io.sleep(w.io, .fromMilliseconds(5), .real) catch {};
            }
            w.mutex.lockUncancelable(w.io);
            w.inflight_bytes = 0;
            w.inflight_path = null;
            w.done.broadcast(w.io);
            w.mutex.unlock(w.io);
        }
    };

    // 1. fence(other_prefix) returns without waiting for an unrelated in-flight file.
    //    Releaser clears the marker after 200 ms only if fence stalls, so a regression fails cleanly.
    {
        var w = Writer.init(testing.allocator, std.testing.io);
        defer w.deinit();
        w.running = true;
        w.inflight_path = "/other/s0139264.safetensors";
        w.inflight_bytes = 64;
        var fence_returned = std.atomic.Value(bool).init(false);
        const t = try std.Thread.spawn(.{}, Releaser.clearAfter, .{ &w, &fence_returned, @as(u32, 200) });
        defer {
            fence_returned.store(true, .release);
            t.join();
            w.inflight_path = null;
            w.inflight_bytes = 0;
        }
        w.fence("/target/s0016384.safetensors");
        fence_returned.store(true, .release);
        w.mutex.lockUncancelable(w.io);
        const still_inflight = w.inflight_bytes;
        w.mutex.unlock(w.io);
        try testing.expectEqual(@as(u64, 64), still_inflight);
    }

    // 2. fence(matching_prefix) still waits until a matching in-flight file completes.
    {
        var w = Writer.init(testing.allocator, std.testing.io);
        defer w.deinit();
        w.running = true;
        w.inflight_path = "/target/s0016384.safetensors";
        w.inflight_bytes = 64;
        const t = try std.Thread.spawn(.{}, Releaser.clearAfter, .{ &w, null, @as(u32, 10) });
        defer {
            t.join();
            w.inflight_path = null;
            w.inflight_bytes = 0;
        }
        w.fence("/target/");
        w.mutex.lockUncancelable(w.io);
        const still_inflight = w.inflight_bytes;
        w.mutex.unlock(w.io);
        try testing.expectEqual(@as(u64, 0), still_inflight);
    }

    // 3. unlinkAsync drops a queued write for the exact path without blocking and returns false when not in flight.
    {
        var w = Writer.init(testing.allocator, std.testing.io);
        try w.start();
        defer w.deinit();
        w.setPaused(true);
        const drop_path = try std.fmt.allocPrint(testing.allocator, "{s}/drop.bin", .{root});
        const drop_cmp = try testing.allocator.dupe(u8, drop_path);
        defer testing.allocator.free(drop_cmp);
        const keep_path = try std.fmt.allocPrint(testing.allocator, "{s}/keep.bin", .{root});
        w.submit(drop_path, try testing.allocator.dupe(u8, "drop"));
        w.submit(keep_path, try testing.allocator.dupe(u8, "keep"));
        try testing.expect(!w.unlinkAsync(drop_cmp));
        try testing.expectEqual(@as(u64, 1), w.files_dropped);
        w.setPaused(false);
        w.drain();
        try testing.expectError(error.FileNotFound, tmp.dir.statFile(std.testing.io, "drop.bin", .{}));
        _ = try tmp.dir.statFile(std.testing.io, "keep.bin", .{});
    }

    // 4. When the exact path is currently in flight, unlinkAsync queues a background unlink and removes it on drain.
    {
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "inflight.bin", .data = "old" });
        const path = try std.fmt.allocPrint(testing.allocator, "{s}/inflight.bin", .{root});
        defer testing.allocator.free(path);
        var w = Writer.init(testing.allocator, std.testing.io);
        try w.start();
        defer w.deinit();
        w.setPaused(true);
        w.mutex.lockUncancelable(std.testing.io);
        w.inflight_path = path;
        w.inflight_bytes = 3;
        w.mutex.unlock(std.testing.io);
        try testing.expect(w.unlinkAsync(path));
        w.mutex.lockUncancelable(std.testing.io);
        w.inflight_path = null;
        w.inflight_bytes = 0;
        w.mutex.unlock(std.testing.io);
        w.setPaused(false);
        w.drain();
        try testing.expectError(error.FileNotFound, tmp.dir.statFile(std.testing.io, "inflight.bin", .{}));
        try testing.expectEqual(@as(u64, 0), w.writeErrorCount());
    }
}

test "kv_disk_writer: a global fence keeps a queued unlink and runs it" {
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(std.testing.io, &buf)];
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "s0004096.safetensors", .data = "old" });
    const path = try std.fmt.allocPrint(testing.allocator, "{s}/s0004096.safetensors", .{root});
    defer testing.allocator.free(path);

    var w = Writer.init(testing.allocator, std.testing.io);
    try w.start();
    defer w.deinit();
    w.setPaused(true);
    w.mutex.lockUncancelable(std.testing.io);
    w.inflight_path = path;
    w.inflight_bytes = 3;
    w.mutex.unlock(std.testing.io);
    try testing.expect(w.unlinkAsync(path));
    w.mutex.lockUncancelable(std.testing.io);
    w.inflight_path = null;
    w.inflight_bytes = 0;
    w.mutex.unlock(std.testing.io);

    w.fence(null);
    w.setPaused(false);
    w.drain();
    try testing.expectError(error.FileNotFound, tmp.dir.statFile(std.testing.io, "s0004096.safetensors", .{}));
}
