//! MFlashKV direct-NVMe multi-queue asynchronous block I/O engine (`IoLink` / `IoBatch`).
//!
//! Mirrors MiniMax's MFlashKV two-stage `submit_batches` -> `finish_batches` 4 KiB block I/O
//! architecture natively for macOS Apple Silicon (`F_NOCACHE` + `F_RDAHEAD=0` bypassing the
//! Unified Buffer Cache so KV traffic never steals unified GPU RAM) and POSIX/Linux (`pread`/`pwrite`).
//!
//! Key contracts:
//!   - `BLOCK_BYTES = 4096`: one 4 KiB NVMe page per block request (exact parity with `mflashkv::kBlockBytes`).
//!   - `IoStatus` is 64-byte aligned and sized (`align(64)`) to prevent cross-worker false sharing.
//!   - Each `IoLink` owns a dedicated worker thread and open `F_NOCACHE` file descriptor so concurrent
//!     batches execute lock-free across independent NVMe I/O queues.
//!   - Two-stage execution: `submitBatches` dispatches work immediately and returns so GPU compute
//!     overlaps NVMe reads; `finishBatches` awaits completion before attention consumes the buffers.
//!   - `readFilesParallel` / `writeFileDirect` accelerate `DiskTier` chunk persistence and restore
//!     using the same direct `F_NOCACHE` multi-queue discipline with zero page-cache bloat.

const std = @import("std");
const crt = @import("../util/crt.zig");
const env = @import("../../env.zig");

pub const BLOCK_BYTES: u32 = 4096;
pub const DEFAULT_QUEUES: usize = 16;
pub const MAX_QUEUES: usize = 32;
/// 64 KiB (16 x 4 KiB pages) software RAID-0 stripe unit across multiple NVMe drives:
/// preserves full 5.7 GB/s coalesced reads per drive while fanning small 20-60 miss waves 50/50.
pub const RAID_STRIPE_PAGES: u64 = 16;
pub const MAX_CONCURRENT_JOBS: usize = 4;

pub const Operation = enum(u32) { read, write };

pub const IoCode = enum(u32) {
    pending = 0,
    success = 1,
    nvme_error = 2,
    transport_error = 3,
    not_completed = 4,
};

/// Cache-line-isolated per-request completion status (64 bytes, 64-byte aligned, matching MFlashKV).
pub const IoStatus = extern struct {
    code: IoCode align(64) = .not_completed,
    errno_val: i32 = 0,
    _pad: [56]u8 = @splat(0),
};

comptime {
    if (@sizeOf(IoStatus) != 64 or @alignOf(IoStatus) != 64) {
        @compileError("IoStatus must be 64 bytes with 64-byte alignment");
    }
}

fn allocPathZ(allocator: std.mem.Allocator, path: []const u8) ![:0]u8 {
    const buf = try allocator.allocSentinel(u8, path.len, 0);
    @memcpy(buf, path);
    return buf;
}

/// One 4 KiB block (or contiguous aligned extent) transfer descriptor.
pub const IoRequest = struct {
    /// Zero-based 4 KiB block index within the link's backing file.
    block_id: u64,
    /// Caller-owned target/source memory (page-aligned recommended for direct NVMe DMA).
    address: [*]u8,
    /// Optional sub-extent byte length; defaults to one 4 KiB page (`BLOCK_BYTES`).
    len: u32 = BLOCK_BYTES,
};

/// One link's submitted wave: `results.len` must be >= `requests.len`.
pub const IoBatch = struct {
    link: *IoLink,
    requests: []const IoRequest,
    results: []IoStatus,
};

pub const LinkStats = struct {
    blocks_read: u64 = 0,
    blocks_written: u64 = 0,
    bytes_read: u64 = 0,
    bytes_written: u64 = 0,
    batches_completed: u64 = 0,
    errors: u64 = 0,
    total_io_ns: u64 = 0,
};

/// Lock-free work-stealing I/O job shared across an `IoPool`'s worker threads.
/// Supports multiple concurrent async jobs (e.g. speculative prefetch + background write)
/// with zero per-wave heap allocations and O(1) non-blocking completion probes (`isDone`).
pub const IoJob = struct {
    op: Operation = .read,
    requests: []const IoRequest = &.{},
    results: []IoStatus = &.{},
    /// Optional compute callback for zero-spawn parallel work (e.g. multi-thread slab unpack).
    exec_fn: ?*const fn (ctx: *anyopaque, idx: usize) void = null,
    exec_ctx: ?*anyopaque = null,
    /// Optional per-extent post-completion callback run inside the worker right after a successful I/O.
    post_fn: ?*const fn (ctx: *anyopaque, idx: usize) void = null,
    post_ctx: ?*anyopaque = null,
    task_count: usize = 0,
    next_idx: std.atomic.Value(usize) = .init(0),
    completed: std.atomic.Value(usize) = .init(0),
    active_workers: std.atomic.Value(usize) = .init(0),
    done: std.atomic.Value(bool) = .init(true),
    bytes_done: std.atomic.Value(u64) = .init(0),
    blocks_done: std.atomic.Value(u64) = .init(0),
    errors: std.atomic.Value(u64) = .init(0),
    submit_ns: u64 = 0,
    finish_ns: std.atomic.Value(u64) = .init(0),
    pool: ?*IoPool = null,
    slot: usize = MAX_CONCURRENT_JOBS,

    pub fn isDone(self: *const IoJob) bool {
        return self.done.load(.acquire);
    }

    pub fn elapsedNs(self: *const IoJob) u64 {
        const end_ns = self.finish_ns.load(.acquire);
        if (end_ns == 0) return crt.monotonicNs() -| self.submit_ns;
        return end_ns -| self.submit_ns;
    }
};

/// Dedicated NVMe I/O queue pair backed by one direct (`F_NOCACHE`) fd and one worker thread.
pub const IoLink = struct {
    io: std.Io,
    fd: c_int,
    owns_fd: bool,
    mutex: std.Io.Mutex = .init,
    work_cond: std.Io.Condition = .init,
    done_cond: std.Io.Condition = .init,
    thread: ?std.Thread = null,
    running: bool = false,
    busy: bool = false,
    active_op: Operation = .read,
    active_requests: []const IoRequest = &.{},
    active_results: []IoStatus = &.{},
    stats: LinkStats = .{},

    /// Open a direct (`F_NOCACHE`) backing file and spawn the queue worker thread.
    pub fn initPath(allocator: std.mem.Allocator, io: std.Io, path: []const u8, create: bool) !*IoLink {
        const path_z = try allocPathZ(allocator, path);
        defer allocator.free(path_z);
        const fd = crt.openReadWrite(path_z.ptr, create);
        if (fd < 0) return error.OpenFailed;
        crt.setNoCache(fd, true);
        errdefer crt.close(fd);
        return initFd(allocator, io, fd, true);
    }

    pub fn initFd(allocator: std.mem.Allocator, io: std.Io, fd: c_int, owns_fd: bool) !*IoLink {
        const self = try allocator.create(IoLink);
        errdefer allocator.destroy(self);
        self.* = .{
            .io = io,
            .fd = fd,
            .owns_fd = owns_fd,
            .running = true,
        };
        // Lazy thread spawn on first `submit`: `IoPool.submitJob` uses the shared work-stealing
        // workers directly without keeping duplicate idle per-link threads alive.
        return self;
    }

    pub fn deinit(self: *IoLink, allocator: std.mem.Allocator) void {
        self.mutex.lockUncancelable(self.io);
        while (self.busy) self.done_cond.waitUncancelable(self.io, &self.mutex);
        self.running = false;
        self.work_cond.broadcast(self.io);
        self.mutex.unlock(self.io);
        if (self.thread) |t| t.join();
        self.thread = null;
        if (self.owns_fd and self.fd >= 0) crt.close(self.fd);
        self.fd = -1;
        allocator.destroy(self);
    }

    /// Stage 1: publish batch to the worker thread and return immediately.
    pub fn submit(self: *IoLink, requests: []const IoRequest, results: []IoStatus, op: Operation) !void {
        if (results.len < requests.len) return error.ResultBufferTooSmall;
        if (requests.len == 0) return;
        for (results[0..requests.len]) |*st| st.* = .{ .code = .pending, .errno_val = 0 };

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.busy) self.done_cond.waitUncancelable(self.io, &self.mutex);
        if (!self.running) return error.LinkClosed;
        if (self.thread == null) {
            self.thread = try std.Thread.spawn(.{}, workerLoop, .{self});
        }
        self.active_op = op;
        self.active_requests = requests;
        self.active_results = results;
        self.busy = true;
        self.work_cond.signal(self.io);
    }

    /// Stage 2: wait for the submitted batch on this link to complete.
    pub fn finish(self: *IoLink) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.busy) self.done_cond.waitUncancelable(self.io, &self.mutex);
    }

    pub fn snapshotStats(self: *IoLink) LinkStats {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.stats;
    }

    fn workerLoop(self: *IoLink) void {
        while (true) {
            self.mutex.lockUncancelable(self.io);
            while (self.running and !self.busy) self.work_cond.waitUncancelable(self.io, &self.mutex);
            if (!self.running and !self.busy) {
                self.mutex.unlock(self.io);
                return;
            }
            const op = self.active_op;
            const reqs = self.active_requests;
            const res = self.active_results;
            self.mutex.unlock(self.io);

            const t0 = crt.monotonicNs();
            var bytes_done: u64 = 0;
            var blocks_done: u64 = 0;
            var errs: u64 = 0;

            for (reqs, 0..) |req, i| {
                const off: i64 = @intCast(req.block_id * BLOCK_BYTES);
                const ok = switch (op) {
                    .read => preadExact(self.fd, req.address, req.len, off),
                    .write => pwriteExact(self.fd, req.address, req.len, off),
                };
                if (ok) {
                    res[i] = .{ .code = .success, .errno_val = 0 };
                    bytes_done += req.len;
                    blocks_done += (req.len + BLOCK_BYTES - 1) / BLOCK_BYTES;
                } else {
                    res[i] = .{ .code = .nvme_error, .errno_val = -1 };
                    errs += 1;
                }
            }
            const dt = crt.monotonicNs() -| t0;

            self.mutex.lockUncancelable(self.io);
            switch (op) {
                .read => {
                    self.stats.blocks_read += blocks_done;
                    self.stats.bytes_read += bytes_done;
                },
                .write => {
                    self.stats.blocks_written += blocks_done;
                    self.stats.bytes_written += bytes_done;
                },
            }
            self.stats.errors += errs;
            self.stats.batches_completed += 1;
            self.stats.total_io_ns += dt;
            self.busy = false;
            self.active_requests = &.{};
            self.active_results = &.{};
            self.done_cond.broadcast(self.io);
            self.mutex.unlock(self.io);
        }
    }
};

/// Two-stage async batch API mirroring `mflashkv::submit_batches` / `mflashkv::finish_batches`.
pub fn submitBatches(batches: []const IoBatch, op: Operation) !void {
    for (batches) |b| {
        if (b.requests.len == 0) continue;
        try b.link.submit(b.requests, b.results, op);
    }
}

pub fn finishBatches(batches: []const IoBatch) void {
    for (batches) |b| {
        if (b.requests.len == 0) continue;
        b.link.finish();
    }
}

/// Striped pool of `N` independent `IoLink` queue pairs backed by one direct-NVMe file (or shard set).
/// Blocks stripe round-robin (`block_id % links.len`) so scattered sparse-attention reads fan out across
/// all NVMe queues concurrently without per-I/O lock contention.
pub const IoPool = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    links: []*IoLink,
    shared_fd: c_int,
    /// Per-drive primary `F_NOCACHE` file descriptors (`len == n_drives`, `drive_fds[0] == shared_fd`).
    drive_fds: []c_int = &.{},
    n_drives: usize = 1,
    /// Independent per-worker per-drive `F_NOCACHE` fds (`worker_id * n_drives + drive_idx`).
    worker_fds: []c_int = &.{},
    job_mutex: std.Io.Mutex = .init,
    job_work_cond: std.Io.Condition = .init,
    job_done_cond: std.Io.Condition = .init,
    job_running: bool = true,
    active_jobs: [MAX_CONCURRENT_JOBS]?*IoJob = @splat(null),
    active_job_count: std.atomic.Value(usize) = .init(0),
    active_spinners: std.atomic.Value(usize) = .init(0),
    pool_threads: []std.Thread = &.{},
    pool_stats: LinkStats = .{},

    pub fn initSingleFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, queue_count: usize) !IoPool {
        return initMultiFile(allocator, io, &.{path}, queue_count);
    }

    /// Initialize a multi-drive software RAID-0 `IoPool` striping `RAID_STRIPE_PAGES` (256 KiB)
    /// extents round-robin across `paths` (e.g. internal Apple Silicon NVMe + external TB5 NVMe).
    /// Each worker thread holds an independent `F_NOCACHE` fd to every drive so all drives saturate
    /// concurrently with zero lock contention.
    pub fn initMultiFile(allocator: std.mem.Allocator, io: std.Io, paths: []const []const u8, queue_count: usize) !IoPool {
        if (paths.len == 0) return error.InvalidConfig;
        const n_drives = paths.len;
        const n = std.math.clamp(queue_count * n_drives, 1, MAX_QUEUES);

        const drive_fds = try allocator.alloc(c_int, n_drives);
        var opened_drives: usize = 0;
        errdefer {
            for (drive_fds[0..opened_drives]) |dfd| {
                if (dfd >= 0) crt.close(dfd);
            }
            allocator.free(drive_fds);
        }
        for (paths, 0..) |p, di| {
            const path_z = try allocPathZ(allocator, p);
            defer allocator.free(path_z);
            const dfd = crt.openReadWrite(path_z.ptr, true);
            if (dfd < 0) return error.OpenFailed;
            crt.setNoCache(dfd, true);
            drive_fds[di] = dfd;
            opened_drives = di + 1;
        }
        const fd = drive_fds[0];

        const links = try allocator.alloc(*IoLink, n);
        var built: usize = 0;
        errdefer {
            for (links[0..built]) |l| l.deinit(allocator);
            allocator.free(links);
        }
        for (0..n) |i| {
            links[i] = try IoLink.initFd(allocator, io, drive_fds[i % n_drives], false);
            built = i + 1;
        }

        const total_wfds = n * n_drives;
        const worker_fds = try allocator.alloc(c_int, total_wfds);
        var opened_fds: usize = 0;
        errdefer {
            for (worker_fds[0..opened_fds], 0..) |wfd, idx| {
                const base_fd = drive_fds[idx % n_drives];
                if (wfd >= 0 and wfd != base_fd) crt.close(wfd);
            }
            allocator.free(worker_fds);
        }
        for (0..n) |wi| {
            for (paths, 0..) |p, di| {
                const path_z = try allocPathZ(allocator, p);
                defer allocator.free(path_z);
                const wfd = crt.openReadWrite(path_z.ptr, false);
                if (wfd >= 0) {
                    crt.setNoCache(wfd, true);
                    worker_fds[wi * n_drives + di] = wfd;
                } else {
                    worker_fds[wi * n_drives + di] = drive_fds[di];
                }
                opened_fds = wi * n_drives + di + 1;
            }
        }

        return .{
            .allocator = allocator,
            .io = io,
            .links = links,
            .shared_fd = fd,
            .drive_fds = drive_fds,
            .n_drives = n_drives,
            .worker_fds = worker_fds,
        };
    }

    /// Lazily spawn the shared work-stealing worker threads on first `submitJob`/`readSync`
    /// (kept lazy so `IoPool` returned by value has a stable address before threads capture `self`).
    fn ensurePoolWorkers(self: *IoPool) !void {
        if (self.pool_threads.len > 0) return;
        const n = self.links.len;
        const threads = try self.allocator.alloc(std.Thread, n);
        var spawned: usize = 0;
        errdefer {
            self.job_mutex.lockUncancelable(self.io);
            self.job_running = false;
            self.job_work_cond.broadcast(self.io);
            self.job_mutex.unlock(self.io);
            for (threads[0..spawned]) |t| t.join();
            self.allocator.free(threads);
        }
        for (0..n) |i| {
            threads[i] = try std.Thread.spawn(.{}, poolWorkerLoop, .{ self, i });
            spawned = i + 1;
        }
        self.pool_threads = threads;
    }

    pub fn deinit(self: *IoPool) void {
        if (self.pool_threads.len > 0) {
            self.job_mutex.lockUncancelable(self.io);
            while (self.active_job_count.load(.acquire) > 0) {
                self.job_done_cond.waitUncancelable(self.io, &self.job_mutex);
            }
            self.job_running = false;
            self.job_work_cond.broadcast(self.io);
            self.job_mutex.unlock(self.io);
            for (self.pool_threads) |t| t.join();
            self.allocator.free(self.pool_threads);
            self.pool_threads = &.{};
        }
        for (self.links) |l| l.deinit(self.allocator);
        self.allocator.free(self.links);
        if (self.worker_fds.len > 0) {
            for (self.worker_fds, 0..) |wfd, idx| {
                const base_fd = if (self.drive_fds.len > 0) self.drive_fds[idx % self.n_drives] else self.shared_fd;
                if (wfd >= 0 and wfd != base_fd) crt.close(wfd);
            }
            self.allocator.free(self.worker_fds);
            self.worker_fds = &.{};
        }
        if (self.drive_fds.len > 0) {
            for (self.drive_fds) |dfd| {
                if (dfd >= 0) crt.close(dfd);
            }
            self.allocator.free(self.drive_fds);
            self.drive_fds = &.{};
        } else if (self.shared_fd >= 0) {
            crt.close(self.shared_fd);
        }
        self.shared_fd = -1;
    }
    pub fn sync(self: *IoPool) void {
        if (self.drive_fds.len > 0) {
            for (self.drive_fds) |dfd| {
                if (dfd >= 0) _ = crt.fsync(dfd);
            }
        } else if (self.shared_fd >= 0) {
            _ = crt.fsync(self.shared_fd);
        }
    }

    /// Aggregate stats across every queue in the pool.
    pub fn totalStats(self: *const IoPool) LinkStats {
        var out: LinkStats = .{};
        for (self.links) |l| {
            const s = l.snapshotStats();
            out.blocks_read += s.blocks_read;
            out.blocks_written += s.blocks_written;
            out.bytes_read += s.bytes_read;
            out.bytes_written += s.bytes_written;
            out.batches_completed += s.batches_completed;
            out.errors += s.errors;
            out.total_io_ns += s.total_io_ns;
        }
        const ps = self.pool_stats;
        out.blocks_read += ps.blocks_read;
        out.blocks_written += ps.blocks_written;
        out.bytes_read += ps.bytes_read;
        out.bytes_written += ps.bytes_written;
        out.batches_completed += ps.batches_completed;
        out.errors += ps.errors;
        out.total_io_ns += ps.total_io_ns;
        return out;
    }

    /// Stripe a flat list of `IoRequest`s across all `IoLink` queues and execute stage-1 submit.
    /// Caller holds the returned `StripedWave` alive until `finishWave` completes.
    pub const StripedWave = struct {
        pool: *IoPool,
        per_link_reqs: [][]IoRequest,
        per_link_res: [][]IoStatus,
        per_link_orig: [][]usize,
        batches: []IoBatch,

        pub fn finish(self: *StripedWave, out_results: []IoStatus) void {
            finishBatches(self.batches);
            for (self.batches, 0..) |b, qi| {
                for (b.results, self.per_link_orig[qi]) |st, orig_idx| {
                    out_results[orig_idx] = st;
                }
            }
            self.deinit();
        }

        pub fn deinit(self: *StripedWave) void {
            const a = self.pool.allocator;
            for (self.per_link_reqs) |s| a.free(s);
            for (self.per_link_res) |s| a.free(s);
            for (self.per_link_orig) |s| a.free(s);
            a.free(self.per_link_reqs);
            a.free(self.per_link_res);
            a.free(self.per_link_orig);
            a.free(self.batches);
        }
    };

    pub fn submitStriped(self: *IoPool, requests: []const IoRequest, op: Operation) !StripedWave {
        const qn = self.links.len;
        const a = self.allocator;
        const counts = try a.alloc(usize, qn);
        defer a.free(counts);
        @memset(counts, 0);
        for (requests) |r| {
            const stripe_unit: u64 = @max(@as(u64, 1), @as(u64, r.len) / BLOCK_BYTES);
            counts[@intCast((r.block_id / stripe_unit) % qn)] += 1;
        }

        const per_reqs = try a.alloc([]IoRequest, qn);
        const per_res = try a.alloc([]IoStatus, qn);
        const per_orig = try a.alloc([]usize, qn);
        const batches = try a.alloc(IoBatch, qn);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| {
                a.free(per_reqs[i]);
                a.free(per_res[i]);
                a.free(per_orig[i]);
            }
            a.free(per_reqs);
            a.free(per_res);
            a.free(per_orig);
            a.free(batches);
        }
        for (0..qn) |i| {
            per_reqs[i] = try a.alloc(IoRequest, counts[i]);
            per_res[i] = try a.alloc(IoStatus, counts[i]);
            per_orig[i] = try a.alloc(usize, counts[i]);
            built = i + 1;
        }
        @memset(counts, 0);
        for (requests, 0..) |r, idx| {
            const stripe_unit: u64 = @max(@as(u64, 1), @as(u64, r.len) / BLOCK_BYTES);
            const qi: usize = @intCast((r.block_id / stripe_unit) % qn);
            const pos = counts[qi];
            per_reqs[qi][pos] = r;
            per_orig[qi][pos] = idx;
            counts[qi] = pos + 1;
        }
        for (0..qn) |i| {
            batches[i] = .{
                .link = self.links[i],
                .requests = per_reqs[i],
                .results = per_res[i],
            };
        }
        try submitBatches(batches, op);
        return .{
            .pool = self,
            .per_link_reqs = per_reqs,
            .per_link_res = per_res,
            .per_link_orig = per_orig,
            .batches = batches,
        };
    }

    fn completeJobLocked(self: *IoPool, job: *IoJob) void {
        if (job.done.load(.acquire)) return;
        if (job.completed.load(.acquire) < job.task_count) return;
        if (job.active_workers.load(.acquire) != 0) return;
        const end_ns = crt.monotonicNs();
        job.finish_ns.store(end_ns, .release);
        if (job.exec_fn == null) {
            const dt = end_ns -| job.submit_ns;
            const bytes = job.bytes_done.load(.monotonic);
            const blocks = job.blocks_done.load(.monotonic);
            const errs = job.errors.load(.monotonic);
            switch (job.op) {
                .read => {
                    self.pool_stats.blocks_read += blocks;
                    self.pool_stats.bytes_read += bytes;
                },
                .write => {
                    self.pool_stats.blocks_written += blocks;
                    self.pool_stats.bytes_written += bytes;
                },
            }
            self.pool_stats.errors += errs;
            self.pool_stats.batches_completed += 1;
            self.pool_stats.total_io_ns += dt;
        }
        if (job.slot < MAX_CONCURRENT_JOBS and self.active_jobs[job.slot] == job) {
            self.active_jobs[job.slot] = null;
            _ = self.active_job_count.fetchSub(1, .acq_rel);
        }
        job.done.store(true, .release);
        self.job_done_cond.broadcast(self.io);
    }

    fn fdForDrive(self: *const IoPool, worker_id: ?usize, drive_idx: usize) c_int {
        if (worker_id) |wid| {
            const slot = wid * self.n_drives + drive_idx;
            if (slot < self.worker_fds.len) return self.worker_fds[slot];
        }
        if (drive_idx < self.drive_fds.len) return self.drive_fds[drive_idx];
        return self.shared_fd;
    }

    fn doIoRequest(self: *const IoPool, req: IoRequest, op: Operation, worker_id: ?usize) bool {
        if (self.n_drives <= 1) {
            const fd = self.fdForDrive(worker_id, 0);
            const off: i64 = @intCast(req.block_id * BLOCK_BYTES);
            return switch (op) {
                .read => preadExact(fd, req.address, req.len, off),
                .write => pwriteExact(fd, req.address, req.len, off),
            };
        }
        // Software RAID-0 across `n_drives` with `RAID_STRIPE_PAGES` (256 KiB) stripe unit.
        // Coalesced extents respect stripe boundaries (1 syscall); unaligned requests split safely.
        var rem_bytes: usize = req.len;
        var cur_lba: u64 = req.block_id;
        var cur_ptr: [*]u8 = req.address;
        while (rem_bytes > 0) {
            const stripe_idx = cur_lba / RAID_STRIPE_PAGES;
            const in_stripe = cur_lba % RAID_STRIPE_PAGES;
            const drive_idx: usize = @intCast(stripe_idx % self.n_drives);
            const local_lba = (stripe_idx / self.n_drives) * RAID_STRIPE_PAGES + in_stripe;
            const max_pages = RAID_STRIPE_PAGES - in_stripe;
            const chunk_bytes = @min(rem_bytes, @as(usize, @intCast(max_pages * BLOCK_BYTES)));
            const fd = self.fdForDrive(worker_id, drive_idx);
            const off: i64 = @intCast(local_lba * BLOCK_BYTES);
            const step_ok = switch (op) {
                .read => preadExact(fd, cur_ptr, chunk_bytes, off),
                .write => pwriteExact(fd, cur_ptr, chunk_bytes, off),
            };
            if (!step_ok) return false;
            rem_bytes -= chunk_bytes;
            cur_ptr += chunk_bytes;
            cur_lba += (chunk_bytes + BLOCK_BYTES - 1) / BLOCK_BYTES;
        }
        return true;
    }

    fn executeOne(self: *IoPool, job: *IoJob, idx: usize, worker_id: ?usize) void {
        if (job.exec_fn) |func| {
            func(job.exec_ctx.?, idx);
        } else {
            const req = job.requests[idx];
            const ok = self.doIoRequest(req, job.op, worker_id);
            if (ok) {
                job.results[idx] = .{ .code = .success, .errno_val = 0 };
                _ = job.bytes_done.fetchAdd(req.len, .monotonic);
                _ = job.blocks_done.fetchAdd((req.len + BLOCK_BYTES - 1) / BLOCK_BYTES, .monotonic);
                if (job.post_fn) |pfn| {
                    pfn(job.post_ctx.?, idx);
                }
            } else {
                const err_code = std.c._errno().*;
                job.results[idx] = .{ .code = .nvme_error, .errno_val = err_code };
                _ = job.errors.fetchAdd(1, .monotonic);
            }
        }
        const prev = job.completed.fetchAdd(1, .acq_rel);
        if (prev + 1 == job.task_count) {
            self.job_mutex.lockUncancelable(self.io);
            self.completeJobLocked(job);
            self.job_mutex.unlock(self.io);
        }
    }

    fn stealFromJob(self: *IoPool, job: *IoJob, worker_id: ?usize) bool {
        const idx = job.next_idx.fetchAdd(1, .monotonic);
        if (idx >= job.task_count) return false;
        self.executeOne(job, idx, worker_id);
        return true;
    }

    fn poolWorkerLoop(self: *IoPool, worker_id: usize) void {
        // Keep a small spinner pool warm without starving MLX's main thread or Metal command encoder.
        const SPIN_BUDGET_NS: u64 = 30_000;
        const MAX_SPINNERS: usize = 4;
        while (true) {
            var picked_job: ?*IoJob = null;
            var picked_idx: usize = 0;

            if (self.active_job_count.load(.acquire) == 0) {
                if (self.active_spinners.fetchAdd(1, .acq_rel) < MAX_SPINNERS) {
                    const spin_start = crt.monotonicNs();
                    var spins: u32 = 0;
                    while (self.active_job_count.load(.acquire) == 0 and self.job_running) {
                        std.atomic.spinLoopHint();
                        spins += 1;
                        if ((spins & 63) == 0) {
                            if (crt.monotonicNs() -| spin_start >= SPIN_BUDGET_NS) break;
                        }
                    }
                }
                _ = self.active_spinners.fetchSub(1, .acq_rel);
            }
            self.job_mutex.lockUncancelable(self.io);
            while (true) {
                for (self.active_jobs) |maybe_j| {
                    if (maybe_j) |j| {
                        const idx = j.next_idx.fetchAdd(1, .monotonic);
                        if (idx < j.task_count) {
                            _ = j.active_workers.fetchAdd(1, .acq_rel);
                            picked_job = j;
                            picked_idx = idx;
                            break;
                        }
                    }
                }
                if (picked_job != null) break;
                if (!self.job_running) {
                    self.job_mutex.unlock(self.io);
                    return;
                }
                self.job_work_cond.waitUncancelable(self.io, &self.job_mutex);
            }
            self.job_mutex.unlock(self.io);

            if (picked_job) |j| {
                self.executeOne(j, picked_idx, worker_id);
                while (self.stealFromJob(j, worker_id)) {}
                const prev_w = j.active_workers.fetchSub(1, .acq_rel);
                if (prev_w == 1 and j.completed.load(.acquire) == j.task_count) {
                    self.job_mutex.lockUncancelable(self.io);
                    self.completeJobLocked(j);
                    self.job_mutex.unlock(self.io);
                }
            }
        }
    }

    fn publishJob(self: *IoPool, job: *IoJob) void {
        self.job_mutex.lockUncancelable(self.io);
        defer self.job_mutex.unlock(self.io);
        var free_slot: ?usize = null;
        while (free_slot == null) {
            for (self.active_jobs, 0..) |j, si| {
                if (j == null) {
                    free_slot = si;
                    break;
                }
            }
            if (free_slot == null) self.job_done_cond.waitUncancelable(self.io, &self.job_mutex);
        }
        const slot = free_slot.?;
        job.slot = slot;
        self.active_jobs[slot] = job;
        _ = self.active_job_count.fetchAdd(1, .acq_rel);
        if (job.task_count < self.pool_threads.len) {
            for (0..job.task_count) |_| self.job_work_cond.signal(self.io);
        } else {
            self.job_work_cond.broadcast(self.io);
        }
    }

    /// Zero-allocation async submission into the shared lock-free work-stealing pool.
    /// Caller MUST keep `job`, `requests`, and `results` pinned in memory until `finishJob(job)` returns.
    pub fn submitJob(self: *IoPool, job: *IoJob, requests: []const IoRequest, results: []IoStatus, op: Operation) !void {
        return self.submitJobWithPost(job, requests, results, op, null, null);
    }

    /// Async submission with an optional per-extent post-I/O callback invoked on the completing
    /// worker thread (enables fused L1-hot `pread + unpack` with zero main-thread copy).
    pub fn submitJobWithPost(
        self: *IoPool,
        job: *IoJob,
        requests: []const IoRequest,
        results: []IoStatus,
        op: Operation,
        post_fn: ?*const fn (ctx: *anyopaque, idx: usize) void,
        post_ctx: ?*anyopaque,
    ) !void {
        if (results.len < requests.len) return error.ResultBufferTooSmall;
        if (requests.len == 0) {
            job.* = .{ .op = op, .requests = requests, .results = results };
            job.done.store(true, .release);
            return;
        }
        try self.ensurePoolWorkers();
        for (results[0..requests.len]) |*st| st.* = .{ .code = .pending, .errno_val = 0 };
        job.* = .{
            .op = op,
            .requests = requests,
            .results = results,
            .post_fn = post_fn,
            .post_ctx = post_ctx,
            .task_count = requests.len,
            .next_idx = .init(0),
            .completed = .init(0),
            .active_workers = .init(0),
            .done = .init(false),
            .bytes_done = .init(0),
            .blocks_done = .init(0),
            .errors = .init(0),
            .submit_ns = crt.monotonicNs(),
            .finish_ns = .init(0),
            .pool = self,
            .slot = MAX_CONCURRENT_JOBS,
        };
        self.publishJob(job);
    }

    /// Execute `task_count` independent compute chunks across the warm `IoPool` worker threads
    /// (with calling-thread work-stealing and zero thread spawns).
    pub fn parallelRun(self: *IoPool, task_count: usize, ctx: *anyopaque, func: *const fn (*anyopaque, usize) void) void {
        if (task_count == 0) return;
        if (task_count == 1 or self.links.len <= 1) {
            for (0..task_count) |i| func(ctx, i);
            return;
        }
        self.ensurePoolWorkers() catch {
            for (0..task_count) |i| func(ctx, i);
            return;
        };
        var job: IoJob = .{
            .exec_fn = func,
            .exec_ctx = ctx,
            .task_count = task_count,
            .next_idx = .init(0),
            .completed = .init(0),
            .active_workers = .init(0),
            .done = .init(false),
            .pool = self,
            .slot = MAX_CONCURRENT_JOBS,
        };
        self.publishJob(&job);
        self.finishJob(&job);
    }

    /// Await completion of an async `IoJob`, helping steal any unstarted items on the calling thread.
    pub fn finishJob(self: *IoPool, job: *IoJob) void {
        if (job.done.load(.acquire)) return;
        // Help drain remaining requests immediately so small/late waves incur zero thread-wakeup stall.
        while (!job.done.load(.acquire)) {
            if (!self.stealFromJob(job, null)) break;
        }
        if (job.done.load(.acquire)) return;
        self.job_mutex.lockUncancelable(self.io);
        defer self.job_mutex.unlock(self.io);
        while (!job.done.load(.acquire)) {
            self.job_done_cond.waitUncancelable(self.io, &self.job_mutex);
        }
    }

    /// Synchronous direct-NVMe read using the zero-alloc dynamic work-stealing pool
    /// (inline zero-wakeup fast path for single-extent reads).
    pub fn readSync(self: *IoPool, requests: []const IoRequest, out_results: []IoStatus) !void {
        if (requests.len == 0) return;
        if (out_results.len < requests.len) return error.ResultBufferTooSmall;
        if (requests.len == 1) {
            const req = requests[0];
            const t0 = crt.monotonicNs();
            if (self.doIoRequest(req, .read, null)) {
                out_results[0] = .{ .code = .success, .errno_val = 0 };
                const dt = crt.monotonicNs() -| t0;
                self.job_mutex.lockUncancelable(self.io);
                self.pool_stats.blocks_read += (req.len + BLOCK_BYTES - 1) / BLOCK_BYTES;
                self.pool_stats.bytes_read += req.len;
                self.pool_stats.batches_completed += 1;
                self.pool_stats.total_io_ns += dt;
                self.job_mutex.unlock(self.io);
            } else {
                out_results[0] = .{ .code = .nvme_error, .errno_val = -1 };
                self.job_mutex.lockUncancelable(self.io);
                self.pool_stats.errors += 1;
                self.pool_stats.batches_completed += 1;
                self.job_mutex.unlock(self.io);
            }
            return;
        }
        var job: IoJob = .{};
        try self.submitJob(&job, requests, out_results, .read);
        self.finishJob(&job);
    }
};

/// Configured parallel queue count from `MLX_SERVE_MFLASH_QUEUES` (clamped 1..32, default 8).
pub fn configuredQueues() usize {
    const raw = env.span(.MLX_SERVE_MFLASH_QUEUES) orelse return DEFAULT_QUEUES;
    const parsed = std.fmt.parseInt(usize, raw, 10) catch return DEFAULT_QUEUES;
    return std.math.clamp(parsed, 1, MAX_QUEUES);
}

/// Kill switch `MLX_SERVE_MFLASH_IO=0` falls back to legacy single-stream safetensors restore.
pub fn enabled() bool {
    const raw = env.span(.MLX_SERVE_MFLASH_IO) orelse return true;
    return !std.mem.eql(u8, raw, "0");
}

/// Read an entire file directly via `F_NOCACHE` (zero Unified Buffer Cache pollution on macOS).
pub fn readFileDirect(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const path_z = try allocPathZ(allocator, path);
    defer allocator.free(path_z);
    const fd = crt.openRead(path_z.ptr);
    if (fd < 0) return error.OpenFailed;
    defer crt.close(fd);
    crt.setNoCache(fd, false);
    const sz = crt.seekEnd(fd);
    if (sz < 0) return error.SeekFailed;
    const len: usize = @intCast(sz);
    const buf = try allocator.alloc(u8, len);
    errdefer allocator.free(buf);
    if (len == 0) return buf;
    if (!preadExact(fd, buf.ptr, len, 0)) return error.ReadFailed;
    return buf;
}

/// Read `paths.len` files in parallel across up to `max_workers` threads using direct `F_NOCACHE` I/O.
/// Each output slot `out_bufs[i]` receives an owned buffer allocated from `blob_allocator`.
/// On partial failure, frees every buffer allocated before returning the error.
pub fn readFilesParallel(
    allocator: std.mem.Allocator,
    blob_allocator: std.mem.Allocator,
    paths: []const []const u8,
    out_bufs: [][]u8,
    max_workers: usize,
) !void {
    std.debug.assert(paths.len == out_bufs.len);
    if (paths.len == 0) return;
    for (out_bufs) |*b| b.* = &.{};

    const n_workers = @min(paths.len, std.math.clamp(max_workers, 1, MAX_QUEUES));
    if (n_workers <= 1) {
        errdefer for (out_bufs) |b| if (b.len > 0) blob_allocator.free(b);
        for (paths, 0..) |p, i| {
            out_bufs[i] = try readFileDirect(blob_allocator, p);
        }
        return;
    }

    const Ctx = struct {
        blob_allocator: std.mem.Allocator,
        paths: []const []const u8,
        out_bufs: [][]u8,
        next_idx: std.atomic.Value(usize),
        failed: std.atomic.Value(bool),

        fn run(ctx: *@This()) void {
            while (!ctx.failed.load(.acquire)) {
                const idx = ctx.next_idx.fetchAdd(1, .acq_rel);
                if (idx >= ctx.paths.len) return;
                const data = readFileDirect(ctx.blob_allocator, ctx.paths[idx]) catch {
                    ctx.failed.store(true, .release);
                    return;
                };
                ctx.out_bufs[idx] = data;
            }
        }
    };

    var ctx: Ctx = .{
        .blob_allocator = blob_allocator,
        .paths = paths,
        .out_bufs = out_bufs,
        .next_idx = std.atomic.Value(usize).init(0),
        .failed = std.atomic.Value(bool).init(false),
    };

    var threads: [MAX_QUEUES]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..n_workers) |w| {
        threads[w] = std.Thread.spawn(.{}, Ctx.run, .{&ctx}) catch {
            // Drain remaining items inline if thread spawn fails.
            ctx.run();
            break;
        };
        spawned += 1;
    }
    for (threads[0..spawned]) |t| t.join();

    if (ctx.failed.load(.acquire)) {
        for (out_bufs) |*b| {
            if (b.len > 0) blob_allocator.free(b.*);
            b.* = &.{};
        }
        return error.ReadFailed;
    }
    _ = allocator;
}

fn preadExact(fd: c_int, ptr: [*]u8, len: usize, offset: i64) bool {
    var done: usize = 0;
    while (done < len) {
        const n = crt.pread(fd, ptr + done, len - done, offset + @as(i64, @intCast(done)));
        if (n <= 0) return false;
        done += @intCast(n);
    }
    return true;
}

fn pwriteExact(fd: c_int, ptr: [*]const u8, len: usize, offset: i64) bool {
    var done: usize = 0;
    while (done < len) {
        const n = crt.pwrite(fd, ptr + done, len - done, offset + @as(i64, @intCast(done)));
        if (n <= 0) return false;
        done += @intCast(n);
    }
    return true;
}

// ── Tests ──

const testing = std.testing;

test "mflash_io: two-stage submit/finish striped 4 KiB round-trip across 4 NVMe queues" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const file_path = try std.fmt.allocPrint(testing.allocator, "{s}/mflash_blocks.bin", .{path_buf[0..dir_len]});
    defer testing.allocator.free(file_path);

    var pool = try IoPool.initSingleFile(testing.allocator, testing.io, file_path, 4);
    defer pool.deinit();

    const n_blocks: usize = 32;
    const write_buf = try testing.allocator.alignedAlloc(u8, .fromByteUnits(BLOCK_BYTES), n_blocks * BLOCK_BYTES);
    defer testing.allocator.free(write_buf);
    const read_buf = try testing.allocator.alignedAlloc(u8, .fromByteUnits(BLOCK_BYTES), n_blocks * BLOCK_BYTES);
    defer testing.allocator.free(read_buf);
    @memset(read_buf, 0);

    var w_reqs: [n_blocks]IoRequest = undefined;
    var r_reqs: [n_blocks]IoRequest = undefined;
    var results: [n_blocks]IoStatus = undefined;

    for (0..n_blocks) |i| {
        const blk_slice = write_buf[i * BLOCK_BYTES ..][0..BLOCK_BYTES];
        const pattern: u8 = @truncate(0xA5 ^ (i * 17));
        @memset(blk_slice, pattern);
        std.mem.writeInt(u64, blk_slice[0..8], @as(u64, i) * 0x0102_0304_0506_0708, .little);
        // Scramble block IDs to exercise striped non-sequential offsets.
        const bid: u64 = @intCast((i * 7 + 3) % n_blocks);
        w_reqs[i] = .{ .block_id = bid, .address = blk_slice.ptr, .len = BLOCK_BYTES };
        r_reqs[i] = .{ .block_id = bid, .address = read_buf[i * BLOCK_BYTES ..].ptr, .len = BLOCK_BYTES };
    }

    // Two-stage async write
    var w_wave = try pool.submitStriped(&w_reqs, .write);
    w_wave.finish(&results);
    for (results) |st| try testing.expectEqual(IoCode.success, st.code);

    // Two-stage async read (overlaps arbitrary CPU work between submit and finish)
    var r_wave = try pool.submitStriped(&r_reqs, .read);
    var overlap_acc: u64 = 0;
    for (0..256) |k| overlap_acc +%= k * 13;
    std.mem.doNotOptimizeAway(overlap_acc);
    r_wave.finish(&results);
    for (results) |st| try testing.expectEqual(IoCode.success, st.code);

    try testing.expectEqualSlices(u8, write_buf, read_buf);
    const st = pool.totalStats();
    try testing.expectEqual(@as(u64, n_blocks), st.blocks_written);
    try testing.expectEqual(@as(u64, n_blocks), st.blocks_read);
    try testing.expectEqual(@as(u64, 0), st.errors);
}

test "mflash_io: readFilesParallel reads multiple chunk files bit-identically with F_NOCACHE" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const base = path_buf[0..dir_len];

    const n_files: usize = 6;
    var paths: [n_files][]u8 = undefined;
    var expected: [n_files][]u8 = undefined;
    var built: usize = 0;
    defer for (0..built) |i| {
        testing.allocator.free(paths[i]);
        testing.allocator.free(expected[i]);
    };

    for (0..n_files) |i| {
        paths[i] = try std.fmt.allocPrint(testing.allocator, "{s}/chunk_{d}.bin", .{ base, i });
        expected[i] = try testing.allocator.alloc(u8, 8192 + i * 137);
        for (expected[i], 0..) |*b, j| b.* = @truncate((i * 31 + j * 7) & 0xff);
        const pz = try allocPathZ(testing.allocator, paths[i]);
        defer testing.allocator.free(pz);
        const fd = crt.openWrite(pz.ptr, true);
        try testing.expect(fd >= 0);
        defer crt.close(fd);
        try testing.expect(pwriteExact(fd, expected[i].ptr, expected[i].len, 0));
        built = i + 1;
    }

    var const_paths: [n_files][]const u8 = undefined;
    for (0..n_files) |i| const_paths[i] = paths[i];
    var out_bufs: [n_files][]u8 = undefined;
    try readFilesParallel(testing.allocator, testing.allocator, &const_paths, &out_bufs, 4);
    defer for (out_bufs) |b| testing.allocator.free(b);

    for (0..n_files) |i| try testing.expectEqualSlices(u8, expected[i], out_bufs[i]);
}
