//! Low-level POSIX/GCD I/O, zero-copy page wrapping, and parallel read helpers for QSA SSD offload.

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../util/log.zig");
const statfs_mod = @import("../util/statfs.zig");

const is_darwin = builtin.os.tag.isDarwin();

/// Alignment used for `F_NOCACHE` spill writes and zero-copy host page wraps on Darwin.
pub const NOCACHE_ALIGN: usize = 16 * 1024;
/// Minimum free disk space (2 GiB) preserved on the spill volume; spills stop below this floor.
pub const MIN_FREE_DISK_BYTES: u64 = 2 * 1024 * 1024 * 1024;

const posix_io = if (builtin.os.tag != .windows) struct {
    extern "c" fn pread(fd: c_int, buf: [*]u8, n: usize, off: i64) isize;
    extern "c" fn pwrite(fd: c_int, buf: [*]const u8, n: usize, off: i64) isize;
    extern "c" fn fstatfs(fd: c_int, buf: *statfs_mod.Statfs) c_int;
    extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
} else struct {};

const ApplyFn = *const fn (?*anyopaque, usize) callconv(.c) void;

const gcd = if (is_darwin) struct {
    const Queue = ?*anyopaque;
    extern "c" fn dispatch_get_global_queue(identifier: isize, flags: usize) Queue;
    extern "c" fn dispatch_apply_f(n: usize, q: Queue, ctx: ?*anyopaque, work: ApplyFn) void;
} else struct {};

/// Frees every non-null `mlx_array` handle in `arrs`.
pub fn freeArrs(arrs: []const mlx.mlx_array) void {
    for (arrs) |arr| {
        if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
    }
}

/// Closes a POSIX spill file descriptor (no-op on Windows where spill files are unsupported).
pub fn closeFd(fd: c_int) void {
    if (comptime builtin.os.tag == .windows) return;
    if (fd >= 0) _ = std.c.close(fd);
}

/// Returns true iff `avail_bytes` covers `need_bytes` while preserving at least `floor_bytes`.
pub fn freeSpaceSufficient(avail_bytes: u64, need_bytes: u64, floor_bytes: u64) bool {
    const required = std.math.add(u64, need_bytes, floor_bytes) catch return false;
    return avail_bytes >= required;
}

fn statfsAvailBytes(st: *const statfs_mod.Statfs) ?u64 {
    const bsize: u64 = if (comptime is_darwin)
        st.f_bsize
    else if (st.f_frsize > 0)
        @intCast(st.f_frsize)
    else if (st.f_bsize > 0)
        @intCast(st.f_bsize)
    else
        return null;
    return st.f_bavail *| bsize;
}

/// Returns available non-privileged bytes on the filesystem backing `fd` via `fstatfs(2)`.
pub fn availDiskBytes(fd: c_int) ?u64 {
    if (comptime builtin.os.tag == .windows) return null;
    if (fd < 0) return null;
    var st: statfs_mod.Statfs = undefined;
    if (posix_io.fstatfs(fd, &st) != 0) return null;
    return statfsAvailBytes(&st);
}

/// Returns available non-privileged bytes on the filesystem containing `dir_path` via `statfs(2)`.
pub fn availDiskBytesPath(dir_path: []const u8) ?u64 {
    if (comptime builtin.os.tag == .windows) return null;
    if (dir_path.len == 0 or dir_path.len >= std.fs.max_path_bytes) return null;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    @memcpy(path_buf[0..dir_path.len], dir_path);
    path_buf[dir_path.len] = 0;
    var st: statfs_mod.Statfs = undefined;
    if (statfs_mod.statfs(path_buf[0..dir_path.len :0].ptr, &st) != 0) return null;
    return statfsAvailBytes(&st);
}

/// Returns the logical byte size of `fd` via `lseek(SEEK_END)` (portable on Darwin and Linux).
pub fn fileSizeBytes(fd: c_int) ?u64 {
    if (comptime builtin.os.tag == .windows) return null;
    if (fd < 0) return null;
    const end = posix_io.lseek(fd, 0, 2);
    return if (end < 0) null else @intCast(end);
}

/// Opens an unlinked `O_EXCL`/`0600`/`O_CLOEXEC` spill file in `dir_path` with `F_NOCACHE`.
pub fn openSpillFile(dir_path: []const u8, temp_seq: *std.atomic.Value(u64)) !c_int {
    if (comptime builtin.os.tag == .windows) return error.SsdOffloadUnsupported;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    for (0..8) |_| {
        const seq = temp_seq.fetchAdd(1, .monotonic);
        const sl = std.fmt.bufPrint(
            path_buf[0 .. path_buf.len - 1],
            "{s}/mlx-serve-qsa-kv-{d}-{d}.bin",
            .{ dir_path, std.c.getpid(), seq },
        ) catch return error.SsdOffloadPathTooLong;
        path_buf[sl.len] = 0;
        const path: [*:0]const u8 = path_buf[0..sl.len :0].ptr;
        const flags: std.c.O = .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .CLOEXEC = true };
        const fd = std.c.open(path, flags, @as(std.c.mode_t, 0o600));
        if (fd < 0) continue;
        errdefer closeFd(fd);
        if (std.c.unlink(path) != 0) return error.SsdOffloadOpenFailed;
        if (comptime is_darwin) {
            if (std.c.fcntl(fd, 48, @as(c_int, 1)) != 0) {
                log.warn("[kv-offload-ssd] F_NOCACHE rejected on spill fd\n", .{});
            }
        }
        return fd;
    }
    return error.SsdOffloadOpenFailed;
}

/// Reads or writes an exact byte span at `off` on `fd`, retrying on `EINTR`.
pub fn rwAll(comptime is_write: bool, fd: c_int, buf: anytype, off: u64) bool {
    if (comptime builtin.os.tag == .windows) return false;
    var done: usize = 0;
    while (done < buf.len) {
        const chunk = @min(buf.len - done, 16 * 1024 * 1024);
        const n = if (is_write)
            posix_io.pwrite(fd, buf.ptr + done, chunk, @intCast(off + done))
        else
            posix_io.pread(fd, buf.ptr + done, chunk, @intCast(off + done));
        if (n > 0) {
            done += @intCast(n);
            continue;
        }
        if (n == 0 or std.c._errno().* != @backingInt(std.c.E.INTR)) return false;
    }
    return true;
}

/// Two-refcount wrapper that hands a `page_allocator` buffer zero-copy to MLX on Darwin.
pub const PageRec = struct {
    buf: []u8,
    refs: std.atomic.Value(u8) = .init(2),
    ran: std.atomic.Value(bool) = .init(false),

    fn freeCb(raw: ?*anyopaque) callconv(.c) void {
        const rec: *PageRec = @ptrCast(@alignCast(raw orelse return));
        const buf = rec.buf;
        rec.ran.store(true, .release);
        if (rec.refs.fetchSub(1, .acq_rel) == 1) std.heap.c_allocator.destroy(rec);
        std.heap.page_allocator.free(buf);
    }

    /// Takes ownership of `buf` (even on error) and returns a caller-owned `mlx_array`.
    pub fn wrap(buf: []u8, shape: *const [4]c_int) !mlx.mlx_array {
        const rec = std.heap.c_allocator.create(PageRec) catch {
            std.heap.page_allocator.free(buf);
            return error.OutOfMemory;
        };
        rec.* = .{ .buf = buf };
        const arr = mlx.mlx_array_new_data_managed_payload(
            buf.ptr,
            shape,
            4,
            .bfloat16,
            @ptrCast(rec),
            freeCb,
        );
        const not_ran = arr.ctx == null and !rec.ran.load(.acquire);
        if (not_ran) std.heap.page_allocator.free(buf);
        if (not_ran or rec.refs.fetchSub(1, .acq_rel) == 1) std.heap.c_allocator.destroy(rec);
        if (arr.ctx == null) return error.OutOfMemory;
        return arr;
    }
};

/// Contiguous K/V destination planes laid out as `[h_kv, head_stride]` bytes.
pub const Planes = struct { k: [*]u8, v: [*]u8, head_stride: usize };

/// Copies one block's K and V head planes between strided buffers.
pub fn copyBlockPlanes(
    dst: Planes,
    dst_off: usize,
    src_k: [*]const u8,
    src_v: [*]const u8,
    src_stride: usize,
    h_kv: usize,
    bh: usize,
) void {
    for (0..h_kv) |h| {
        const k_dst = (dst.k + h * dst.head_stride + dst_off)[0..bh];
        const v_dst = (dst.v + h * dst.head_stride + dst_off)[0..bh];
        @memcpy(k_dst, (src_k + h * src_stride)[0..bh]);
        @memcpy(v_dst, (src_v + h * src_stride)[0..bh]);
    }
}

/// Ensures `buf` holds at least `want` page-aligned bytes via `std.heap.page_allocator`.
pub fn ensurePageBuf(buf: *[]u8, want: usize) !void {
    if (buf.len >= want) return;
    if (buf.len > 0) std.heap.page_allocator.free(buf.*);
    buf.* = &.{};
    buf.* = try std.heap.page_allocator.alloc(u8, want);
}

/// One missing block requested by `gatherCompact`.
pub const MissItem = struct { blk_id: u32, dst: u32 };

/// One coalesced contiguous disk read spanning `misses[m_start..m_end]`.
pub const ReadRun = struct {
    fd: c_int,
    file_off: u64,
    first_blk: u32,
    n_blocks: u32,
    m_start: u32,
    m_end: u32,
};

/// Callback used by `execReadRuns` to populate the host block cache on decode misses.
pub const CacheFill = struct {
    ctx: *anyopaque,
    put: *const fn (ctx: *anyopaque, blk_id: u32, raw_block: []const u8) void,
};

/// Executes planned disk reads in parallel via GCD (or sequentially when 1 run) into `dst`.
pub fn execReadRuns(
    runs: []const ReadRun,
    misses: []const MissItem,
    h_kv: usize,
    bh: usize,
    max_threads: usize,
    dst: Planes,
    cache_fill: ?CacheFill,
) bool {
    if (runs.len == 0) return true;
    const half = h_kv * bh;
    const bb = 2 * half;
    const Job = struct {
        runs: []const ReadRun,
        misses: []const MissItem,
        h_kv: usize,
        bh: usize,
        half: usize,
        bb: usize,
        dst: Planes,
        cache_fill: ?CacheFill,
        next: std.atomic.Value(usize) = .init(0),
        failed: std.atomic.Value(bool) = .init(false),

        fn work(raw: ?*anyopaque, _: usize) callconv(.c) void {
            const j: *@This() = @ptrCast(@alignCast(raw orelse return));
            var rbuf: []u8 = &.{};
            defer if (rbuf.len > 0) std.heap.page_allocator.free(rbuf);
            while (!j.failed.load(.acquire)) {
                const idx = j.next.fetchAdd(1, .monotonic);
                if (idx >= j.runs.len) return;
                const run = j.runs[idx];
                const need = @as(usize, run.n_blocks) * j.bb;
                const read_off = std.mem.alignBackward(u64, run.file_off, NOCACHE_ALIGN);
                const lead: usize = @intCast(run.file_off - read_off);
                const read_len = std.mem.alignForward(usize, lead + need, NOCACHE_ALIGN);
                ensurePageBuf(&rbuf, read_len) catch {
                    j.failed.store(true, .release);
                    return;
                };
                if (!rwAll(false, run.fd, rbuf[0..read_len], read_off)) {
                    j.failed.store(true, .release);
                    return;
                }
                const base = rbuf.ptr + lead;
                for (j.misses[run.m_start..run.m_end]) |m| {
                    const src = base + @as(usize, m.blk_id - run.first_blk) * j.bb;
                    const off = @as(usize, m.dst) * j.bh;
                    copyBlockPlanes(j.dst, off, src, src + j.half, j.bh, j.h_kv, j.bh);
                    if (j.cache_fill) |cf| cf.put(cf.ctx, m.blk_id, src[0..j.bb]);
                }
            }
        }
    };
    var job: Job = .{
        .runs = runs,
        .misses = misses,
        .h_kv = h_kv,
        .bh = bh,
        .half = half,
        .bb = bb,
        .dst = dst,
        .cache_fill = cache_fill,
    };
    if (comptime is_darwin) {
        const workers = @min(runs.len, @max(@as(usize, 1), max_threads));
        if (workers > 1) {
            if (gcd.dispatch_get_global_queue(2, 0)) |gq| {
                gcd.dispatch_apply_f(workers, gq, @ptrCast(&job), Job.work);
                return !job.failed.load(.acquire);
            }
        }
    }
    Job.work(@ptrCast(&job), 0);
    return !job.failed.load(.acquire);
}
